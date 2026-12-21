"""Anthropic /v1/messages and /v1/messages/count_tokens, and the request conversion to chat messages."""
import hashlib
import json
import os
import re
import time
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from core import runtime
from core.detok import LpText
from core.job import Cancelled
from core.request import (InputError, OMITTED_NOTE, OMITTED_PARTS, UNSUPPORTED_PARTS, bad_param, content_parts,
                          guard_budget, image_part, reply_thinking, request_shape_error, structured, template_kwargs,
                          tool_choice_of)
from core.runtime import KEEPALIVE, keepalive_due, stamped
from core.stats import log_stats, timings
from core.stream import bad_input, complete, fault_events, stream_bridge
from engine import SequenceFault
from features import tool_choice
from features.grammar import GrammarError
from features.steering import resolve_steering
from features.think_budget import BudgetError, budget_source, request_budget
from formats import reply_finish, tool_calls_or_text
import formats
from qe_env import env_str


class ReasoningMemory:
    """Claude Code sends our thinking back empty (display: omitted). Re-inserting the reasoning we
    generated makes the rendered history identical to what the engine processed, so the live
    state is reused instead of rolling back to the previous prompt's snapshot. Replies with tool
    calls are keyed by their unique tool id; others by the message they answered plus their full
    text, so a short or empty reply never picks up another conversation's reasoning."""

    def __init__(self, cap=512):
        self.d, self.cap = {}, cap

    @staticmethod
    def key(prev, text, tool_ids):
        if tool_ids:
            return tool_ids[0]
        c = (prev or {}).get("content")
        if isinstance(c, list):
            c = [p.get("text", p.get("type")) for p in c]
        ctx = json.dumps([(prev or {}).get("role"), (prev or {}).get("tool_call_id"), c], ensure_ascii=False)
        return "t:" + hashlib.sha1((ctx + "\0" + (text or "").strip()).encode()).hexdigest()

    def put(self, prev, text, tool_ids, reasoning):
        if not (reasoning or "").strip():
            return
        if len(self.d) >= self.cap:
            self.d.pop(next(iter(self.d)))
        self.d[self.key(prev, text, tool_ids)] = reasoning

    def get(self, prev, text, tool_ids):
        return self.d.get(self.key(prev, text, tool_ids))


REASONING = ReasoningMemory()
BILLING_RE = re.compile(r"^x-anthropic-billing-header:.*$\n?", re.M)


def anthropic_to_messages(body):
    msgs = []
    sys = body.get("system")
    if isinstance(sys, list):
        sys = "\n".join(b.get("text", "") for b in sys if b.get("type") == "text")
    # Claude Code without CLAUDE_CODE_ATTRIBUTION_HEADER=0 prepends a per-request hash line,
    # which would invalidate the prompt cache from the very first token
    sys = BILLING_RE.sub("", sys or "")
    if sys:
        msgs.append({"role": "system", "content": sys})

    def text_of(c):
        if isinstance(c, str):
            return c
        return "".join(b.get("text", "") for b in c or [] if b.get("type") == "text")

    for m in body.get("messages", []):
        role, content = m["role"], m.get("content")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        if role == "system":  # mid-conversation system messages (same rendering in any form)
            msgs.append({"role": "system", "content": text_of(content)})
            continue
        if role == "user":
            texts = []
            for b in content:
                if b.get("type") == "tool_result":
                    c = b.get("content")
                    res = content_parts(c) if isinstance(c, list) else (c or "")
                    if b.get("is_error"):
                        res = "Error: " + res if isinstance(res, str) else [{"type": "text", "text": "Error: "}] + res
                    msgs.append({"role": "tool", "content": res, "tool_call_id": b.get("tool_use_id")})
                elif b.get("type") == "text":
                    texts.append({"type": "text", "text": b.get("text", "")})
                elif image_part(b):
                    texts.append(image_part(b))
                elif b.get("type") in OMITTED_PARTS:
                    texts.append({"type": "text", "text": OMITTED_NOTE})
                elif b.get("type") in UNSUPPORTED_PARTS:
                    raise InputError(f"{UNSUPPORTED_PARTS[b['type']]} input is not supported (content block type "
                                     f"{b['type']!r}); only text and images")
            if texts:
                if any(t["type"] == "image" for t in texts):  # text blocks joined by newlines
                    parts = []
                    for t in texts:
                        if t["type"] == "text" and parts and parts[-1]["type"] == "text":
                            parts[-1] = {"type": "text", "text": parts[-1]["text"] + "\n" + t["text"]}
                        else:
                            parts.append(t)
                    msgs.append({"role": "user", "content": parts})
                else:
                    msgs.append({"role": "user", "content": "\n".join(t["text"] for t in texts)})
        else:
            a = {"role": "assistant", "content": "", "reasoning_content": ""}
            calls = []
            for b in content:
                t = b.get("type")
                if t == "text":
                    a["content"] += b.get("text", "")
                elif t == "thinking":
                    a["reasoning_content"] += b.get("thinking", "")
                elif t == "tool_use":
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
            if calls:
                a["tool_calls"] = calls
            if not a["reasoning_content"].strip():
                r = REASONING.get(msgs[-1] if msgs else None, a["content"], [c["id"] for c in calls])
                if r:
                    a["reasoning_content"] = r
            msgs.append(a)
    return msgs


def anthropic_tools(tools):
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t.get("input_schema", {})}}
            for t in tools or [] if "name" in t]


def add_routes(app, gen, args, model_name):
    """POST /v1/messages/count_tokens and /v1/messages on the FastAPI app (build_app)."""
    @app.post("/v1/messages/count_tokens")
    async def count_tokens(req: Request):
        body = await req.json()
        bad = request_shape_error(body, anthropic=True)
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}},
                                status_code=400)
        try:
            kw = gen.effort_rules.client_effort(template_kwargs(body, args.think, args.reasoning_effort,
                                                                anthropic=True, off=gen.effort_rules.off))
            request_budget(body, kw)  # (budget 0: rendered without thinking, as the request would be)
            ids, _ = await gen.prompt_async(anthropic_to_messages(body), anthropic_tools(body.get("tools")), kw)
        except (InputError, BudgetError) as ex:
            return JSONResponse({"type": "error", "error": {"type": getattr(ex, "etype", "invalid_request_error"),
                                                            "message": str(ex)}},
                                status_code=getattr(ex, "status", 400))
        return {"input_tokens": len(ids)}

    @app.post("/v1/messages")
    async def messages(req: Request):
        body = await req.json()
        bad = request_shape_error(body, anthropic=True)
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}},
                                status_code=400)
        gen.param_notes.check(body)  # [feature-matrix]
        bad = bad_param(body, "stop_sequences", ("max_tokens", "temperature", "top_p", "top_k", "presence_penalty", "frequency_penalty"))
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}}, status_code=400)
        if env_str("QE_DUMP_PROMPTS"):  # the request as received (prompt() writes the rendered text next to it)
            os.makedirs(env_str("QE_DUMP_PROMPTS"), exist_ok=True)
            with open(os.path.join(env_str("QE_DUMP_PROMPTS"), f"{time.time():.3f}.json"), "w") as f:
                json.dump(body, f, ensure_ascii=False, indent=1)
        tools = anthropic_tools(body.get("tools"))
        kw = gen.effort_rules.client_effort(template_kwargs(body, args.think, args.reasoning_effort, anthropic=True,
                                                                     off=gen.effort_rules.off))
        try:
            budget, budget_src = budget_source(body, kw, gen.budget_map, gen.effort_rules)
        except BudgetError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        try:
            grammar = structured(gen, body, kw)
        except GrammarError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        try:
            tchoice = tool_choice_of(gen, body, tools, grammar)
        except tool_choice.ToolChoiceError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        no_calls = tchoice is not None and tchoice["mode"] == tool_choice.NONE
        try:
            steer = resolve_steering(gen.steer, body)
        except ValueError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        try:
            msgs = anthropic_to_messages(body)
            prev = dict(msgs[-1]) if msgs else None  # before prompt() rewrites image parts
            ids, aff = await gen.prompt_async(msgs, tools, kw, body.get("metadata"), track=True,
                                              guard_on=body.get("loop_guard") is not False, guard_think=grammar is None)
        except InputError as ex:
            return JSONResponse({"type": "error", "error": {"type": "api_error" if ex.status == 503 else ex.etype,
                                                            "message": str(ex)}},
                                status_code=ex.status)
        if gen.too_long(ids):
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": gen.too_long(ids)}},
                                status_code=400)
        if body.get("loop_guard") is False:  # per request off-switch of the cross-turn loop guard
            ids.guard = None
        budget, budget_src = guard_budget(ids, budget, budget_src)
        stop = body.get("stop_sequences")
        params = {"temperature": body.get("temperature"), "top_p": body.get("top_p"),
                  "top_k": body.get("top_k"), "max_tokens": body.get("max_tokens"),
                  "ignore_eos": bool(body.get("ignore_eos")),  # benchmarks (as /v1/chat/completions)
                  "stop": [stop] if isinstance(stop, str) else stop, "grammar": grammar, "tool_choice": tchoice,
                  "steering_sel": steer, "think_budget": budget,
                  "think_budget_src": budget_src,
                  "presence_penalty": body.get("presence_penalty"), "frequency_penalty": body.get("frequency_penalty"),
                  "thinking": reply_thinking(gen, ids, kw),
                  # [kb-server] as /v1/chat/completions (shared_server review L9; has_tools: DSV4's stop trim with tools)
                  "cache_prompt": body.get("cache_prompt", True) is not False, "has_tools": bool(body.get("tools"))}
        mid = "msg_" + uuid.uuid4().hex[:24]
        params["rid"] = mid
        parser = formats.PARSER(reply_thinking(gen, ids, kw))
        stop_map = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}

        def usage(st):
            return {"input_tokens": st["prompt_tokens"] - st["cached_tokens"],
                    "cache_read_input_tokens": st["cached_tokens"], "cache_creation_input_tokens": 0,
                    "output_tokens": st["completion_tokens"]}

        if body.get("stream"):
            async def sse():
                def ev(name, data):
                    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                yield ev("message_start", {"type": "message_start", "message": {
                    "id": mid, "type": "message", "role": "assistant", "model": model_name, "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": len(ids), "output_tokens": 0}}})
                state = {"idx": -1, "kind": None}
                seen = {"reasoning": "", "content": ""}

                def emit(kind, text):
                    seen[kind] += text
                    out = []
                    if state["kind"] != kind:
                        if state["kind"] is not None:
                            if state["kind"] == "reasoning":
                                out.append(ev("content_block_delta", {"type": "content_block_delta", "index": state["idx"],
                                                                      "delta": {"type": "signature_delta", "signature": ""}}))
                            out.append(ev("content_block_stop", {"type": "content_block_stop", "index": state["idx"]}))
                        state["idx"] += 1
                        state["kind"] = kind
                        block = {"type": "thinking", "thinking": "", "signature": ""} if kind == "reasoning" \
                            else {"type": "text", "text": ""}
                        out.append(ev("content_block_start", {"type": "content_block_start", "index": state["idx"],
                                                              "content_block": block}))
                    delta = {"type": "thinking_delta", "thinking": text} if kind == "reasoning" \
                        else {"type": "text_delta", "text": text}
                    out.append(ev("content_block_delta", {"type": "content_block_delta", "index": state["idx"],
                                                          "delta": delta}))
                    return out

                async for item in fault_events(stream_bridge(gen, ids, params, aff, req, runtime.SSE_KEEPALIVE_S)):
                    if item is KEEPALIVE or (type(item) in (str, LpText) and keepalive_due(last_w)):
                        if keepalive_due(last_w):  # (Anthropic's own keep-alive event; also while text is held back)
                            yield ev("ping", {"type": "ping"})
                        if item is KEEPALIVE:
                            continue
                    if isinstance(item, SequenceFault):  # the engine failed this request: an error event, then the end
                        yield ev("error", {"type": "error", "error": {
                            "type": "invalid_request_error" if bad_input(item) else "api_error",
                            "message": str(item) if bad_input(item) else f"engine error: {item}"}})
                        return
                    if isinstance(item, dict):
                        st = item
                        for kind, t in parser.feed("", final=True, promote=st.get("promote_call", False)):
                            for x in emit(kind, t):
                                yield x
                        calls, raw_tool = tool_calls_or_text(parser, tools, tchoice, no_calls, st.get("ended", False),
                                                             st.get("cut", False))
                        if raw_tool:
                            for x in emit("content", raw_tool):
                                yield x
                        if state["kind"] is not None:
                            yield ev("content_block_stop", {"type": "content_block_stop", "index": state["idx"]})
                        ids_out = ["toolu_" + uuid.uuid4().hex[:24] for _ in calls]
                        REASONING.put(prev, seen["content"], ids_out, seen["reasoning"])
                        for c, tid in zip(calls, ids_out):
                            state["idx"] += 1
                            yield ev("content_block_start", {"type": "content_block_start", "index": state["idx"],
                                                             "content_block": {"type": "tool_use", "id": tid,
                                                                               "name": c["name"], "input": {}}})
                            yield ev("content_block_delta", {"type": "content_block_delta", "index": state["idx"],
                                                             "delta": {"type": "input_json_delta",
                                                                       "partial_json": json.dumps(c["arguments"], ensure_ascii=False)}})
                            yield ev("content_block_stop", {"type": "content_block_stop", "index": state["idx"]})
                        reason = stop_map.get(reply_finish(parser, calls, st), "end_turn")
                        md = {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                              "usage": usage(st), "timings": timings(st)}  # [api-timings] (unknown key: clients skip it)
                        yield ev("message_delta", md)
                        yield ev("message_stop", {"type": "message_stop"})
                        log_stats("messages", st)
                        return
                    for kind, t in parser.feed(item):
                        for x in emit(kind, t):
                            yield x
            last_w = [time.monotonic()]
            return StreamingResponse(stamped(sse(), last_w), media_type="text/event-stream")

        r = await complete(gen, ids, params, aff, reply_thinking(gen, ids, kw), tools, tchoice, req)
        if isinstance(r, Cancelled):  # [srv-disconnect] the client left
            return JSONResponse({"type": "error", "error": {"type": "client_closed_request", "message": str(r)}},
                                status_code=499)
        if isinstance(r, SequenceFault):
            if bad_input(r):
                return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(r)}},
                                    status_code=400)
            return JSONResponse({"type": "error", "error": {"type": "api_error",
                                                            "message": f"engine error: {r}"}}, status_code=500)
        parser, parts, st, calls = r
        content = []
        as_is = formats.active().VERBATIM
        if parts["reasoning"].strip():
            content.append({"type": "thinking", "thinking": parts["reasoning"] if as_is else parts["reasoning"].strip(), "signature": ""})
        if parts["content"].strip():
            content.append({"type": "text", "text": parts["content"] if as_is else parts["content"].strip()})
        ids_out = ["toolu_" + uuid.uuid4().hex[:24] for _ in calls]
        REASONING.put(prev, parts["content"].strip(), ids_out, parts["reasoning"])
        for c, tid in zip(calls, ids_out):
            content.append({"type": "tool_use", "id": tid, "name": c["name"], "input": c["arguments"]})
        log_stats("messages", st)
        out = {"id": mid, "type": "message", "role": "assistant", "model": model_name, "content": content,
               "stop_reason": stop_map.get(reply_finish(parser, calls, st), "end_turn"),
               "stop_sequence": None, "usage": usage(st), "timings": timings(st)}
        return out
