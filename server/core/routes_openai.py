"""OpenAI /v1/chat/completions (streamed and not)."""
import asyncio
import json
import time
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from core import runtime
from core.detok import LpText
from core.history import once
from core.job import Cancelled
from core.request import (InputError, bad_param, content_parts, guard_budget, json_body, logprob_params, reasoning_excluded,
                          reply_thinking, request_shape_error, structured, template_kwargs, tool_choice_of)
from core.runtime import KEEPALIVE, REQ_PROF, STEP_PROF, _pc, keepalive_due, stamped
from core.stats import log_stats, timings
from core.stream import bad_input, complete, fault_events, stream_bridge
from engine import SequenceFault
from features import logit_bias, tool_choice
from features.grammar import GrammarError
from features.steering import resolve_steering
from features.think_budget import BudgetError, budget_source
from formats import reply_finish, tool_calls_or_text
import formats
from formats.dsml import DsmlParser


def openai_messages(msgs):
    """The messages of a request in the server's form; a kept one (Generator.known) gives the same object every time"""
    return [once(m, "message", lambda: _message(m)) for m in msgs]


def _message(m):
    m = dict(m)
    if m.get("role") == "assistant" and m.get("tool_calls"):
        calls = []
        for c in m["tool_calls"]:
            f = dict(c.get("function", {}))
            if isinstance(f.get("arguments"), str):
                try:
                    f["arguments"] = json.loads(f["arguments"] or "{}")
                except Exception:
                    pass
            calls.append({**c, "function": f})
        m["tool_calls"] = calls
    if isinstance(m.get("content"), list):  # text and image parts
        m["content"] = content_parts(m["content"])
    if m.get("content") is None:
        m["content"] = ""
    return m


def add_routes(app, gen, args, model_name):
    """POST /v1/chat/completions on the FastAPI app (build_app)."""
    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        t_in = time.time()  # [ink-srv-gap] QE_REQ_PROF=1: one line of server-side stamps per streamed request
        body = await json_body(req)
        t_json = time.time()
        bad = request_shape_error(body)
        if bad:
            return JSONResponse({"error": {"message": bad[1], "type": "invalid_request_error", "param": bad[0]}},
                                status_code=400)
        gen.param_notes.check(body)  # [feature-matrix] unsupported parameters: one log line each per process
        bad = bad_param(body, "stop", ("max_completion_tokens", "max_tokens", "temperature", "top_p", "top_k", "min_p", "seed",
                                       "presence_penalty", "frequency_penalty"))
        if bad:
            return JSONResponse({"error": {"message": bad[1], "type": "invalid_request_error", "param": bad[0]}}, status_code=400)
        logprobs = logprob_params(body)
        if isinstance(logprobs, str) or (logprobs is not None and not gen.engine.has("logprobs")):
            msg = logprobs if isinstance(logprobs, str) else "logprobs: this engine library has no logits read-back"
            return JSONResponse({"error": {"message": msg, "type": "invalid_request_error", "param": "top_logprobs"
                                           if "top_logprobs" in msg else "logprobs"}}, status_code=400)
        bias = None
        lb = body.get("logit_bias")
        if lb is not None and gen.engine_bias:  # (else ignored: param_notes)
            try:
                args_lb = (gen.bias_default, lb, gen.bias_vocab)
                # (a map of a whole script takes ms: off the event loop, which writes the other streams)
                big = isinstance(lb, dict) and len(lb) + len(gen.bias_default.map) > 2000
                bias = await asyncio.to_thread(logit_bias.of_request, *args_lb) if big else logit_bias.of_request(*args_lb)
            except logit_bias.LogitBiasError as ex:
                return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error", "param": ex.param,
                                               "code": ex.code}}, status_code=400)
        tools = body.get("tools")
        kw = gen.effort_rules.client_effort(template_kwargs(body, args.think, args.reasoning_effort,
                                                                     off=gen.effort_rules.off))
        try:
            budget, budget_src = budget_source(body, kw, gen.budget_map, gen.effort_rules)
        except BudgetError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error",
                                           "param": "thinking_budget"}}, status_code=400)
        try:
            grammar = structured(gen, body, kw)
        except GrammarError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error",
                                           "param": "response_format"}}, status_code=400)
        try:
            tchoice = tool_choice_of(gen, body, tools, grammar)
        except tool_choice.ToolChoiceError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error",
                                           "param": "tool_choice"}}, status_code=400)
        no_calls = tchoice is not None and tchoice["mode"] == tool_choice.NONE
        try:
            steer = resolve_steering(gen.steer, body)
        except ValueError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error",
                                           "param": "steering"}}, status_code=400)
        t_pr0 = time.time()
        try:
            with gen.asked(body["messages"]) as kept:
                ids, aff = await gen.prompt_async(openai_messages(kept), tools, kw, body.get("metadata"), track=True,
                                                  guard_on=body.get("loop_guard") is not False, guard_think=grammar is None, req=req)
        except InputError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": ex.etype, "param": "messages"}},
                                status_code=ex.status)
        t_pr1 = time.time()
        if gen.too_long(ids):
            gen.forget(kept)
            # OpenAI's wording: harnesses detect an overlong prompt by it (verifiers / AutomationBench end the rollout
            # cleanly and score it instead of aborting it, LiteLLM raises ContextWindowExceededError)
            cap = max(gen.engine.slots) - gen.args.mtp_k - 2
            return JSONResponse({"error": {"message": f"This model's maximum context length is {cap} tokens. However, "
                                                      f"your messages resulted in {len(ids)} tokens ({gen.too_long(ids)}).",
                                           "type": "invalid_request_error",
                                           "code": "context_length_exceeded"}}, status_code=400)
        gen.accept(kept)
        if body.get("loop_guard") is False:  # per request off-switch of the cross-turn loop guard
            ids.guard = None
        budget, budget_src = guard_budget(ids, budget, budget_src)
        stop = body.get("stop")
        params = {"temperature": body.get("temperature"), "top_p": body.get("top_p"),
                  "top_k": body.get("top_k"), "min_p": body.get("min_p"), "seed": body.get("seed"),
                  "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens"),
                  "stop": [stop] if isinstance(stop, str) else stop,
                  "ignore_eos": bool(body.get("ignore_eos")),  # benchmarks (vllm bench serve --ignore-eos)
                  "grammar": grammar, "tool_choice": tchoice, "steering_sel": steer, "think_budget": budget,
                  "think_budget_src": budget_src,
                  "presence_penalty": body.get("presence_penalty"), "frequency_penalty": body.get("frequency_penalty"),
                  "thinking": reply_thinking(gen, ids, kw),
                  "cache_prompt": body.get("cache_prompt", True) is not False, "has_tools": bool(tools)}
        if logprobs is not None:
            params["logprobs"] = logprobs
        if lb and gen.engine_bias:
            params["logit_bias"] = bias
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        params["rid"] = rid  # (log lines of the reply, e.g. the thinking loop guard)
        parser = formats.PARSER(reply_thinking(gen, ids, kw))
        hide_rs = reasoning_excluded(body)  # reasoning.exclude: generated, not returned

        def tool_calls_out(calls):
            return [{"index": i, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                    for i, c in enumerate(calls)]

        def usage(st):
            u = {"prompt_tokens": st["prompt_tokens"], "completion_tokens": st["completion_tokens"],
                 "total_tokens": st["prompt_tokens"] + st["completion_tokens"],
                 "prompt_tokens_details": {"cached_tokens": st["cached_tokens"]}}
            if st.get("think"):
                u["completion_tokens_details"] = {"reasoning_tokens": st["think"]["tokens"]}
            return u

        if body.get("stream"):
            async def sse():
                lp_buf = []  # logprobs entries that wait for a content chunk (the parser may hold text back)

                def chunk(delta, finish=None, extra=None):
                    d = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                    if logprobs is not None:
                        d["choices"][0]["logprobs"] = None
                        if lp_buf and ("content" in delta and delta["content"] or finish):
                            d["choices"][0]["logprobs"] = {"content": list(lp_buf)}
                            lp_buf.clear()
                    if extra:
                        d.update(extra)
                    return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"
                started = False
                text_seen, t_role = [False], t_in
                sse_s = [0.0, 0]  # QE_STEP_PROF: event-loop time of parser + chunk JSON, chunks
                async for item in fault_events(stream_bridge(gen, ids, params, aff, req, runtime.SSE_KEEPALIVE_S)):
                    if item is KEEPALIVE or (type(item) in (str, LpText) and keepalive_due(last_w)):
                        # (an SSE comment: clients skip it; the role chunk still comes with the first token; also while
                        # the parser holds every item back: a tool call, hidden reasoning)
                        if keepalive_due(last_w):
                            yield ": keep-alive\n\n"
                        if item is KEEPALIVE:
                            continue
                    if isinstance(item, SequenceFault):  # the engine failed this request: an error event, then the end
                        if bad_input(item):
                            yield "data: " + json.dumps({"error": {"message": str(item), "type": "invalid_request_error",
                                                                   "code": 400}}) + "\n\n"
                        else:
                            yield "data: " + json.dumps({"error": {"message": f"engine error: {item}", "type": "server_error",
                                                                   "code": getattr(item, "status", 500)}}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    if not started:  # role chunk with the first token: clients measure TTFT on it
                        started = True
                        t_role = time.time()
                        yield chunk({"role": "assistant", "content": ""})
                    if isinstance(item, dict):
                        st = item
                        for kind, t in parser.feed("", final=True, promote=st.get("promote_call", False)):
                            if kind == "reasoning" and hide_rs:
                                continue
                            yield chunk({"reasoning_content" if kind == "reasoning" else "content": t})
                        calls, raw_tool = tool_calls_or_text(parser, tools, tchoice, no_calls, st.get("ended", False),
                                                             st.get("cut", False))
                        if raw_tool:
                            yield chunk({"content": raw_tool})
                        if calls:
                            yield chunk({"tool_calls": tool_calls_out(calls)})
                        finish = reply_finish(parser, calls, st)
                        lp_buf.extend(st.get("logprobs", ()))
                        yield chunk({}, finish)
                        # usage in its own chunk with empty choices (OpenAI stream_options.include_usage)
                        last = {"id": rid, "object": "chat.completion.chunk", "created": created,
                                "model": model_name, "choices": [], "usage": usage(st), "timings": timings(st)}
                        yield "data: " + json.dumps(last) + "\n\n"
                        yield "data: [DONE]\n\n"
                        log_stats("chat", st)
                        if STEP_PROF and sse_s[1]:
                            print(f"[prof] sse: {sse_s[1]} chunks, parser + JSON {sse_s[0] / sse_s[1] * 1e6:.0f} us/chunk "
                                  f"(event-loop thread)", flush=True)
                        return
                    if STEP_PROF:
                        a0 = _pc()
                    if type(item) is LpText:
                        lp_buf.extend(item.lp)
                    for kind, t in parser.feed(item):
                        if kind == "reasoning" and hide_rs:
                            continue
                        c = chunk({"reasoning_content" if kind == "reasoning" else "content": t})
                        if STEP_PROF:
                            sse_s[0] += _pc() - a0
                            sse_s[1] += 1
                        if REQ_PROF and not text_seen[0]:
                            text_seen[0] = True
                            print(f"[reqprof] t_in {t_in:.6f}: json {1e3 * (t_json - t_in):.1f} ms, prompt (template + "
                                  f"tokenize, {len(ids)} tokens) {1e3 * (t_pr1 - t_pr0):.1f} ms (at +{1e3 * (t_pr0 - t_in):.1f}), "
                                  f"role chunk +{1e3 * (t_role - t_in):.1f} ms, first text chunk +{1e3 * (time.time() - t_in):.1f} ms",
                                  flush=True)
                        yield c
                        if STEP_PROF:
                            a0 = _pc()
            last_w = [time.monotonic()]
            return StreamingResponse(stamped(sse(), last_w), media_type="text/event-stream")

        r = await complete(gen, ids, params, aff, reply_thinking(gen, ids, kw), tools, tchoice, req)
        if isinstance(r, Cancelled):  # [srv-disconnect] the client left (nobody reads it; the access log says 499)
            return JSONResponse({"error": {"message": str(r), "type": "client_closed_request"}}, status_code=499)
        if isinstance(r, SequenceFault):
            if bad_input(r):
                return JSONResponse({"error": {"message": str(r), "type": "invalid_request_error"}}, status_code=400)
            return JSONResponse({"error": {"message": f"engine error: {r}", "type": "server_error"}},
                                status_code=getattr(r, "status", 500))
        parser, parts, st, calls = r
        raw = formats.PARSER is DsmlParser or formats.active().VERBATIM  # DSV4 renders the history verbatim: the reply as generated (review M3)
        msg = {"role": "assistant", "content": (parts["content"] if raw else parts["content"].strip()) or (None if calls else "")}
        if logprobs is not None and msg["content"]:  # as streamed: the entries join to exactly this text
            msg["content"] = parts["content"]
        if parts["reasoning"] and not hide_rs:
            msg["reasoning_content"] = parts["reasoning"] if raw else parts["reasoning"].strip()
        if calls:
            msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in tool_calls_out(calls)]
        log_stats("chat", st)
        choice = {"index": 0, "message": msg, "finish_reason": reply_finish(parser, calls, st)}
        if logprobs is not None:
            choice["logprobs"] = {"content": parts["logprobs"]}
        out = {"id": rid, "object": "chat.completion", "created": created, "model": model_name,
               "choices": [choice], "usage": usage(st), "timings": timings(st)}
        return out
