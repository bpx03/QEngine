"""Anthropic /v1/messages and /v1/messages/count_tokens, and the request conversion to chat messages."""
import array
import collections
import json
import operator
import os
import re
import sys
import time
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from agents import _key, session_of
from core import runtime
from core.detok import LpText
from core.history import LATER
from core.job import Cancelled
from core.request import (InputError, OMITTED_NOTE, OMITTED_PARTS, UNSUPPORTED_PARTS, anthropic_kwargs, bad_param, content_parts,
                          guard_budget, image_part, json_body, no_part, video_part, reply_thinking, request_shape_error, structured, template_kwargs,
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


EMPTY = array.array("q")


class Answer:
    """One reply of this server, for ReasoningMemory. reasoning: "" the model wrote none, None not known (the client left while it
    ran, or it was dropped). seq, near: see Place. past: the reply in front of it that had come back without reasoning, as its own
    prompt showed it, and so on back: (hash of its tool id or text, its Answer or None: shown without, its past). after: hashes of
    the messages that stood behind it when a client sent it back."""
    __slots__ = ("key", "near", "text", "reasoning", "seq", "past", "after")

    def __init__(self, key, near, text, reasoning, seq, past):
        self.key, self.near, self.text, self.reasoning, self.seq, self.past, self.after = key, near, text, reasoning, seq, past, ()

    def cost(self):
        """Bytes, with what the indexes hold for it (measured)"""
        return 1000 + sys.getsizeof(self.text) + sys.getsizeof(self.reasoning) + 8 * len(self.seq)


class Place(collections.namedtuple("Place", "front seq past")):
    """What stands in front of a reply. front: hash of the session id and every message, exactly. seq: the same loosely, a hash per
    element: the last tool call (its id) and the messages since that are no tool results; without a call 0, the session id and
    every message (odd: the model's, even: the others). past: as in Answer."""
    __slots__ = ()

    def alike(self, seq):
        """How well another reply's seq fits here (more is better), None: another conversation. Clients change system prompts, user
        messages and tool results or put a summary for the beginning, not what the model said: every message of it that is still in
        front here must be there too, at the same distance; of a history of the same length also the other way round."""
        k, n = 1 if self.seq[0] else 2, len(self.seq)
        there, here = seq[k:], self.seq[k:]
        there.reverse(), here.reverse()
        same = sum(map(operator.eq, there, here))
        if same < min(len(there), len(here)):
            odd = 1 if len(seq) == n else 0
            if any(x != y and (y | x & odd) & 1 for x, y in zip(there, here)):
                return None
        if k == 2 and 2 * same < n - k:
            return None
        return same, -abs(len(seq) - n), seq[1:k] == self.seq[1:k]

    def near(self, text):
        """The loose key: the tool call, the message right in front, the text (None: replies whose client left, whatever they said)"""
        return hash((self.seq[0], self.seq[-1], text))


class ReasoningMemory:
    """Claude Code sends our thinking back empty (display: omitted). Re-inserting the reasoning we generated makes the rendered
    history identical to what the engine processed, so the live state is reused instead of rolling back to the previous prompt.
    A reply gets its own reasoning back or none:
    - With tool calls: by the id, which no other reply has.
    - As a later reply of the same conversation knows it: a reply that is found remembers what its prompt showed for the replies in
      front of it. They are told apart by their order between tool ids, so it holds whatever the client changed further up
      (tool results cleared, a command shortened, another date, a summary instead of the beginning), and what a conversation got
      stays: an agent that starts alike later changes nothing in it.
    - Else by the whole history in front of it, exactly, and its text.
    - Else (the client changed something, or the session goes on under a new id) by the message before it and its text: behind the
      same tool call or, without one, with the same replies of the model in front; the most alike one.
    Where several fit equally well (agents that start alike and answer alike, a request asked again) only what all agree on is given.
    What can still go wrong: a branch of the same conversation behind the same tool call; and a history without a tool call that
    the client changed until it is another conversation's, word for word up to the message behind the reply (or a reply of such a
    twin when this process never saw the own one: a restart, another replica). Random runs count them: tests/test_reply_ids.py.
    Bounded in bytes, the longest unused go first; a place that lost a reply gives none any more (gone)."""
    ALIKE, NEAR, GONE = 64, 256, 100_000  # replies in one exact place, in one loose place, places remembered as gone

    def __init__(self, cap=150_000_000):  # bytes, and up to 25 MB for the places that are gone
        self.d, self.cap, self.size = collections.OrderedDict(), cap, 0  # tool id or front -> Answers
        self.near, self.gone = {}, collections.OrderedDict()  # Place.near -> Answers; fronts and nears

    def fill(self, msgs, session=None):
        """Puts the reasoning into the assistant messages that came without. -> the Place of this request's reply, for put()"""
        front = hash(("session", session))
        seq, replies, marks, keys = array.array("q", [0, front]), [], [], []
        for i, m in enumerate(msgs):
            c, calls, ours = m.get("content"), m.get("tool_calls"), m["role"] == "assistant"
            tid = calls[0].get("id") if calls and ours else None
            if ours and "reasoning_content" in m and not m["reasoning_content"].strip():
                text = (c or "").strip()
                replies.append((i, tid, text, front, seq, len(seq)))
                marks.append(hash(("text", text) if tid is None else ("id", tid)))
            k = hash((m["role"], c if type(c) is str else _key(c), _key(calls) if calls else None, m.get("tool_call_id")))
            front = hash((front, k))
            k = k | 1 if ours else k & ~1
            keys.append(k)
            if tid is not None:
                seq = array.array("q", [hash(("id", tid))])
            elif m["role"] != "tool":
                seq.append(k)
        known, base = {}, None
        for j in range(len(replies) - 1, -1, -1):
            if j in known:
                continue
            i, *at = replies[j]
            found = self._find(*at, keys[i + 1] if i + 1 < len(keys) else None)
            known[j] = self._agree(found)
            shown = [self._shown(a.past, marks, replies, j) for a in found]
            if base is None and len(found) == 1 and shown[0][1] and not any(q > j and known[q] is not None for q in known):
                base = j, found[0].past
            for q in set(shown[0][0]).intersection(*(s for s, _ in shown[1:])) if shown else ():
                known.setdefault(q, self._agree([s[q] for s, _ in shown]))
        for j, r in enumerate(replies):
            a = known[j]
            if a is not None and a.reasoning:
                msgs[r[0]]["reasoning_content"] = a.reasoning
                self.d.move_to_end(a.key)
        first, past = base if base is not None else (0, None)  # (the chain of the reply that knew all in front of it goes on)
        for j in range(first, len(replies)):
            past = marks[j], known[j], past
        return Place(front, seq, past)

    def _find(self, tool_id, text, front, seq, n, nxt):
        if tool_id is not None:
            return self.d.get(("id", tool_id), [])
        if front in self.gone:
            return []

        def fits(a):  # (a client that left holds the beginning of what was sent)
            return a.text == text or a.reasoning is None and a.text.startswith(text)

        def went_on(answers):
            for a in answers:
                if nxt not in a.after:
                    a.after = (*a.after[-15:], nxt)
            return answers
        found = [a for a in self.d.get(front, ()) if fits(a)]
        if found and all(nxt in a.after or not a.after for a in found):  # (it goes on as before, or for the first time)
            return went_on(found)
        here = Place(front, seq[:n], None)
        near = here.near(text)
        if near in self.gone and not found:
            return []
        fit = [(a, here.alike(a.seq)) for a in (*self.near.get(near, ()), *self.near.get(here.near(None), ())) if fits(a) and a not in found]
        fit = [(a, s) for a, s in fit if s is not None and (not found or not a.after)]
        if found:  # another way on: a branch, or a history that the client changed until it looks like this one. When a reply that
            # nobody has claimed yet fits too, all of them have to agree
            return found + [a for a, _ in fit]
        top = max((s for _, s in fit), default=None)
        return went_on([a for a, s in fit if s == top])

    @staticmethod
    def _shown(past, marks, replies, j):
        """({number of a reply in front of reply j: what the prompt of j showed for it}, whether these are all replies of both).
        Backwards from j: a tool id says where we are in that prompt, a text must stand directly in front of what was matched."""
        out, by_id, p, whole = {}, None, past, True
        for q in range(j - 1, -1, -1):
            if p is None or p[0] != marks[q]:
                whole = False
                if by_id is None and replies[q][1] is not None:
                    by_id, x = {}, past
                    while x is not None:
                        by_id[x[0]], x = x, x[2]
                p = by_id.get(marks[q]) if replies[q][1] is not None else None
            if p is not None:
                out[q], p = p[1], p[2]
        return out, whole and p is None

    @staticmethod
    def _agree(answers):
        a = answers[0] if answers else None
        return a if a is not None and all(x is not None and x.reasoning is not None and x.reasoning == a.reasoning for x in answers) else None

    def put(self, place, text, tool_ids, reasoning):
        """A reply went out. place: fill() of its request (None: it failed); reasoning None: the client left before its end."""
        if place is None:
            return
        text, r = (text or "").strip(), reasoning if reasoning is None or reasoning.strip() else ""
        key = ("id", tool_ids[0]) if tool_ids else place.front
        l = self.d.setdefault(key, [])
        if not any(a.text == text and a.reasoning == r and a.past is place.past for a in l):
            new = Answer(key, None if tool_ids else place.near(None if r is None else text), text, r, EMPTY if tool_ids else place.seq, place.past)
            l.append(new)
            self.size += new.cost()
            if new.near is not None:
                near = self.near.setdefault(new.near, [])
                near.append(new)
                if len(near) > self.NEAR:
                    del self.near[new.near]
                    self._forget(new.near)
        self.d.move_to_end(key)
        if len(l) > self.ALIKE:
            self._drop(self.d.pop(key))
        while self.size > self.cap and len(self.d) > 1:
            self._drop(self.d.popitem(last=False)[1])

    def _drop(self, l):
        for a in l:
            self.size -= a.cost()
            if a.near is not None:  # (else a reply that comes there later would be the only one, whoever asks)
                near = self.near.get(a.near, [])
                if a in near:
                    near.remove(a)
                    if not near:
                        del self.near[a.near]
                self._forget(a.near)
                self._forget(a.key)
            a.text, a.reasoning, a.seq, a.past, a.after = "", None, EMPTY, None, ()

    def _forget(self, place):
        self.gone[place] = None
        self.gone.move_to_end(place)
        while len(self.gone) > self.GONE:
            self.gone.popitem(last=False)


class Messages(list):
    """The chat messages of a request; asked: ReasoningMemory.fill of it"""
    asked = None


REASONING = ReasoningMemory()
BILLING_RE = re.compile(r"^x-anthropic-billing-header:.*$\n?", re.M)


def anthropic_to_messages(body):
    msgs = Messages()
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
                elif video_part(b):
                    texts.append(video_part(b))
                elif b.get("type") in UNSUPPORTED_PARTS:
                    raise no_part(b["type"], "block")
            if texts:
                if any(t["type"] in ("image", "video") for t in texts):  # text blocks joined by newlines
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
            msgs.append(a)
    try:
        msgs.asked = REASONING.fill(msgs, session_of(body.get("metadata"), 0))
    except Exception as ex:  # (arguments nested hundreds of levels deep; never fail a request for it, never print what it was about)
        print(f"reasoning of earlier replies: {type(ex).__name__}, the history is read as the client sent it", flush=True)
    return msgs


def anthropic_tools(tools):
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t.get("input_schema", {})}}
            for t in tools or [] if "name" in t]


def add_routes(app, gen, args, model_name):
    """POST /v1/messages/count_tokens and /v1/messages on the FastAPI app (build_app)."""
    @app.post("/v1/messages/count_tokens")
    async def count_tokens(req: Request):
        body = await json_body(req)
        bad = request_shape_error(body, anthropic=True)
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}},
                                status_code=400)
        try:
            kw = gen.effort_rules.client_effort(template_kwargs(body, args.think, args.reasoning_effort,
                                                                anthropic=True, off=gen.effort_rules.off))
            request_budget(body, kw)  # (budget 0: rendered without thinking, as the request would be)
            with gen.asked(anthropic_to_messages(body)) as kept:
                ids, _ = await gen.prompt_async(kept, anthropic_tools(body.get("tools")), kw, req=req, counts=True)
            if gen.too_long(ids):
                gen.forget(kept)
            else:   # (an image may be known by its header only)
                gen.accept(kept, LATER)
        except (InputError, BudgetError) as ex:
            return JSONResponse({"type": "error", "error": {"type": getattr(ex, "etype", "invalid_request_error"),
                                                            "message": str(ex)}},
                                status_code=getattr(ex, "status", 400))
        return {"input_tokens": len(ids)}

    @app.post("/v1/messages")
    async def messages(req: Request):
        body = await json_body(req)
        bad = request_shape_error(body, anthropic=True)
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}},
                                status_code=400)
        gen.param_notes.check(body)  # [feature-matrix]
        bad = bad_param(body, "stop_sequences", ("max_tokens", "temperature", "top_p", "top_k", "seed", "presence_penalty", "frequency_penalty"))
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}}, status_code=400)
        if env_str("QE_DUMP_PROMPTS"):  # the request as received (prompt() writes the rendered text next to it)
            os.makedirs(env_str("QE_DUMP_PROMPTS"), exist_ok=True)
            with open(os.path.join(env_str("QE_DUMP_PROMPTS"), f"{time.time():.3f}.json"), "w") as f:
                json.dump(body, f, ensure_ascii=False, indent=1)
        tools = anthropic_tools(body.get("tools"))
        kw = anthropic_kwargs(body, args.think, args.reasoning_effort, gen.effort_rules, formats.active().SIDE_EFFORT)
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
            with gen.asked(msgs) as kept:
                ids, aff = await gen.prompt_async(kept, tools, kw, body.get("metadata"), track=True,
                                                  guard_on=body.get("loop_guard") is not False, guard_think=grammar is None, req=req)
        except InputError as ex:
            return JSONResponse({"type": "error", "error": {"type": "api_error" if ex.status == 503 else ex.etype,
                                                            "message": str(ex)}},
                                status_code=ex.status)
        if gen.too_long(ids):
            gen.forget(kept)
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": gen.too_long(ids)}},
                                status_code=400)
        gen.accept(kept)
        if body.get("loop_guard") is False:  # per request off-switch of the cross-turn loop guard
            ids.guard = None
        budget, budget_src = guard_budget(ids, budget, budget_src)
        stop = body.get("stop_sequences")
        params = {"temperature": body.get("temperature"), "top_p": body.get("top_p"),
                  "top_k": body.get("top_k"), "max_tokens": body.get("max_tokens"),
                  "seed": body.get("seed"),  # (not Anthropic's: benchmarks that repeat a sampled reply, as /v1/chat/completions)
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
            state = {"idx": -1, "kind": None, "whole": False}
            seen = {"reasoning": "", "content": ""}

            async def watched(events):
                try:
                    async for x in events:
                        yield x
                finally:  # the client holds a reply that is not in ReasoningMemory, or not whole: known as such
                    if not state["whole"] and (seen["reasoning"] or seen["content"]):
                        REASONING.put(msgs.asked, seen["content"], [], None)

            async def sse():
                def ev(name, data):
                    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                yield ev("message_start", {"type": "message_start", "message": {
                    "id": mid, "type": "message", "role": "assistant", "model": model_name, "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": len(ids), "output_tokens": 0}}})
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
                        REASONING.put(msgs.asked, seen["content"], ids_out, seen["reasoning"])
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
                        state["whole"] = True
                        yield ev("message_stop", {"type": "message_stop"})
                        log_stats("messages", st)
                        return
                    for kind, t in parser.feed(item):
                        for x in emit(kind, t):
                            yield x
            last_w = [time.monotonic()]
            return StreamingResponse(stamped(watched(sse()), last_w), media_type="text/event-stream")

        r = await complete(gen, ids, params, aff, reply_thinking(gen, ids, kw), tools, tchoice, req)
        if isinstance(r, Cancelled):  # [srv-disconnect] the client left
            return JSONResponse({"type": "error", "error": {"type": "client_closed_request", "message": str(r)}},
                                status_code=499)
        if isinstance(r, SequenceFault):
            if bad_input(r):
                return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(r)}},
                                    status_code=400)
            return JSONResponse({"type": "error", "error": {"type": "api_error",
                                                            "message": f"engine error: {r}"}}, status_code=getattr(r, "status", 500))
        parser, parts, st, calls = r
        content = []
        as_is = formats.active().VERBATIM
        if parts["reasoning"].strip():
            content.append({"type": "thinking", "thinking": parts["reasoning"] if as_is else parts["reasoning"].strip(), "signature": ""})
        if parts["content"].strip():
            content.append({"type": "text", "text": parts["content"] if as_is else parts["content"].strip()})
        ids_out = ["toolu_" + uuid.uuid4().hex[:24] for _ in calls]
        REASONING.put(msgs.asked, parts["content"], ids_out, parts["reasoning"])
        for c, tid in zip(calls, ids_out):
            content.append({"type": "tool_use", "id": tid, "name": c["name"], "input": c["arguments"]})
        log_stats("messages", st)
        out = {"id": mid, "type": "message", "role": "assistant", "model": model_name, "content": content,
               "stop_reason": stop_map.get(reply_finish(parser, calls, st), "end_turn"),
               "stop_sequence": None, "usage": usage(st), "timings": timings(st)}
        return out
