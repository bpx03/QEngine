"""Bridge from the scheduler thread to the event loop (stream_bridge), client-disconnect cancel and the
non-streamed reply (complete, with --empty-retry)."""
import asyncio
import ctypes
import threading
import time

from content_markers import unmark
from core.detok import LpText
from core.runtime import KEEPALIVE, diag_dump
from engine import SequenceFault, StartRefused
from features import tool_choice
from formats import reply_finish, tool_calls_or_text
import formats


class Cancel:
    """[srv-disconnect] A request's cancel. The HTTP side sets it (the client disconnected, or the reply's stream was
    closed); the scheduler reads it (calling it: Job.cancelled) at its safe points: queued, between prefill chunks /
    windows, between decode steps, parked. flag: the same as a C int, for an engine that reads it inside one call (DSV4
    prefills a prompt alone in one dsv4_start: it stops at the next chunk). t: monotonic time of the disconnect (the
    scheduler logs the time until the slot was free); why: 'client' (a disconnect seen) or '' (the reply's end)."""
    __slots__ = ("ev", "flag", "t", "why", "gen")

    def __init__(self, gen=None):
        self.ev = threading.Event()
        self.flag = ctypes.c_int(0)
        self.t, self.why, self.gen = None, "", gen

    def __call__(self):
        return self.ev.is_set()

    is_set = __call__

    def set(self, why=""):
        if self.ev.is_set():
            return
        self.t, self.why = time.monotonic(), why
        self.ev.set()
        self.flag.value = 1
        g = self.gen
        if g is not None and why and g.cv.acquire(blocking=False):  # wake an idle / waiting scheduler (never blocks the
            try:                                                      # event loop: a busy one sees it at its next pass)
                g.cv.notify()
            finally:
                g.cv.release()


async def watch_disconnect(req, cancel):
    """[srv-disconnect] Waits for the client's http.disconnect on the request's receive channel (the body was read
    before): a client that leaves while its request is queued or its prompt is prefilled (nothing is written then, so
    a write never fails) cancels it at the scheduler's next safe point. Non-streamed replies write nothing until the
    end: without this they ran to completion for nobody."""
    try:
        while not cancel():
            msg = await req.receive()
            if msg.get("type") == "http.disconnect":
                cancel.set("client")
                return
            await asyncio.sleep(0.05)  # (another message: a server that repeats empty bodies must not spin)
    except asyncio.CancelledError:
        raise
    except Exception:  # (no receive channel / a closed one: no watch, the write path still notices)
        return


def stream_bridge(gen, ids, params, affinity=0, req=None, keepalive=0.0):
    """Run generation in a thread; yields text chunks then the stats dict (async). req: the HTTP request, watched for
    a client disconnect while the generation runs (watch_disconnect). keepalive > 0 (streams only): KEEPALIVE after that
    many seconds without an item."""
    loop = asyncio.get_running_loop()
    q = asyncio.Queue()
    cancel = Cancel(gen)

    def work():
        try:
            st = gen.run(ids, params, lambda s: loop.call_soon_threadsafe(q.put_nowait, s),
                         cancel, affinity)
            loop.call_soon_threadsafe(q.put_nowait, st)
        except Exception as ex:  # surface errors to the client
            loop.call_soon_threadsafe(q.put_nowait, ex)

    threading.Thread(target=work, daemon=True).start()

    async def agen():
        watch = asyncio.ensure_future(watch_disconnect(req, cancel)) if req is not None else None
        ended = False
        try:
            while True:
                if keepalive > 0:
                    try:
                        item = await asyncio.wait_for(q.get(), keepalive)
                    except asyncio.TimeoutError:  # (a cancelled Queue.get loses no item)
                        yield KEEPALIVE
                        continue
                else:
                    item = await q.get()
                if isinstance(item, (Exception, dict)):
                    ended = True
                    if watch is not None:  # (review L1: a completed response reads as http.disconnect, never a cancel)
                        watch.cancel()
                if isinstance(item, Exception):
                    raise item
                yield item
                if isinstance(item, dict):
                    return
        except (asyncio.CancelledError, GeneratorExit):
            # the stream was closed before its end (a write to a gone client failed, or the server cancelled the
            # response on a disconnect)
            if not ended:
                cancel.set("client")
            raise
        finally:
            if watch is not None:
                watch.cancel()
            cancel.set()

    return agen()


def bad_input(ex):
    """A final start refusal (bad input, too long for the engine): the client's request is at fault -> 400, not an
    engine error 500 that a client would retry unchanged (review server F5)."""
    return isinstance(ex, StartRefused) and not ex.retry


async def fault_events(it):
    """stream_bridge items, with an engine fault (SequenceFault) as the last item instead of an exception."""
    try:
        async for item in it:
            yield item
    except SequenceFault as ex:
        yield ex


async def complete(gen, ids, params, aff, thinking, tools, tchoice=None, req=None):
    """A non-streamed reply: (parser, parts, stats, tool calls), or the SequenceFault of an engine error. A sampled
    reply that ends by itself (finish stop) with no text and no tool call -- reasoning only (EOS inside or right after
    <think>, HF Qwen3.8-Flash-Next #50) or a tool call that does not parse (ChatFormat.unread: also one that mend()
    could only send without arguments, which it is after the last try) -- is sampled again, up to --empty-retry
    times: agent harnesses (AutomationBench, verifiers, Claude Code) end the task on such a turn, so one bad sample
    costs the whole task. The prompt is cached, so a retry costs only its decode. Off for greedy (temperature 0) and
    seeded requests (a resample would repeat the output or break reproducibility), structured output (single-use
    grammar), ignore_eos and client stop sequences (the stop may have cut the text). Streams are never retried: their
    bytes are already sent. usage.completion_tokens counts the tokens of every try; finish_reason is the last try's.
    tchoice (the request's tool_choice, tool_choice_of): the calls it allows (tool_choice.filter_calls; under none they
    are not parsed: none are left, masked or cut without the grammar tier)."""
    tries = max(0, getattr(gen.args, "empty_retry", 0))
    temp = params.get("temperature")
    temp = gen.sampling_defaults[bool(thinking)]["temperature"] if temp is None else temp
    if (params.get("grammar") is not None or temp <= 0 or params.get("seed") is not None or params.get("ignore_eos")
            or params.get("stop")):
        tries = 0
    spent, spent_s, first, spent_ds = 0, 0.0, None, None
    for attempt in range(tries + 1):
        parser = formats.PARSER(thinking)
        parts = {"reasoning": "", "content": "", "logprobs": []}
        st = None
        p = dict(params, empty_retry=(attempt, tries)) if tries else params  # the empty-reply WARNING says retry k/N
        async for item in fault_events(stream_bridge(gen, ids, p, aff, req)):
            if isinstance(item, SequenceFault):
                return item
            if isinstance(item, dict):
                st = item
                for kind, t in parser.feed("", final=True, promote=st.get("promote_call", False)):
                    parts[kind] += t
                parts["logprobs"] += st.get("logprobs", ())
            else:
                for kind, t in parser.feed(item):
                    parts[kind] += t
                if type(item) is LpText:
                    parts["logprobs"] += item.lp
        if first is None:
            first = st
        no_calls = tchoice is not None and tchoice["mode"] == tool_choice.NONE
        bad = st.get("ended", False) and not parts["content"].strip() and formats.active().unread(parser.tool_text)
        # (without the tools mend() empties no call: while a try is left it stays one that does not parse)
        calls, raw_tool = tool_calls_or_text(parser, None if bad and attempt < tries else tools, tchoice, no_calls,
                                             st.get("ended", False), st.get("cut", False))
        empty = (bad or not calls) and not parts["content"].strip() and reply_finish(parser, [], st) == "stop"
        if st.get("cancelled"):  # [srv-disconnect] the client left: no retry
            break
        if not empty:
            if attempt:
                gen.think_add("empty_retry_recovered")
                print(f"empty reply: recovered on retry {attempt}/{tries}: "
                      f"{f'{len(calls)} tool call(s)' if calls else 'text answer' if parts['content'].strip() else st['finish']}",
                      flush=True)
            break
        if attempt == tries:
            if tries:
                gen.think_add("empty_retry_exhausted")
                print(f"empty reply: still empty after {tries}/{tries} retries, returned to the client as is",
                      flush=True)
            break
        spent += st["completion_tokens"]
        spent_s += st.get("decode_s", 0.0)
        if st.get("drafts"):  # [api-timings] the draft counters over all tries, like the tokens
            spent_ds = [a + b for a, b in zip(spent_ds or [0] * 5, st["drafts"])]
        gen.think_add("empty_retried")
        if parser.tool_text:  # the empty-reply WARNING skips replies with <tool_call>: this is the line for it
            raw = diag_dump("tool", unmark(parser.tool_text))
            print(f"WARNING empty reply: a tool call that does not parse ({st['completion_tokens']} tokens"
                  f"{', raw: ' + raw if raw else ''}); retry {attempt + 1}/{tries} follows", flush=True)
    if raw_tool:  # the last try's tool text did not parse: returned as text, never an empty reply
        parts["content"] += raw_tool
    if spent:
        # usage over all tries (review server F4): the client's prompt usage and the prefill are the first try's (the
        # retries come from the cache), tokens and decode time the sum, so the logged tok/s stays true
        st = dict(st, completion_tokens=st["completion_tokens"] + spent, empty_retries=attempt,
                  decode_s=st.get("decode_s", 0.0) + spent_s)
        if spent_ds:
            st["drafts"] = [a + b for a, b in zip(spent_ds, st.get("drafts") or [0] * 5)]
        for k in ("cached_tokens", "prefill_s", "cache_src"):
            if k in first:
                st[k] = first[k]
    return parser, parts, st, calls
