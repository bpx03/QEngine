"""Mistral 5 chat format (tekken tokenizer version v15): prompt rendering, the streaming reply parser, tool calls and the
constraints of structured output / tool_choice. Where each rule comes from:.

Prompt (control tokens in brackets; everything between two of them is tokenized as plain text):
  <s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]
  [AVAILABLE_TOOLS][{..}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]   before the first user turn
  [INST]user[/INST]
Reply: [THINK]reasoning[/THINK]text[TOOL_CALLS]name[ARGS]{json}[TOOL_CALLS]name[ARGS]{json}</s>
Results, in the order of the calls: [TOOL_RESULTS]text[/TOOL_RESULTS]. The ids of calls are not written.
Images (user messages only): one [IMG] each where the user put it, expanded by features/vision_mistral.py into
([IMG] x cols [IMG_BREAK]) x rows with [IMG_END] last; text then one image is sent image first.

The prompt does not open [THINK], the model does. Reasoning of earlier turns stays in the history. There is no
thinking-off mode: the efforts are low / high / max, and thinking off is rendered as low.

Only real control tokens count in a reply: Detok marks them (content_markers.mark), the same strings written as text stay text.
"""
import json
import re

import jinja2

from content_markers import OUT_MARK, mark, unmark
from core.history import Msg, once
from core.runtime import diag
from features import tool_choice
from features.think_budget import LOOP_WRAP, WRAP, EffortRules
from formats.base import ChatFormat
from formats.settled import MIN_CUT, Kept, Texts
from qe_env import env_str

THINK, END_THINK, CALL, ARGS, CALL_ID = MARKED = tuple(
    mark(t) for t in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"))
TAGS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")
EFFORTS = ("low", "high", "max")
# the vendor refuses every other effort; the names of other APIs go to the nearest level
ALIASES = {"minimal": "low", "medium": "high", "xhigh": "max"}
RULES = EffortRules("mistral 5", EFFORTS, "high", None, client=ALIASES, refuses=True)
IMG = "[IMG]"  # [m5-vision] the placeholder of one image in the rendered prompt
JSON_OBJECT = {"anyOf": [{"type": "object"}, {"type": "array"}]}  # the schema the vendor writes for json_object


# ---------------------------------------------------------------- prompt

def _refuse(msg):
    raise jinja2.TemplateError(msg)  # (Generator.prompt: HTTP 400)


def _dumps(x):
    return json.dumps(x, ensure_ascii=False)


def _chunks(m):
    """The content of one message as [(kind, text)], kind "text" / "think" / "image" (an image part: its placeholder,
    one [IMG] that features/vision_mistral.py expands into the image's rows); empty texts left out"""
    c = m.get("content")
    if isinstance(c, str):
        out = [("text", c)]
    elif c is None:
        out = []
    elif isinstance(c, list):
        out = [("text", p if isinstance(p, str) else p.get("text") or "") if isinstance(p, str) or p.get("type") == "text"
               else ("image", IMG) for p in c
               if isinstance(p, str) or (isinstance(p, dict) and p.get("type") in ("text", "image"))]
        if m.get("role") not in ("user", "tool") and any(k == "image" for k, _ in out):  # [m5-vision] (the vendor: user messages only)
            _refuse(f"images are read only in user messages, not in a {m.get('role')!r} message")
    else:
        _refuse("message content must be a string or a list of parts")
    r = next((m[k] for k in ("reasoning_content", "reasoning", "thinking") if isinstance(m.get(k), str) and m[k]), None)
    if r is not None and m.get("role") == "assistant":
        out.insert(0, ("think", r))
    return [(k, t) for k, t in out if t]


def _join(msgs):
    """Content of neighbouring messages of one role as [(kind, text)]: the texts of one message join directly, those of
    different messages with a blank line; reasoning stands between texts on its own."""
    out = []
    for m in msgs:
        sep = "\n\n" if out and out[-1][0] == "text" else ""
        for kind, t in _chunks(m):
            if kind == "text" and out and out[-1][0] == "text":
                out[-1] = ("text", out[-1][1] + sep + t)
            else:
                out.append((kind, t))
            sep = ""
    return out


def _text(m):
    return "".join(t for _, t in _chunks(m))


def _tool(t):
    """One entry of [AVAILABLE_TOOLS]: the vendor's fields in the vendor's order; others (strict, ..) are left out"""
    f = t.get("function", t) if isinstance(t, dict) else None
    if not isinstance(f, dict) or not isinstance(f.get("name"), str):
        _refuse("each tool needs a function with a name")
    return {"type": "function", "function": {"name": f["name"], "description": f.get("description") or "",
                                             "parameters": f.get("parameters") or {}}}


def _call(c):
    f = c.get("function") or {}
    a = f.get("arguments")
    return f"[TOOL_CALLS]{f.get('name') or ''}[ARGS]" + _dumps({} if a is None or a == "" else a)


def settings(effort="high", json_schema=None):
    s = {} if json_schema is None else {"json_schema": json_schema}
    return "[MODEL_SETTINGS]" + _dumps({**s, "reasoning_effort": effort}) + "[/MODEL_SETTINGS]"


def render(messages, tools=None, effort="high", json_schema=None):
    """The prompt text of a conversation. A last assistant message is left open: the model continues it."""
    return "".join(_write(messages, tools, effort, json_schema)[0])


def _write(messages, tools, effort, json_schema, start=None):
    """(the text in pieces, where the last reply begins: (its message, pieces in front of it, what is open there: ids of calls without
    results, whether tools and settings are written), None without one). start: (message, what is open there): only the text from there on."""
    i, (calls, headed) = start or (0, ((), False))
    head = "" if headed else ("[AVAILABLE_TOOLS]" + _dumps([_tool(t) for t in tools]) + "[/AVAILABLE_TOOLS]" if tools else "") + \
        settings(effort, json_schema)
    if not messages:
        _refuse("no messages")
    out, calls, pend, last = [] if start else ["<s>"], list(calls), [], None  # pend: images of tool results, for the next user part [m5-tool-img]
    while i < len(messages):
        role = messages[i].get("role")
        if role == "assistant" and i:
            last = i, len(out), (tuple(calls), not head)  # (no images are open in front of a reply)
        j = i + 1
        while j < len(messages) and messages[j].get("role") == role:
            j += 1
        run = messages[i:j]
        if role in ("system", "developer"):
            out += [f"[SYSTEM_PROMPT]{_text(m)}[/SYSTEM_PROMPT]" for m in run]
        elif role == "user":
            parts, pend = [("image", t) for t in pend] + _join(run), []
            if len(parts) == 2 and parts[0][0] == "text" and parts[1][0] == "image":
                parts = parts[::-1]  # [m5-vision] text then one image: the vendor sends the image first
            out += [head, "[INST]", *(t for _, t in parts), "[/INST]"]
            head = ""
        elif role == "assistant":
            parts = _join(run)
            made = [c for m in run for c in m.get("tool_calls") or ()]
            calls += [c.get("id") for c in made]
            if j == len(messages) and len(parts) == 1 and parts[0][0] == "text":
                parts = [("text", parts[0][1].rstrip(" "))]  # (the model writes the space with the next word)
            out += [f"[THINK]{t}[/THINK]" if k == "think" else t for k, t in parts]
            out += [_call(c) for c in made]
            if j < len(messages):
                out.append("</s>")
        elif role == "tool":
            place = {x: k for k, x in enumerate(calls)}  # results follow the order of the calls
            run = sorted(run, key=lambda m: place.get(m.get("tool_call_id"), len(place)))
            for m in run:  # [m5-tool-img] the vendor reads images only in user messages: the text stays here, the images
                ch = _chunks(m)  # follow as the user's part (joined with a next user message)
                out.append("[TOOL_RESULTS]" + "".join(t for k, t in ch if k != "image") + "[/TOOL_RESULTS]")
                pend += [t for k, t in ch if k == "image"]
            calls = []
            if pend and (j == len(messages) or messages[j].get("role") != "user"):
                out += [head, "[INST]", *pend, "[/INST]"]
                head, pend = "", []
        else:
            _refuse(f"unknown message role {role!r}")
        i = j
    return out, last


class MistralTemplate:
    """render() behind the interface of formats.template.Template. No message is written with a look at the ones behind it, but the
    end of a reply and of tool results with images depends on the next one: the text in front of the last reply is settled, and
    the next prompt that brings the messages up to that reply goes on there (formats/settled.py)."""
    effort_rules = RULES

    def __init__(self):
        self.texts = Texts()

    def _text(self, msgs, tools, effort, schema):
        if len(msgs) < MIN_CUT or msgs[0].__class__ is not Msg:
            return render(msgs, tools, effort, schema)
        key = repr((effort, schema))
        old, n = self.texts.find(msgs, tools, key)
        cuts = [c for c in old.cuts if c[0] < n] if old is not None else []
        i, end, state = cuts[-1] if cuts else (0, 0, None)
        out, last = _write(msgs, tools, effort, schema, (i, state) if cuts else None)
        front = old.text[:end] if cuts else ""
        if last is not None and last[0] >= MIN_CUT and (last[0] > i or not cuts):
            k, pieces, state = last
            front, out = front + "".join(out[:pieces]), out[pieces:]
            self.texts.keep(Kept(msgs[:k + 1], tools, key, front, cuts + [(k, len(front), state)]), old, n)
        return front + "".join(out)

    def render(self, messages, tools=None, reasoning_effort=None, json_schema=None, **_):
        e = "high" if reasoning_effort is None else str(reasoning_effort).strip().lower()
        e = ALIASES.get(e, e)
        if e not in EFFORTS:
            _refuse(f"reasoning_effort must be one of {', '.join(EFFORTS)}, got {reasoning_effort!r}")
        return self._text(messages, tools or None, e, json_schema)


# ---------------------------------------------------------------- reply

_NAME = re.compile(r"[A-Za-z0-9_.:\-]{1,128}")
_JSON_AT = re.compile(r'["{}\\]')
_MARK_AT = re.compile("|".join(map(re.escape, MARKED)))
_LONE = re.compile("[\ud800-\udfff]")


def _finite(s):
    x = float(s)
    if x in (float("inf"), float("-inf")):
        raise ValueError(s)
    return x


def _no_const(s):
    raise ValueError(s)  # NaN / Infinity are not JSON: a client could not read them back


def load_args(s):
    """The arguments object written as s, None when s is not one. Raw newlines in strings are taken as they are; half of a
    surrogate pair (it has no UTF-8 form) becomes U+FFFD."""
    try:
        x = json.loads(s, strict=False, parse_float=_finite, parse_constant=_no_const)
        if not isinstance(x, dict):
            return None
        t = _dumps(x)
        return json.loads(_LONE.sub("\ufffd", t)) if _LONE.search(t) else x
    except (ValueError, RecursionError):
        return None


# [args-mend] a quote behind a number, true, false or null ({"id": 5", "x": 1}): 3 of the 4 calls out of 3,170 in real agent sessions
# that were no JSON; each of them reached the client as text and ended its session
_BARE = re.compile(r"[:\[,]\s*(?:-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)\Z")


def mend_args(s):
    """The arguments object of s without such quotes, None when it is none then. Only where the JSON reader stops, so text
    inside a string is never touched; every other slip has more than one reading and is not guessed."""
    for _ in range(16):
        try:
            json.loads(s, strict=False)
            return load_args(s)
        except json.JSONDecodeError as e:
            if s[e.pos:e.pos + 1] != '"' or not _BARE.search(s, 0, e.pos):
                return None
            s = s[:e.pos] + s[e.pos + 1:]
        except (ValueError, RecursionError):
            return None
    return None


def _head(seg):
    """(name, start of the arguments) of one call's text after its [TOOL_CALLS]; None: the arguments have not begun.
    They begin after [ARGS] or, without it, at the first brace (the vendor's parser takes both)."""
    i, b = seg.find(ARGS), seg.find("{")
    if i < 0 and b < 0:
        return None
    end, at = (i, i + len(ARGS)) if i >= 0 and (b < 0 or i < b) else (b, b)
    return unmark(seg[:end].split(CALL_ID, 1)[0]).strip(), at


def read_call(seg, done=True):
    """{"name", "arguments"} of one call's text, None when it is none. done: nothing more comes, so a call with no text
    after [ARGS] has no arguments."""
    h = _head(seg)
    if h is None or not _NAME.fullmatch(h[0]):
        return None
    body = unmark(seg[h[1]:]).strip()
    args = load_args(body) if body else {} if done else None
    return None if args is None else {"name": h[0], "arguments": args}


def _segments(tool_text):
    return tool_text.split(CALL)[1:]


class MistralParser:
    """Streaming split of a reply into reasoning / content / calls (formats/base.py Parser). tool_text holds the calls as
    written, [TOOL_CALLS] first. Text after a complete call is content again. What feed() returns, joined per kind, does
    not depend on where the text is cut."""

    def __init__(self, thinking=True):
        self.mode = "content"  # content / reasoning / tool (the model opens its reasoning itself, whatever `thinking` says)
        self.buf = ""
        self.tool_text = ""
        self.promoted = False
        self.seg = self.at = None  # tool: the call's start in tool_text; the next character to scan for its end
        self.broken = False        # tool: the arguments ended but are not a call
        self.after, self.ws = False, ""  # content right after a call: whitespace waits, it is dropped before the next call
        self._scan(0)

    def _scan(self, at):
        self.at, self.depth, self.in_str, self.begun = at, 0, False, False

    def _closed(self):
        """The end of the call's arguments object in tool_text (-1: still open)"""
        t = self.tool_text
        if not self.begun:
            h = _head(t[self.seg:])
            if h is None:
                return -1
            self._scan(self.seg + h[1])
            self.begun = True
        while True:
            m = _JSON_AT.search(t, self.at)
            if m is None:
                self.at = len(t)
                return -1
            c, i = m.group(), m.start()
            if c == "\\" and self.in_str:
                if i + 1 >= len(t):  # (the escaped character is still to come)
                    self.at = i
                    return -1
                self.at = i + 2
                continue
            self.at = i + 1
            if c == '"':
                self.in_str = not self.in_str
            elif not self.in_str and c == "{":
                self.depth += 1
            elif not self.in_str and c == "}":
                self.depth -= 1
                if self.depth <= 0:
                    return i + 1

    def _open_call(self):
        self.tool_text += CALL
        self.mode, self.seg = "tool", len(self.tool_text)
        self._scan(self.seg)
        self.broken = False

    def _tool(self, text):
        """Adds text to the open call; returns what follows its end."""
        self.tool_text += text
        e = -1 if self.broken else self._closed()
        if e < 0:
            return ""
        if read_call(self.tool_text[self.seg:e]) is None:
            self.broken = True  # not a call: all up to the next [TOOL_CALLS] belongs to it
            return ""
        rest, self.tool_text = self.tool_text[e:], self.tool_text[:e]
        self.mode, self.after = "content", True
        return rest

    def _emit(self, out, text):
        if self.after and self.mode == "content":
            if not text.strip():
                self.ws += text
                return
            text, self.after, self.ws = self.ws + text, False, ""
        if text:
            out.append((self.mode, unmark(text)))

    def feed(self, text, final=False, promote=False):
        """[(kind, text)] with kind reasoning / content"""
        out = []
        self.buf += text
        while self.buf:
            m = _MARK_AT.search(self.buf)
            if m is None:
                k = self.buf.rfind(OUT_MARK)  # (a marker cut in two waits)
                n = len(self.buf) if final or k < 0 or not any(t.startswith(self.buf[k:]) for t in MARKED) else k
                piece, self.buf, tag = self.buf[:n], self.buf[n:], None
            else:
                piece, self.buf, tag = self.buf[:m.start()], self.buf[m.end():], m.group()
            if self.mode == "tool":
                if tag is not None and tag != CALL:  # (any other control token is part of the call's text)
                    piece, tag = piece + tag, None
                piece = self._tool(piece)
                if self.mode == "tool":
                    piece = ""
                elif _MARK_AT.search(piece):  # (a control token right after the call's end)
                    self.buf, piece = piece + (tag or "") + self.buf, ""
                    tag = None
            self._emit(out, piece)
            if tag is None:
                if m is None:
                    break
                continue
            if tag == THINK:
                self.mode = "reasoning"
            elif tag == END_THINK:
                self.mode = "content"
            elif tag == CALL:
                self.after, self.ws = False, ""
                self._open_call()
            else:  # [ARGS] / [CALL_ID] outside a call: kept as text
                self._emit(out, tag)
        return out


def content_spans(text_mk):
    """(the (start, end) spans of a marked reply in which content stands, whether its end is content): client stop strings
    match only there, never in reasoning or in a call's arguments. Text after a call does not count."""
    spans, at, mode = [], 0, "content"
    for m in _MARK_AT.finditer(text_mk):
        tag = m.group()
        if tag in (ARGS, CALL_ID) or mode == "tool":
            continue
        if mode == "content":
            spans.append((at, m.start()))
        mode = "reasoning" if tag == THINK else "tool" if tag == CALL else "content"
        at = m.end()
    if mode == "content":
        spans.append((at, len(text_mk)))
    return spans, mode == "content"


# ---------------------------------------------------------------- thinking budget, logprobs

class Track:
    """Where a reply is, token by token (the tracker of think_budget.ThinkControl): "hdr" nothing written yet, "think",
    "body", "tool"."""

    def __init__(self, ti, ids=()):
        self.ti = ti
        self.state, self.fresh, self.last_final, self.answer_toks = "hdr", True, False, 0
        k = next((i for i in range(len(ids) - 1, -1, -1) if ids[i] in ti.turn), None)
        self.feed(() if k is None else ids[k + 1:])  # (an assistant message the model continues)
        self.last_final, self.answer_toks = False, 0

    @property
    def open(self):
        return self.state == "think"

    def feed(self, toks):
        """Advance; how many of the tokens were reasoning"""
        ti, n = self.ti, 0
        for t in toks:
            self.last_final = False
            if t == ti.call:
                self.state = "tool"
            elif self.state == "tool":
                pass
            elif t == ti.start:
                self.state = "think"
                continue
            elif t == ti.end:
                self.state = "body"
                continue
            elif self.state == "think":
                n += 1
                continue
            else:
                self.state, self.last_final = "body", True
                if ti.is_space(t):
                    continue
            self.fresh = False
            self.answer_toks += 1
        return n


class MistralThinkIds:
    """think_budget.ThinkIds for this format: a close is the wrap-up sentence and [/THINK]; the answer follows directly, as
    in the history."""
    harmony = True  # (logprobs go by the tracker: Job.lp_token)

    def __init__(self, tok):
        self.tok, self.spaces = tok, {}
        ids = [tok.token_to_id(t) for t in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[/INST]", "[/TOOL_RESULTS]", "</s>")]
        self.ok = None not in ids
        self.start, self.end, self.call = ids[:3]
        self.turn = set(ids[3:])
        body = env_str("QE_THINK_WRAP", WRAP).strip()
        gaps = ("", "\n", "\n\n")

        def close(s):
            return tok.encode(s, add_special_tokens=False).ids + [self.end] if s else [self.end]
        self.wrap = {p: close(p + body) for p in gaps}
        self.wrap_loop = {p: close(p + LOOP_WRAP) for p in gaps}
        self.bare = {p: close("") for p in gaps}
        self.wrap_max = max(map(len, self.wrap.values()))

    def tracker(self, ids=()):
        return Track(self, ids)

    def is_space(self, t):
        v = self.spaces.get(t)
        if v is None:
            v = self.spaces[t] = not self.tok.decode([t], skip_special_tokens=False).strip()
        return v

    def open_at_end(self, ids, im_start=None):
        """Any reply may begin with its reasoning."""
        return True


# ---------------------------------------------------------------- constraints (the matcher interface of features/grammar.py)

def _set_mask(ptr, words, allow=(), block=()):
    """Adds `allow` to the token mask at ptr and takes `block` away"""
    import ctypes
    m = (ctypes.c_uint32 * words).from_address(ptr)
    for t in allow:
        m[t >> 5] |= 1 << (t & 31)
    for t in block:
        m[t >> 5] &= ~(1 << (t & 31)) & 0xFFFFFFFF


class ThinkFirst:
    """Structured output with the model's reasoning: an optional [THINK]..[/THINK] (free), then the inner matcher."""

    def __init__(self, tok, inner):
        self.inner = inner
        self.start, self.end = tok.token_to_id("[THINK]"), tok.token_to_id("[/THINK]")
        self.block = [tok.token_to_id(t) for t in ("[THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>")]
        self.phase, self.hist, self.error = "start", [], None

    def consume_token(self, t):
        t, ph = int(t), self.phase
        if ph == "start" and t == self.start:
            self.phase = "think"
        elif ph == "think":
            if t in self.block:
                self.error = f"structured output: token {t} inside the reasoning"
                return False
            if t == self.end:
                self.phase = "body"
        elif self.inner.consume_token(t):
            self.phase = "body"
            self._note(ph, True)
            return True
        else:
            return False
        self._note(ph, False)
        return True

    def _note(self, phase, inner):
        self.hist.append((phase, inner))
        if len(self.hist) > 1024:  # (a rollback undoes one step's tokens)
            del self.hist[:-512]

    def rollback(self, n):
        k = 0
        for _ in range(n):
            self.phase, inner = self.hist.pop()
            k += inner
        if k:
            self.inner.rollback(k)
        self.error = None

    def compute_ff_tokens(self):
        return self.inner.compute_ff_tokens() if self.phase == "body" else []

    def unsafe_compute_mask_ptr(self, ptr, nbytes):
        import ctypes
        if self.phase == "think":
            ctypes.memset(ptr, 0xFF, nbytes)
            _set_mask(ptr, nbytes // 4, block=self.block)
            return
        self.inner.unsafe_compute_mask_ptr(ptr, nbytes)
        if self.phase == "start":
            _set_mask(ptr, nbytes // 4, allow=[self.start])

    def is_stopped(self):
        return self.phase == "body" and self.inner.is_stopped()

    def is_accepting(self):
        return self.phase == "body" and self.inner.is_accepting()

    def is_error(self):
        return self.error is not None or self.inner.is_error()

    def get_error(self):
        return self.error or self.inner.get_error()


class MistralTier(tool_choice.Tier):
    """tool_choice: none masks [TOOL_CALLS]; required / a name force [TOOL_CALLS]NAME[ARGS], after an optional reasoning."""
    think_lead = ""

    def __init__(self, tok, think_ids, eos, im_start):
        super().__init__(tok, think_ids, eos, im_start)
        self.call = tok.token_to_id("[TOOL_CALLS]")
        self.ok = self.call is not None and think_ids.ok
        self.blocked_think = {self.call, tok.token_to_id("[ARGS]"), think_ids.start, *eos}

    def header(self, lead, name):
        return self.enc("[TOOL_CALLS]" + name + "[ARGS]")  # (closed by a control token: what follows changes nothing)

    def matcher(self, spec, opens_in_think):
        if spec["mode"] == tool_choice.NONE:
            return tool_choice.ToolMatcher(self, tool_choice.S_NOCALL, None, None)
        trie = self.trie("", spec["names"])
        return MistralToolMatcher(self, tool_choice.S_TRIE, {**trie, self.ti.start: {}}, trie)


class MistralToolMatcher(tool_choice.ToolMatcher):
    """The automaton of features/tool_choice.py, whose first token may also be [THINK]."""

    def _step(self, tok):
        if self.state == tool_choice.S_TRIE and tok == self.t.ti.start:
            return (tool_choice.S_THINK, self.node) if tok in self.node else None
        return super()._step(tok)


class MistralFormat(ChatFormat):
    """Mistral 5 Nano / Flash"""
    name = "mistral"
    Parser = MistralParser
    CALL_TOKEN = "[TOOL_CALLS]"
    CALL_ENDS = ()      # (stop strings match content only)
    REPLY_TAGS = (*TAGS, "</s>")
    TURN_END = "</s>"
    VERBATIM = True     # the history is rendered as sent: the reply goes out as generated
    SIDE_EFFORT = True  # QE_SIDE_EFFORT applies (core/request.py)

    def template(self, prof):
        return MistralTemplate()

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        mk = getattr(gen, "marks", None)
        schema = kw.get("json_schema")
        if schema is not None and mk is not None:
            schema = mk.protect(schema)  # (text of the request, as the messages and tools)
        effort = "low" if kw.get("enable_thinking") is False else kw.get("reasoning_effort")
        return gen.tmpl.render(r_msgs, r_tools, reasoning_effort=effort, json_schema=schema)

    def prepare(self, messages):
        """Arguments sent as JSON text -> the value (as the vendor: json.loads, then written again)"""
        def one(m):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c.get("function") or {})
                if isinstance(f.get("arguments"), str) and f["arguments"]:
                    try:
                        f["arguments"] = json.loads(f["arguments"])
                    except (ValueError, RecursionError):
                        pass
                calls.append({**c, "function": f})
            return dict(m, tool_calls=calls)
        return [once(m, "prepared", lambda: one(m)) if m.get("role") == "assistant" and m.get("tool_calls") else m for m in messages]

    def message_at(self, tok, ids, i):
        part = ids[:i + 1]
        back, n, last = part[::-1], 0, (len(part), "beginning", 0)
        for t, role, new in (("[SYSTEM_PROMPT]", "system", 0), ("[MODEL_SETTINGS]", "settings", 0), ("[INST]", "user", 0), ("[TOOL_RESULTS]", "tool", 0),
                             ("[/INST]", "assistant", 1), ("[/TOOL_RESULTS]", "assistant", 1), ("</s>", "assistant", 0)):
            m = tok.token_to_id(t)
            if m in part:
                last = min(last, (back.index(m), role, new))
                n += part.count(m) if role != "settings" and not new else 0
        return n + last[2], last[1]  # (a reply has no token of its own at its begin: new)

    def system_end(self, tok, ids):
        """The settings are the end of the shared part: system prompt and tools, the same for every effort and schema"""
        t = tok.token_to_id("[MODEL_SETTINGS]")
        return ids.index(t) if t in ids else 0

    def schema_kw(self, kw, schema, body):
        rf = body.get("response_format") or {}
        kw["json_schema"] = JSON_OBJECT if rf.get("type") == "json_object" else schema

    def structured(self, tok, c):
        c.m = ThinkFirst(tok, c.m)

    def mend(self, text, tools):
        """The calls of a reply that the model ended itself, as text, the unreadable ones made readable: mend_args, or, for a
        tool of the request that has required arguments, none at all: the client refuses such a call, the model reads the
        error and writes it again. As text it would end an agent's session; a guess could write a wrong file."""
        need = {t.get("function", t).get("name"): (t.get("function", t).get("parameters") or {}).get("required") for t in tools or []}
        out = [text.split(CALL, 1)[0]]
        for s in _segments(text):
            h = _head(s)
            if read_call(s) is None and h is not None and _NAME.fullmatch(h[0]):
                args = mend_args(unmark(s[h[1]:]).strip())
                if args is not None:
                    diag("TOOL_ARGS_MENDED", f"{h[0]}: a quote behind a bare value left out")
                    s = s[:h[1]] + _dumps(args)
                elif need.get(h[0]):
                    diag("TOOL_ARGS_UNREADABLE", f"{h[0]}: {len(s)} chars are no JSON, sent without arguments; starts {unmark(s)[:80]!r}")
                    s = s[:h[1]] + "{}"
            out.append(CALL + s)
        return "".join(out)

    def unread(self, text):
        return bool(text) and not self.parse_calls(self.mend(text, None), None)  # (no tools: none is emptied)

    def parse_calls(self, text, tools, ended=False):
        return [c for c in map(read_call, _segments(text)) if c is not None]

    def leftover(self, text):
        bad = [s for s in _segments(text) if read_call(s) is None]
        if bad:
            diag("TOOL_CALL_BROKEN", f"{len(bad)} of {len(_segments(text))} calls do not parse, returned as text; the first "
                                     f"starts {unmark(bad[0])[:80]!r}")
        return "".join(unmark(CALL + s) for s in bad)

    def split_cut(self, parser):
        t = parser.tool_text
        k = t.rfind(CALL)
        if k < 0 or read_call(t[k + len(CALL):], done=False) is not None:
            return t, ""
        return t[:k], t[k:]

    def marks(self, tok):
        return {i: mark(t) for t in TAGS for i in [tok.token_to_id(t)] if i is not None}

    def think_ids(self, tok, default):
        return MistralThinkIds(tok)

    def tier(self):
        return MistralTier

    def stop_spans(self, text_mk):
        return content_spans(text_mk)

    def cut_open(self, text_mk):
        p = MistralParser()
        p.feed(text_mk)
        p.feed("", final=True)
        return p.mode != "content"  # (after a whole call it is content again)

    def reply_content(self, text_mk):
        p, out, calls = MistralParser(), {"reasoning": "", "content": ""}, []
        for kind, t in p.feed(text_mk) + p.feed("", final=True):
            out[kind] += t
        for s in _segments(self.mend(p.tool_text, None)):  # (the client has the mended call and sends that back)
            c = read_call(s)
            if c is None:
                out["content"] += unmark(CALL + s)  # (as leftover / plain give it to the client)
            else:
                calls.append(c)
        return out["reasoning"].strip(), out["content"].strip(), calls

    def answer_call(self, job):
        p = MistralParser()
        parts = p.feed(job.text_mk) + p.feed("", final=True)
        return "".join(t for k, t in parts if k == "content"), bool(self.parse_calls(self.mend(p.tool_text, None), None))
