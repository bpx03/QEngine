"""Muse Glimmer 1.5 (Muse Spark Open) chat format for QEngine server.

Prompt ends with `<|start|>assistant` (from chat_template.jinja).
The model emits one or more messages separated by `<|eom|>` and ending with `<|eot|>`:
  [optional `<|start|>assistant`] to=self<|message|>REASONING<|eom|>
  <|start|>assistant to=commentary<|message|>UPDATE<|eom|>
  <|start|>assistant to=FUNC<|message|><atem:function_calls>...</atem:function_calls><|eom|>
  <|start|>assistant to=user<|message|>ANSWER<|eot|>
"""
import ctypes
import html
import json
import re

import numpy as np

from content_markers import OUT_MARK, mark, unmark
from formats.base import ChatFormat

TAGS = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>")
START, MSG, EOM, EOT = (mark(t) for t in TAGS)
EFFORTS = ("low", "medium", "high", "xhigh")

_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>',
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>',
    re.DOTALL,
)


def marks(tok):
    return {i: mark(t) for t in TAGS for i in [tok.token_to_id(t)] if i is not None}


def _partial(s, tags):
    k = s.rfind(OUT_MARK)
    if k < 0 or len(s) - k >= max(map(len, tags)):
        return 0
    tail = s[k:]
    return len(tail) if any(t.startswith(tail) and t != tail for t in tags) else 0


def _text(c):
    if c is None or isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for p in c:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                out.append(p["text"])
            elif isinstance(p, dict) and p.get("type") in ("image", "image_url", "input_image"):
                out.append("[image omitted: this server runs without vision]")
            elif p is not None:
                out.append(json.dumps(p, ensure_ascii=False, default=str))
        return "\n\n".join(x for x in out if x)
    return str(c)


def effort(kw):
    kw = dict(kw)
    think = kw.pop("enable_thinking", True)
    e = kw.get("reasoning_effort")
    if think is False:
        e = "low"
    if isinstance(e, str):
        s = e.strip().lower()
        if s in ("none", "minimal"):
            e = "low"
        elif s == "max":
            e = "xhigh"
        elif s in EFFORTS:
            e = s
    elif isinstance(e, bool):
        e = None
    if e is None:
        kw.pop("reasoning_effort", None)
    else:
        kw["reasoning_effort"] = e
    return kw


_MEDIA_TYPES = ("image", "image_url", "input_image", "video", "video_url", "input_video")


def _prepare_content(c):
    """Preserve multimodal list parts so chat_template.jinja emits <|patch|>/<|video|>;
    otherwise collapse text-only content to a plain string."""
    if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in _MEDIA_TYPES for p in c):
        parts = []
        for p in c:
            if isinstance(p, str):
                if p:
                    parts.append({"type": "text", "text": p})
            elif isinstance(p, dict):
                t = p.get("type", "")
                if t in _MEDIA_TYPES:
                    parts.append(p)
                elif isinstance(p.get("text"), str):
                    parts.append({"type": "text", "text": p["text"]})
                else:
                    parts.append({"type": "text", "text": json.dumps(p, ensure_ascii=False, default=str)})
            elif p is not None:
                parts.append({"type": "text", "text": str(p)})
        return parts
    return _text(c)


def prepare(messages):
    """Prepare OpenAI-shaped messages for Muse Glimmer's chat_template.jinja."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        if "content" in m:
            m["content"] = _prepare_content(m["content"])
        if m.get("role") == "assistant":
            r = m.get("reasoning_content")
            for k in ("reasoning", "thinking"):
                v = m.pop(k, None)
                if r is None and isinstance(v, str):
                    r = v
            if r is not None:
                m["reasoning_content"] = r
            if m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    c = dict(c)
                    f = dict(c.get("function") or {})
                    a = f.get("arguments")
                    if isinstance(a, str):
                        try:
                            a = json.loads(a) if a.strip() else {}
                        except ValueError:
                            a = {"input": a}
                    if not isinstance(a, dict):
                        a = {"input": a}
                    f["arguments"] = a
                    c["function"] = f
                    calls.append(c)
                m["tool_calls"] = calls
            if m.get("content") is None:
                m["content"] = ""
        out.append(m)
    return out


def _recipient_kind(header: str) -> str:
    """Classify header text before `<|message|>` -> 'reasoning' | 'content' | 'tool'."""
    h = unmark(header).strip()
    m = re.search(r"to=([^\s<]+)", h)
    if not m:
        return "content"
    rec = m.group(1).strip()
    if rec == "self":
        return "reasoning"
    if rec in ("user", "commentary"):
        return "content"
    return "tool"


class MuseGlimmerParser:
    """Streaming parser for Muse Spark Open assistant messages."""

    ALL = (START, MSG, EOM, EOT)

    def __init__(self, thinking=True):
        self.state = "header"  # prompt already ended with `<|start|>assistant`
        self.kind = "content"
        self.buf = ""
        self.tool_text = ""
        self.promoted = False
        self.mode = "reasoning" if thinking else "content"
        self.call_at, self.open_at = 0, None

    def feed(self, text, final=False, promote=False):
        out = []
        self.buf += text
        while self.buf:
            if self.state == "body":
                ends = [k for k in (self.buf.find(t) for t in (EOM, EOT, START)) if k >= 0]
                k = min(ends) if ends else -1
                hold = 0 if (k >= 0 or final) else _partial(self.buf, self.ALL)
                body = self.buf[:len(self.buf) - hold] if k < 0 else self.buf[:k]
                if body:
                    if self.kind == "tool":
                        self.tool_text += body
                    else:
                        out.append((self.kind, body))
                if k < 0:
                    self.buf = self.buf[len(self.buf) - hold:] if hold else ""
                    break
                if self.kind == "tool":
                    self.tool_text += EOM
                if self.buf.startswith(EOM, k):
                    self.buf = self.buf[k + len(EOM):]
                elif self.buf.startswith(EOT, k):
                    self.buf = self.buf[k + len(EOT):]
                else:
                    self.buf = self.buf[k:]
                self.state = "header"
                continue

            # header state: wait for `<|message|>`
            k = self.buf.find(MSG)
            if k < 0:
                if final:
                    # Fallback: stray plain text without header
                    s = self.buf
                    for t in self.ALL:
                        s = s.replace(t, "")
                    s = unmark(s)
                    if s.strip() and not s.strip().startswith("to=") and not s.strip().startswith("assistant"):
                        out.append(("content", s))
                    self.buf = ""
                elif len(self.buf) > 256 and OUT_MARK not in self.buf:
                    out.append(("content", self.buf))
                    self.buf = ""
                    self.state = "body"
                    self.kind = "content"
                break

            hdr = self.buf[:k]
            self.kind = _recipient_kind(hdr)
            self.mode = self.kind
            if self.kind == "tool":
                self.call_at = len(self.tool_text)
            self.buf = self.buf[k + len(MSG):]
            self.state = "body"

        if final and self.state == "body" and self.kind == "tool" and not self.tool_text.endswith(EOM):
            self.open_at = self.call_at
            self.tool_text += EOM
        return [(kd, unmark(t)) for kd, t in out if t]


def _coerce_param(raw: str, schema: dict | None):
    if schema and isinstance(schema, dict):
        t = schema.get("type")
        if t in ("integer", "number", "boolean", "array", "object", "null"):
            try:
                return json.loads(raw.strip())
            except ValueError:
                pass
    s = raw.strip()
    if s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except ValueError:
            pass
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except ValueError:
            pass
    return raw


def parse_calls(tool_text, tools=None):
    schemas = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and fn.get("name"):
            props = ((fn.get("parameters") or {}).get("properties")) or {}
            schemas[fn["name"]] = props

    clean = unmark(tool_text)
    calls = []
    for m in _INVOKE_RE.finditer(clean):
        name = html.unescape(m.group(1)).strip()
        body = m.group(2)
        props = schemas.get(name, {})
        args = {}
        for pm in _PARAM_RE.finditer(body):
            pname = html.unescape(pm.group(1)).strip()
            pval = pm.group(2)
            args[pname] = _coerce_param(pval, props.get(pname))
        calls.append({"name": name, "arguments": args})
    return calls


def stop_spans(text_mk):
    """Content body (start, end) spans in text_mk where client stop sequences may match, plus whether
    text_mk ends inside an open content body. Never matches inside `to=self` reasoning or tool calls."""
    spans, u, n = [], 0, len(text_mk)
    while u < n:
        m = text_mk.find(MSG, u)
        if m < 0:
            # No header tag yet; if plain unheaded text (e.g. raw json_schema), treat as content once non-header
            if u == 0 and OUT_MARK not in text_mk and not text_mk.lstrip().startswith("to="):
                return [(0, n)], True
            return spans, False
        kind = _recipient_kind(text_mk[u:m])
        b = m + len(MSG)
        e = min((x for x in (text_mk.find(t, b) for t in (EOM, EOT, START)) if x >= 0), default=-1)
        if kind == "content":
            spans.append((b, n if e < 0 else e))
        if e < 0:
            return spans, kind == "content"
        if text_mk.startswith(EOM, e):
            u = e + len(EOM)
        elif text_mk.startswith(EOT, e):
            u = e + len(EOT)
        else:
            u = e
    return spans, False


def answer_start(text_mk):
    """Offset where client stop sequences may begin matching (first content body), else None."""
    spans, _ = stop_spans(text_mk)
    return spans[0][0] if spans else None


class LogprobTrack:
    """Tracks whether the latest emitted token belongs to a `to=user` / `to=commentary` content body."""

    def __init__(self, tok):
        self.tok = tok
        self.start = tok.token_to_id("<|start|>")
        self.msg = tok.token_to_id("<|message|>")
        self.eom = tok.token_to_id("<|eom|>")
        self.eot = tok.token_to_id("<|eot|>")
        self.state = "hdr"
        self.kind = "content"
        self.hdr = []
        self.last_content = False

    def feed(self, t):
        t = int(t)
        if self.state == "body":
            if t in (self.eom, self.eot, self.start):
                self.state = "hdr"
                self.hdr = []
                self.last_content = False
            else:
                self.last_content = (self.kind == "content")
            return self.last_content
        if t == self.msg:
            hdr_s = self.tok.decode(self.hdr, skip_special_tokens=False)
            self.kind = _recipient_kind(hdr_s)
            self.state = "body"
            self.hdr = []
            self.last_content = False
            return False
        self.hdr.append(t)
        # Raw unheaded output (e.g. json_schema) has no header tags
        if len(self.hdr) == 1:
            s0 = self.tok.decode([t], skip_special_tokens=False)
            if t not in (self.start, self.eom, self.eot) and not s0.lstrip().startswith(("to", "assistant")):
                self.state = "body"
                self.kind = "content"
                self.last_content = True
                return True
        self.last_content = False
        return False


def _mask_of(ids, words):
    m = np.zeros(words, np.uint32)
    for t in ids:
        if t is not None and 0 <= t < 32 * words:
            m[t >> 5] |= np.uint32(1 << (t & 31))
    return m


def _all_but(ids, words):
    m = np.full(words, 0xFFFFFFFF, np.uint32)
    for t in ids:
        if t is not None and 0 <= t < 32 * words:
            m[t >> 5] &= np.uint32(~(1 << (t & 31)) & 0xFFFFFFFF)
    return m


class MuseGlimmerTier:
    """tool_choice on Muse Glimmer 1.5 (server/features/tool_choice.py's Tier interface).

    Prompt ends with `<|start|>assistant`. Assistant turns consist of messages:
      - reasoning: ` to=self<|message|>...<|eom|>`
      - answer:    `[<|start|>assistant] to=user<|message|>...<|eot|>`
      - tool call: `[<|start|>assistant] to=NAME<|message|><atem:function_calls>\\n<atem:invoke name="NAME">\\n...`
    """

    def __init__(self, tok, think_ids, eos, im_start):
        self.tok = tok
        self.start = tok.token_to_id("<|start|>")
        self.message = tok.token_to_id("<|message|>")
        self.eom = tok.token_to_id("<|eom|>")
        self.eot = tok.token_to_id("<|eot|>")
        self.ok = None not in (self.start, self.message, self.eom, self.eot)
        self.eos = set(eos)
        self.blocked_think = {self.start, self.eot, *self.eos}
        self._tries = {}
        self._masks = {}

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def none_ids(self):
        return []  # multi-token `to=<tool>` headers; enforced via MuseGlimmerToolMatcher

    def _call_header(self, lead, name):
        base = f'{lead} to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
        h = self.enc(base)
        for tail in ('<atem:parameter name="x">v</atem:parameter>\n', '</atem:invoke>\n'):
            f = self.enc(base + tail)
            k = 0
            while k < len(h) and k < len(f) and h[k] == f[k]:
                k += 1
            h = h[:k]
        return h

    def headers(self, mode, names, first):
        key = (mode, tuple(names), first)
        t = self._tries.get(key)
        if t is None:
            lead = "" if first else "<|start|>assistant"
            root = {}

            def add(toks, kind):
                node = root
                for x in toks:
                    node = node.setdefault(x, {})
                node[None] = kind

            if mode == "none":
                add(self.enc(lead + " to=self<|message|>"), "body")
                add(self.enc(lead + " to=user<|message|>"), "body")
            else:
                if first:
                    add(self.enc(lead + " to=self<|message|>"), "body")
                for n in names:
                    add(self._call_header(lead, n), "free")
            if len(self._tries) > 256:
                self._tries.clear()
            t = self._tries[key] = root
        return t

    def body_mask(self, mode, words):
        m = self._masks.get((mode, words))
        if m is None:
            blocked = [self.start] if mode == "none" else [self.start, self.eot, *self.eos]
            m = _all_but(blocked, words)
            self._masks[(mode, words)] = m
        return m

    def matcher(self, spec, opens_in_think):
        mode = "none" if spec["mode"] == "none" else "required"
        return MuseGlimmerToolMatcher(self, mode, spec.get("names") or [])


class MuseGlimmerToolMatcher:
    """Header-trie + body automaton for Muse Glimmer tool_choice (llguidance matcher interface)."""

    def __init__(self, tier, mode, names):
        self.t, self.mode, self.names = tier, mode, names
        self.state, self.node = "hdr", tier.headers(mode, names, True)
        self.hist, self.error = [], None

    def _step(self, tok):
        st, node = self.state, self.node
        if st == "free":
            return st, node
        if st == "body":
            if tok == self.t.start or (self.mode != "none" and (tok == self.t.eot or tok in self.t.eos)):
                return None
            if tok == self.t.eom:
                return "hdr", self.t.headers(self.mode, self.names, False)
            return st, node
        nxt = node.get(tok)
        if nxt is None:
            return None
        if None in nxt and len(nxt) == 1:
            return (nxt[None], None)
        return "hdr", nxt

    def consume_token(self, tok):
        r = self._step(int(tok))
        if r is None:
            self.error = f"tool_choice: token {tok} not allowed in state {self.state}"
            return False
        self.hist.append((self.state, self.node))
        if len(self.hist) > 1024:
            del self.hist[:-512]
        self.state, self.node = r
        return True

    def rollback(self, n):
        if n > len(self.hist):
            raise ValueError(f"tool_choice: rollback of {n} tokens, only {len(self.hist)} kept")
        for _ in range(n):
            self.state, self.node = self.hist.pop()
        self.error = None

    def compute_ff_tokens(self):
        out, node = [], self.node
        if self.state != "hdr":
            return out
        while node is not None and len(node) == 1 and None not in node:
            (tok, node), = node.items()
            out.append(tok)
        return out

    def unsafe_compute_mask_ptr(self, ptr, nbytes):
        words = nbytes // 4
        if self.state == "hdr":
            m = _mask_of([t for t in self.node if t is not None], words)
        elif self.state == "body":
            m = self.t.body_mask(self.mode, words)
        else:
            m = _all_but([], words)
        ctypes.memmove(ptr, m.ctypes.data, words * 4)

    def is_stopped(self):
        return False

    def is_accepting(self):
        return self.mode == "none" or self.state == "free"

    def is_error(self):
        return self.error is not None

    def get_error(self):
        return self.error or ""

    def released(self):
        return self.state == "free" or (self.state == "hdr" and self.node.get(None) == "free")


class MuseGlimmerFormat(ChatFormat):
    name = "muse_glimmer"
    Parser = MuseGlimmerParser
    CALL_TOKEN = "<atem:function_calls>"
    CALL_TAGS = ("<atem:function_calls>", "</atem:function_calls>")
    CALL_TEXT = True
    VALUE_TAGS = ("<atem:parameter", "</atem:parameter>")
    CALL_ENDS = ("</atem:invoke>", "</atem:function_calls>")
    stop_spans = staticmethod(stop_spans)

    def tier(self):
        return MuseGlimmerTier

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        return gen.tmpl.render(r_msgs, r_tools, **effort(kw))

    def prepare(self, messages):
        return prepare(messages)

    def split_cut(self, parser):
        k = parser.open_at
        return (parser.tool_text, "") if k is None else (parser.tool_text[:k], parser.tool_text[k:])

    def parse_calls(self, text, tools, ended=False):
        return parse_calls(text, tools)

    def plain(self, tool_text):
        for t in (START, MSG, EOM, EOT):
            tool_text = tool_text.replace(t, "")
        return unmark(tool_text)

    def marks(self, tok):
        return marks(tok)

    def answer_call(self, job):
        p = MuseGlimmerParser()
        parts = p.feed(job.text_mk, final=True)
        return "".join(t for k, t in parts if k == "content"), bool(parse_calls(p.tool_text))
