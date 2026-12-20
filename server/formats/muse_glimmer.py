"""Muse Glimmer 1.5 (Muse Spark Open) chat format for QEngine server.

Prompt ends with `<|start|>assistant` (from chat_template.jinja).
The model emits one or more messages separated by `<|eom|>` and ending with `<|eot|>`:
  [optional `<|start|>assistant`] to=self<|message|>REASONING<|eom|>
  <|start|>assistant to=commentary<|message|>UPDATE<|eom|>
  <|start|>assistant to=FUNC<|message|><atem:function_calls>...</atem:function_calls><|eom|>
  <|start|>assistant to=user<|message|>ANSWER<|eot|>
"""
import html
import json
import re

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


def prepare(messages):
    """Prepare OpenAI-shaped messages for Muse Glimmer's chat_template.jinja."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        if "content" in m:
            m["content"] = _text(m["content"])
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


class MuseGlimmerFormat(ChatFormat):
    name = "muse_glimmer"
    Parser = MuseGlimmerParser
    CALL_TOKEN = "<atem:function_calls>"
    CALL_TAGS = ("<atem:function_calls>", "</atem:function_calls>")
    CALL_TEXT = True
    VALUE_TAGS = ("<atem:parameter", "</atem:parameter>")
    CALL_ENDS = ("</atem:invoke>", "</atem:function_calls>")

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
