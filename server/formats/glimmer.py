"""Muse Glimmer 1.5 chat format: history for the model's own template, the streaming reply parser and the tool calls.

The prompt ends with `<|start|>assistant`; the reply goes on inside that header and may hold several messages:
   to=self<|message|>REASONING<|eom|><|start|>assistant to=commentary<|message|>TEXT<|eom|>
  <|start|>assistant to=NAME<|message|><atem:function_calls>
  <atem:invoke name="NAME">
  <atem:parameter name="KEY">VALUE</atem:parameter>
  </atem:invoke>
  </atem:function_calls><|eot|>
to=user is the answer. One call per message; parallel calls are consecutive messages. <|eot|> ends the turn (an end token:
the parser may not see it). Strings and scalars are written as they are, lists and objects as JSON.
Only the real control tokens count (content_markers.mark): the same strings written as text are text.
Thinking budget, tool_choice and structured output work on the headers: formats/glimmer_masks.py.
"""
import html
import json
import re

from content_markers import OUT_MARK, mark, unmark
from core.history import once
from core.runtime import diag
from features.think_budget import EffortRules
from formats.base import ChatFormat
from formats.dates import Dates
from formats.glimmer_masks import GlimmerThinkIds, GlimmerTier, SchemaReply
from formats.settled import Rule
from formats.tools import _schema_types, _tool_props, coerce_tool_arg

TAGS = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>")
START, MESSAGE, EOM, EOT = (mark(t) for t in TAGS)
_RECIPIENT = re.compile(r"\bto=(\S+)")
_INVOKE = re.compile(r'<atem:invoke name="([^"]*)">[ \t]*\n?')
_PARAM = re.compile(r'<atem:parameter name="([^"]*)">')
# what may stand in front of the call in its message. Behind anything else it is text that a value of a call in an unreadable form quotes (a file
# about this format), and running it would run the example (as [tc-quoted] in formats/qwen.py)
_CALL_HEAD = re.compile(r"\s*(?:<atem:function_calls>\s*)?")
_SECOND = re.compile(r"</atem:invoke>\s*<atem:invoke\s")
_CALL = re.compile(r"to=(\S+?)" + re.escape(MESSAGE) + r"(.*?)" + re.escape(EOM), re.S)
_NEXT = re.compile(r'</atem:parameter>\s*(?:<atem:parameter name="([^"]*)">|</atem:invoke>\s*(?:</atem:function_calls>\s*)?\Z)')
_TAG = re.compile(r"</?atem:")
END_PARAM, END_INVOKE, END_CALLS = "</atem:parameter>", "</atem:invoke>", "</atem:function_calls>"
EFFORTS = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
BOS = "<|begin_of_text|>"


def prepare(messages):
    """OpenAI history -> what the template reads: tool-call arguments as objects (it refuses a JSON string), and the tool's name in every
    result. Clients send only the call's id; the template then goes through all messages for each result (450 messages: 91 ms, now 8)."""
    names = {c["id"]: (c.get("function") or {}).get("name") for m in messages for c in m.get("tool_calls") or () if c.get("id") is not None}   # (an id used twice: the last one, as there)

    def one(m, name):
        if name:
            return dict(m, name=name)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c.get("function") or {})
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a) if a.strip() else {}
                    except ValueError:
                        pass
                f["arguments"] = a if isinstance(a, dict) else {} if a is None else {"input": a}
                calls.append(dict(c, function=f))
            m = dict(m, tool_calls=calls)
        return m
    out = []
    for m in messages:
        i = m.get("tool_call_id") if m.get("role") == "tool" and not m.get("name") else None
        name = names.get(i, i) if i is not None else None   # (no such call: the id stands for the name, as there)
        out.append(once(m, "prepared", lambda: one(m, name), (name,)))
    return out


def effort(kw):
    """The template's reasoning_effort. The model always reasons: thinking off = the lowest strength."""
    kw = dict(kw)
    e = kw.pop("reasoning_effort", None)
    if kw.pop("enable_thinking", True) is False:
        e = "low"
    if e is not None:   # (an unknown level goes to the template, which refuses it: HTTP 400)
        kw["reasoning_effort"] = EFFORTS.get(e.strip().lower(), e) if isinstance(e, str) else e
    return kw


class GlimmerParser:
    """Streaming split of a reply: feed(text, final) -> [(kind, text)]. tool_text keeps the calls as
    `to=NAME<|message|>BODY<|eom|>` with real-token marks."""

    def __init__(self, thinking=True):
        self.state = "header"  # header: text up to <|message|>; body: the message; wait: behind its end
        self.kind = None
        self.buf = self.tool_text = ""
        self.mode = "reasoning"
        self.promoted = False
        self.open_at = None    # where in tool_text the call begins that the reply ended in
        self.said = False      # a content message has begun: the next one starts a new paragraph

    def _begin(self, head):
        r = _RECIPIENT.search(unmark(head))
        to = r.group(1) if r else "user"   # (no recipient: an answer is lost otherwise)
        self.kind = self.mode = {"self": "reasoning", "user": "content", "commentary": "content"}.get(to, "tool")
        out = []
        if self.kind == "tool":
            self.open_at = len(self.tool_text)
            self.tool_text += "to=" + to + MESSAGE
        elif self.kind == "content":
            if self.said:
                out.append(("content", "\n\n"))
            self.said = True
        return out

    def feed(self, text, final=False, promote=False):
        out = []
        self.buf += text
        while self.buf:
            if self.state == "wait":
                k = self.buf.find(START)
                if k < 0:
                    if final or OUT_MARK not in self.buf and len(self.buf) > 64:   # text outside a message
                        s = self._plain(self.buf)
                        if s.strip():
                            out.append(("content", s))
                        self.buf = ""
                    break
                if self.buf[:k].strip():
                    out.append(("content", self._plain(self.buf[:k])))
                self.buf = self.buf[k + len(START):]
                self.state = "header"
                continue
            if self.state == "header":
                k = self.buf.find(MESSAGE)
                if k < 0:
                    if final:   # cut inside a header: that is no text; anything longer is
                        h = unmark(self.buf).strip()
                        if h and not re.fullmatch(r"(?:assistant)?\s*(?:t|to|to=\S*)?", h):
                            out.append(("content", self._plain(self.buf)))
                        self.buf = ""
                    break
                out += self._begin(self.buf[:k])
                self.buf = self.buf[k + len(MESSAGE):]
                self.state = "body"
                continue
            k, tag = min(((self.buf.find(t), t) for t in (EOM, EOT, START) if t in self.buf), default=(-1, None))
            body = self.buf if k < 0 else self.buf[:k]
            hold = 0
            if k < 0 and not final:   # a control token split over two feeds
                h = body.rfind(OUT_MARK)
                if h >= 0 and any(t.startswith(body[h:]) for t in (EOM, EOT, START)):
                    hold = len(body) - h
                    body = body[:h]
            if self.kind == "tool":
                self.tool_text += body
            elif body:
                out.append((self.kind, body))
            if k < 0:
                self.buf = self.buf[len(self.buf) - hold:] if hold else ""
                break
            if self.kind == "tool":
                self.tool_text += EOM
                self.open_at = None
            self.buf = self.buf[k:] if tag == START else self.buf[k + len(tag):]   # (START: the end token was left out)
            self.state = "wait"
        if final and self.state == "body" and self.kind == "tool" and self.open_at is not None:
            self.tool_text += EOM   # (the server stops at <|eot|>, or the reply was cut: split_cut)
        return [(k, unmark(t)) for k, t in out if t]

    @staticmethod
    def _plain(s):
        for t in (START, MESSAGE, EOM, EOT):
            s = s.replace(t, "")
        return s


def _tail(body):
    """(the call without its last closing tags, </atem:invoke> was there and no value is open)"""
    t, end = body, False
    for tag in (END_CALLS, END_INVOKE):
        if t.rstrip().endswith(tag):
            t, end = t.rstrip()[:-len(tag)], tag == END_INVOKE
    return t, end and (t.rstrip().endswith(END_PARAM) or not _PARAM.search(t))


def json_call(to, body):
    """(name, arguments) of a call that has one JSON object in place of the parameter tags, header and call tags around it or not; else None"""
    m = _INVOKE.search(body)
    if m and not _CALL_HEAD.fullmatch(body, 0, m.start()):
        return None
    t = _tail(body[m.end() if m else _CALL_HEAD.match(body).end():])[0].strip()
    if not t.startswith("{"):
        return None
    try:
        a = json.loads(t, strict=False)
    except (ValueError, RecursionError):
        return None
    return (html.unescape(m.group(1)) if m else to, a) if isinstance(a, dict) else None


def _plain_from(body):
    """Where the plain end of a call begins: the first closing tag of a parameter behind which nothing but whole parameters without a tag in their values comes, up to the
    end of the call. One look at each tag, from the last one back"""
    t = _tail(body)[0]
    tags, plain, end = [m.start() for m in _TAG.finditer(t)], len(body), len(t)
    for i in range(len(tags) - 1, -1, -2):
        if not t.startswith(END_PARAM, tags[i]) or t[tags[i] + len(END_PARAM):end].strip():
            break
        plain = tags[i]
        if not i or not _PARAM.match(t, tags[i - 1]):
            break
        end = tags[i - 1]
    return plain


def read_call(body, props, ended):
    """One message's call, or None. Nothing but its own tags may stand in front of it and of its first parameter. A value ends at a closing tag that the next parameter or the end of the call follows; where
    the schema is known, a parameter it does not have, or one that was already given, is text of the value (a file that quotes
    this format), but behind a value that opens no tag, in the plain end of a call (_plain_from) or whole and right in front of one that the tool has and that is new: the
    model writes parameters that a tool does not have (#228), also between a path and a text that quotes this format. Given twice: the last one."""
    m = _INVOKE.search(body)
    if not m or not _CALL_HEAD.fullmatch(body, 0, m.start()):
        return None
    name, pos, args = html.unescape(m.group(1)), m.end(), {}
    known = props.get(name)
    t, whole = _tail(body)
    if not whole:
        if not ended:
            return None
        if _PARAM.search(t) and not t.rstrip().endswith(END_PARAM):   # the model ended the message itself: close it
            t = t.removesuffix("\n") + END_PARAM
        body = t + END_INVOKE
    p = _PARAM.search(body, pos)
    if body[pos:p.start() if p else len(_tail(body)[0])].strip():   # (a broken parameter tag, or something else than parameters)
        return None
    plain = None
    new = lambda k: html.unescape(k) in known and html.unescape(k) not in args and html.unescape(k) != key  # noqa: E731

    def whole_one(at):  # the value that begins at `at` has no tag in it, and a new parameter of the tool follows
        t = _TAG.search(body, at)
        n = _NEXT.match(body, t.start()) if t else None
        return n is not None and n.group(1) is not None and new(n.group(1))
    while p:
        key, start, at = html.unescape(p.group(1)), p.end(), p.end()
        opens = None  # the first tag that the value opens
        while True:
            e = _NEXT.search(body, at)
            if not e:
                return None
            k = e.group(1)
            if k is None or not known or new(k):
                break
            if plain is None:
                plain = _plain_from(body)
            if opens is None:
                opens = body.find("<atem:", start)  # (the parameter found is one: never -1)
            if e.start() < opens and (plain <= e.start() or whole_one(e.end())):
                break
            at = e.start() + len(END_PARAM)
        sch = (known or {}).get(key)
        raw = body[start:e.start()]
        args[key] = raw if _schema_types(sch) == {"string"} else coerce_tool_arg(raw, sch)
        p = _PARAM.search(body, e.start() + len(END_PARAM)) if k is not None else None
    return {"name": name, "arguments": args}


def _once(to, props, any_tool=False):
    """The tool a message goes to: a recipient written twice (`to=Read.Read`) is that tool, unless the request has one of the doubled name"""
    n = to[:len(to) // 2]
    return n if n and to == f"{n}.{n}" and to not in props and (n in props or any_tool) else to


def message_call(to, body, props, ended, any_tool=False):
    """The call of a message to `to`, None: none that can be read. A JSON object for the parameters has only one reading: taken when the model
    ended the message itself and the tool is one of the request (any_tool: the request is not known here).
    A message to one tool of the request that holds the call of another one is not that call: a file sent as it is, which begins with an example.
    The recipient's own name written twice (`Bash.Bash`, 1 call of 183 in our agent runs) is that tool, in the header too (_once)"""
    to = _once(to, props, any_tool)
    m = _INVOKE.search(body)
    if m and (to in props or any_tool) and html.unescape(m.group(1)) == f"{to}.{to}" and m.group(1) not in props:
        body = body[:m.start(1)] + html.escape(to) + body[m.end(1):]
    c = read_call(body, props, ended)
    if c is None and ended:
        j = json_call(to, body)
        if j is not None and (any_tool or j[0] in props):
            c = {"name": j[0], "arguments": j[1]}
    return None if c is not None and to in props and c["name"] != to else c


def parse_calls(tool_text, tools=None, ended=False, any_tool=False):
    props = _tool_props(tools)
    calls = (message_call(m.group(1), unmark(m.group(2)), props, ended, any_tool) for m in _CALL.finditer(tool_text))
    return [c for c in calls if c is not None]


def _escaped(x):
    """x with the changes the template makes to text (its macro esc), in every string"""
    if isinstance(x, str):
        return x.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
    if isinstance(x, dict):
        return {_escaped(k): _escaped(v) for k, v in x.items()}
    return [_escaped(v) for v in x] if isinstance(x, list) else x


class GlimmerFormat(ChatFormat):
    name = "glimmer"
    REPLY_TAGS = (*TAGS, "<|end_of_text|>")
    CALL_ENDS = ()      # (client stop strings match the content messages only: stop_spans)
    CALL_TOKEN = "<atem:function_calls>"   # (text, no control token: without masks a call is only known by its recipient)
    VERBATIM = True     # the template replays a reply as it was
    TURN_END = "<|eot|>"
    Parser = GlimmerParser
    effort_rules = EffortRules("muse glimmer 1.5", ("low", "medium", "high", "xhigh"), "xhigh", None,
                               client={"minimal": "low", "max": "xhigh"}, refuses=True)

    def __init__(self):
        self.dates = Dates()

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        kw = effort(kw)
        if kw.get("current_date") is None:   # (a client may set it: chat_template_kwargs)
            kw["current_date"] = self.dates.of(r_msgs)
        mk = getattr(gen, "marks", None)
        if kw.get("response_format") and mk is not None:   # (text of the request, as the messages and tools)
            kw["response_format"] = mk.protect(kw["response_format"])
        return gen.tmpl.render(r_msgs, r_tools, **{"bos_token": BOS, **kw})

    def schema_kw(self, kw, schema, body):
        """The template writes the schema into the system message (for json_object, as the vendor, nothing); the reasoning stays on"""
        rf = body.get("response_format") or {}
        if rf.get("type") != "json_object":
            kw["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}

    def structured(self, tok, c):
        c.m = SchemaReply(tok, c.m)

    def think_ids(self, tok, default):
        return GlimmerThinkIds(tok)

    def tier(self):
        return GlimmerTier

    def prepare(self, messages):
        return prepare(messages)

    def settled(self, template):
        """Every message for itself, but for the end of a call in front of another message of the model"""
        if template == "bd8a3b7a6461795f":
            return Rule(dict.fromkeys(("bos_token", "current_date", "reasoning_effort", "response_format")))

    def system_end(self, tok, ids):
        """Behind the first <|eot|>: instructions, tools and settings, the same for every conversation of a client."""
        t = tok.token_to_id("<|eot|>")
        return ids.index(t) + 1 if t in ids else 0

    def split_cut(self, parser):
        k = parser.open_at
        return (parser.tool_text, "") if k is None else (parser.tool_text[:k], parser.tool_text[k:])

    def parse_calls(self, text, tools, ended=False):
        return parse_calls(text, tools, ended)

    def mend(self, tool_text, tools):
        """The calls of a reply that the model ended itself. One that cannot be read (message_call) goes out without arguments when it is for a
        tool of the request that has required ones: the client refuses it, the model reads the error and writes it again. As text it
        would end an agent's session, and a guess could write a wrong file."""
        need = {f.get("name"): (f.get("parameters") or {}).get("required") for t in tools or [] for f in [t.get("function", t)]}
        props = _tool_props(tools)

        def one(m):
            to, body = _once(m.group(1), props), unmark(m.group(2))
            if message_call(to, body, props, True) is not None:
                if _SECOND.search(body):   # (one message, one call: a second one behind it is text of the last value, as a quote would be)
                    diag("TOOL_CALL_SECOND", f"{to}: the message holds another call behind its first, taken as text of its last value")
                return m.group()
            diag("TOOL_ARGS_UNREADABLE", f"{to}: {len(body)} chars are no call, {'sent without arguments' if need.get(to) else 'no call goes out'}; "
                                         f"starts {body[:80]!r}")
            return f'to={to}{MESSAGE}<atem:invoke name="{html.escape(to)}">\n{END_INVOKE}{EOM}' if need.get(to) else m.group()
        return _CALL.sub(one, tool_text)

    def cut_open(self, text_mk):
        """Only a reply that was cut inside a text for the client goes on as the client has it"""
        p = GlimmerParser()
        p.feed(text_mk)
        return p.state != "body" or p.kind != "content"

    def reply_content(self, text_mk):
        """None: a message's header is not the assistant's (the model wrote another role's turn): such tokens never go back into a prompt"""
        heads = re.split(re.escape(START), "assistant" + text_mk)
        if not all(re.match(r"assistant\s*(?:to=\S+?)?\s*" + re.escape(MESSAGE), h) for h in heads):
            return None
        p, out = GlimmerParser(), {"reasoning": "", "content": ""}
        for kind, t in p.feed(text_mk) + p.feed("", final=True):
            out[kind] += t
        calls = parse_calls(p.tool_text, None, True, True)
        if not calls:   # (what the client got then: tool_calls_or_text)
            out["content"] += self.plain(p.tool_text)
        return _escaped(out["reasoning"].strip()), _escaped(out["content"].strip()), _escaped(calls)

    def plain(self, tool_text):
        return unmark(re.sub(r"to=\S+?" + re.escape(MESSAGE), "", tool_text).replace(EOM, ""))

    def marks(self, tok):
        return {i: mark(t) for t in TAGS for i in [tok.token_to_id(t)] if i is not None}

    def stop_spans(self, text_mk):
        """(spans of the bodies the client sees as content, the text ends inside one)"""
        spans, u, head = [], 0, 0
        while True:
            b = text_mk.find(MESSAGE, u)
            if b < 0:
                return spans, False
            r = _RECIPIENT.search(unmark(text_mk[head:b]))
            seen = not r or r.group(1) in ("user", "commentary")
            b += len(MESSAGE)
            e = min((x for x in (text_mk.find(t, b) for t in (EOM, EOT, START)) if x >= 0), default=-1)
            if seen:
                spans.append((b, len(text_mk) if e < 0 else e))
            if e < 0:
                return spans, seen
            u = head = e

    def answer_call(self, job):
        p = GlimmerParser()
        parts = p.feed(job.text_mk, final=True)
        return "".join(t for k, t in parts if k == "content"), bool(p.tool_text and parse_calls(p.tool_text, None, job.model_ended(), True))
