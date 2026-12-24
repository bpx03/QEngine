"""Qwen chat format (27B, Flash-Next, Qwen4-35B-A3B): the streaming reply parser, the <tool_call> /
<function=..><parameter=..> tool-call parser and the prompt render rules."""
import re

from content_markers import OUT_MARK, mark, unmark
from core.runtime import diag, diag_dump
from formats.base import ChatFormat
from formats.settled import Rule
from formats.tools import _tool_props, coerce_tool_arg, open_tag_nogt


class Parser:
    """Splits generated text into reasoning / content / tool calls, holding back partial tags. The tags
    are the real tokens (marked by Detok, see server/content_markers.py); the same strings written as
    plain text are text. tool_text keeps the marks (parse_tool_calls reads them)."""

    THINK, END_THINK, CALL = mark("<think>"), mark("</think>"), mark("<tool_call>")
    TAGS = (THINK, END_THINK, CALL)
    END_CALL = mark("</tool_call>")
    CALL_BODY = "\n<function="  # what follows the tag in a call (the template's form, what parse_tool_calls needs)

    def __init__(self, thinking):
        self.mode = "reasoning" if thinking else "content"
        self.buf = ""
        self.tool_text = ""
        self.lead = False  # right after </think>: newlines before the answer are dropped, also in later chunks
        # no content text yet (the reply's start or right after a </think>): only here a real <think> opens reasoning.
        # Once the answer has begun it is text, as a stray </think> is. Kept as state, because a step can end anywhere
        # in the tokens (draft counts follow measured step times): whitespace waits here until the next thing is known.
        self.fresh = True
        self.promoted = False  # the reply's last calls, inside an open block, went to tool_text

    HOLD = 12  # longest tag

    def _hold(self, s):
        # length of the longest suffix of s that is a prefix of a tag we may still see
        for n in range(min(len(s), self.HOLD), 0, -1):
            if any(t.startswith(s[-n:]) for t in self.TAGS):
                return n
        return 0

    def feed(self, text, final=False, promote=False):
        """Returns list of (kind, text) with kind in reasoning/content. promote (with final): Job.call_in_block said yes."""
        out = []
        self.buf += text
        while True:
            if self.mode == "tool":
                self.tool_text += self.buf
                self.buf = ""
                break
            if self.lead and self.mode == "content":
                self.buf = self.buf.lstrip("\n")
                if not self.buf:
                    break
                self.lead = False
            if self.mode == "content" and self.fresh:
                b = self.buf.lstrip()
                if b.startswith(self.THINK):  # model re-opened a think block
                    self.buf = b[len(self.THINK):]
                    self.mode = "reasoning"
                    continue
                if not final and self.THINK.startswith(b):  # whitespace or part of the tag so far: undecided
                    break
                self.fresh = False
            tag = self.END_THINK if self.mode == "reasoning" else self.CALL
            i = self.buf.find(tag)
            if self.mode == "reasoning" and i < 0 and self.CALL in self.buf:
                # a real <tool_call> inside an open block. Not followed by the call's form it is reasoning text at once.
                # A call waits for what follows: calls that end a reply the model ended itself are its calls (`promote`:
                # Job.call_in_block; the template writes them after the block, but an agent harness would see a stop and no
                # call). More reasoning, a later </think> or any other end means quoted: reasoning text, as before.
                j = self.buf.find(self.CALL)
                if j:
                    out.append((self.mode, self.buf[:j]))
                    self.buf = self.buf[j:]
                p = 0  # end of the complete calls so far
                tag_text = False
                while True:
                    b = self.buf[p:].lstrip()
                    q = len(self.buf) - len(b)
                    if not b.startswith(self.CALL):
                        break
                    r = b[len(self.CALL):]
                    if not r.startswith(self.CALL_BODY):
                        if self.CALL_BODY.startswith(r):
                            b = None  # the form can still come
                        else:
                            tag_text = True
                        break
                    e = self.buf.find(self.END_CALL, q)
                    if e < 0:
                        b = None  # a call in progress
                        break
                    p = e + len(self.END_CALL)
                if tag_text:
                    out.append((self.mode, self.buf[:q + len(self.CALL)]))
                    self.buf = self.buf[q + len(self.CALL):]
                    continue
                if not final:
                    if b is None or self.CALL.startswith(b) or self.END_THINK.startswith(b):
                        break  # undecided (whitespace or part of a tag counts as "startswith")
                    out.append((self.mode, self.buf[:q]))  # other text follows: those calls were quoted
                    self.buf = self.buf[q:]
                    continue
                if promote and p and b == "":
                    self.promoted = True
                    self.mode, self.tool_text, self.buf = "tool", self.buf, ""
                    continue
            if i >= 0:
                if i:
                    out.append((self.mode, self.buf[:i]))
                if self.mode == "reasoning":
                    self.mode = "content"
                    self.buf = self.buf[i + len(tag):].lstrip("\n")
                    self.lead = True
                else:
                    self.mode = "tool"
                    self.tool_text = self.buf[i:]
                    self.buf = ""
                continue
            keep = 0 if final else self._hold(self.buf)
            emit = self.buf[: len(self.buf) - keep]
            if emit:
                out.append((self.mode, emit))
            self.buf = self.buf[len(self.buf) - keep:]
            break
        return [(k, unmark(t)) for k, t in out if t]


_TC_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>(?=\s*(?:<parameter=|$))", re.S)
# [tc-param-repair] an opening parameter tag without its '>' ("<parameter=usd\n6000\n</parameter>"), at a parameter
# boundary only: the start of the function body or right after a </parameter> (a value's text never starts there)
_TC_PARAM_NOGT = re.compile(r"(\A\s*|</parameter>\s*)<parameter=([^<>=\s]+)\n")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# [tc-close-repair] after the body's last </parameter> (on a line of its own, as the model writes it): only a broken
# closer up to the end, a cut start of a closer without its '>' ('</function', '</f', '<', '</' left before the real
# closer, '<parameter' with no name). _TC_PARAM's lookahead needs the next parameter or the end there, so the whole
# call lost its arguments. Complete tags and other markup ('<p>', '</div') never match.
# [tc-close-cut] only in a reply the model ended itself (ended): a Write cut by max_tokens inside quoted markup looks the
# same and would run with a shortened file. And only when the repaired body reads as complete parameters and nothing else:
# as many <parameter= as </parameter> and as parsed values, so no tag in it is quoted text or a value left open.
_TC_CLOSE_BROKEN = re.compile(r"(?<=\n)</parameter>(\s*</?([a-z_]*)\s*)\Z")
_TC_CLOSERS = ("function", "tool_call", "parameter")
# [tc-quoted] what may stand in front of the '<function=NAME>' of a call inside its block: nothing, or a broken start of the same tag
# ("<function=edit" + newline, then the whole one). Behind anything else it is text that a value of a call in an unreadable form
# quotes (a file about tool calls), and running it would run the example. Plain words too: of 535 real blocks in our dumps 519 had a
# readable tag, none of them with words in front, and broken heads look like words ("bash>", "function=read_file>", "cat> /a/b")
_TC_HEAD = re.compile(r"\s*(?:<function=([^<>\s]*)\s*)?")


def _repair_param_tags(body, props, have):
    """(body with each '<parameter=NAME' + newline at a parameter boundary read as '<parameter=NAME>', [NAME]) or None
    when nothing is repaired. NAME must be a parameter the tool declares (props), or, when the schema lists none, a plain
    identifier; and not a key the call already set (a value that quotes such a tag after a </parameter> of its own text
    keeps its parse). Well-formed calls never match (the pattern needs the newline where '>' belongs)."""
    if "<parameter=" not in body:
        return None
    keys = []

    def sub(m):
        key = m.group(2)
        ok = key in props if props is not None else bool(_IDENT.fullmatch(key))
        if not ok or key in have or key in keys:
            return m.group(0)
        keys.append(key)
        return f"{m.group(1)}<parameter={key}>\n"
    out = _TC_PARAM_NOGT.sub(sub, body)
    return (out, keys) if keys else None


def _repair_close_tag(body, props=None):
    """(body without the broken closer after its last </parameter>, the dropped text) or None (_TC_CLOSE_BROKEN's rule;
    props: the tool's declared parameters). A well-formed body ends with '</parameter>' + whitespace, so it never matches."""
    m = _TC_CLOSE_BROKEN.search(body)
    if not m or not any(t.startswith(m.group(2)) for t in _TC_CLOSERS):
        return None
    cut = body[:m.start(1)]
    fixed = _repair_param_tags(cut, props, {p.group(1).strip() for p in _TC_PARAM.finditer(cut)})
    n = cut.count("<parameter=")
    if n != cut.count("</parameter>") or n != sum(1 for _ in _TC_PARAM.finditer(fixed[0] if fixed else cut)):
        return None
    return cut, m.group(1)


def call_blocks(text):
    """The bodies of a reply's <tool_call> blocks, an open one at the end included."""
    if OUT_MARK in text:  # from Parser: only the real <tool_call> / </tool_call> tokens delimit a call
        return [unmark(b) for b in re.findall(re.escape(mark("<tool_call>")) + "(.*?)(?:" + re.escape(mark("</tool_call>")) + "|$)", text, re.S)]
    return [unmark(b) for b in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S)]  # (L5 escapes)


def whole_tag(block):
    """The match (name, rest) of the whole '<function=NAME>' that opens a block, None without one or when it is quoted (_TC_HEAD)."""
    m = re.search(r"<function=([^<>\n]+)>(.*)", block, re.S)
    head = m and _TC_HEAD.fullmatch(block, 0, m.start())
    return m if head and head.group(1) in (None, "", m.group(1).strip()) else None


def parse_calls(text, tools, ended=False):
    """Qwen / Hermes XML tool calls of a reply's tool text: <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>
    ended: the model ended the reply itself (Job.model_ended); only then a broken closer is repaired."""
    schemas = _tool_props(tools)  # name -> properties of its parameter schema (None: the schema lists none)
    calls = []
    for block in call_blocks(text):
        m = open_tag_nogt(block)
        if m and m[0] in schemas:  # (a tool of the request; its arguments are read as those of any other call)
            name, body = m
            diag("TOOL_OPEN_REPAIRED", f"{name}: '<function=NAME' without its '>' read as '<function=NAME>'")
        else:
            m = whole_tag(block)
            if not m:  # none, or quoted by a value: never run that
                diag("TOOL_NO_CALL", f"a <tool_call> block without a readable call ({len(block)} chars): starts {block[:80]!r}")
                continue
            name, body = m.group(1).strip(), m.group(2)
        # the body ends at the LAST </function> and a value at a </parameter> followed by the next parameter or the
        # end of the body: a value that quotes </parameter> / </function> (a file with a chat template or this
        # server's source) is not cut there (review L6)
        k = body.rfind("</function>")
        quoted = k >= 0 and body[k + len("</function>"):].strip()  # text after it: that </function> is part of a value
        body = body[:k] if k >= 0 else body
        props = schemas.get(name)
        cut = _repair_close_tag(body, props) if ended and not quoted else None
        if cut is not None:
            body = cut[0]
            diag("TOOL_CLOSE_REPAIRED", f"{name}: broken closer {cut[1].strip()!r} after the last </parameter> dropped")
        args = {}
        ms = list(_TC_PARAM.finditer(body))
        found = [(pm.group(1).strip(), pm.group(2)) for pm in ms]
        fixed = _repair_param_tags(body, props, {k for k, _ in found})
        if fixed is not None:
            body, keys = fixed
            diag("TOOL_PARAM_REPAIRED", f"{name}.{','.join(keys)}: '<parameter=NAME' + newline read as '<parameter=NAME>'")
            ms = list(_TC_PARAM.finditer(body))
            found = [(pm.group(1).strip(), pm.group(2)) for pm in ms]
        end = ms[-1].end() if ms else 0
        # the last parameter left open (the model went straight to </function>): its value runs
        # to the end of the function body, as in Qwen's own tool parser -- but only for a parameter
        # the tool declares and that is not set yet (an unknown open one, e.g. a stray `section`
        # after a complete Write, would make the client reject the whole call; drop it instead)
        tail = re.search(r"<parameter=([^>\n]+)>\n?(.*)", body[end:], re.S)
        if tail and "</parameter>" not in tail.group(2):
            key, val = tail.group(1).strip(), tail.group(2)
            if (props is None or key in props) and key not in (k for k, _ in found):
                found.append((key, val.rstrip("\n")))
                diag("TOOL_PARAM_UNCLOSED", f"{name}.{key} ({len(val)} chars)")
            else:
                diag("TOOL_PARAM_DROPPED", f"{name}.{key} unclosed, "
                     f"{'duplicate' if props is None or key in props else 'not in schema'} ({len(val)} chars)")
        for key, val in found:
            if props is not None and key not in props:  # the client rejects unknown parameters
                diag("TOOL_PARAM_DROPPED", f"{name}.{key} not in schema ({len(val)} chars)")
                continue
            args[key] = coerce_tool_arg(val, (props or {}).get(key))
        calls.append({"name": name, "arguments": args})
        params = next((t.get("function", t).get("parameters") or {} for t in tools or []
                       if t.get("function", t).get("name") == name), None)
        if params is None:
            diag("TOOL_UNKNOWN", f"{name!r}: {block[:300]!r}")
        else:
            miss = [r for r in params.get("required", []) if r not in args]
            if miss:
                raw = diag_dump('tool', unmark(text))   # "" with the diag file off: no empty "(raw: )"
                diag("TOOL_ARGS_MISSING", f"{name} missing {miss}: {block[:300]!r}" + (f" (raw: {raw})" if raw else ""))
    return calls


EMPTY_THINK = "<think>\n\n</think>\n\n"  # the template's generation prompt with enable_thinking=false


class QwenFormat(ChatFormat):
    """Qwen3.8 27B and Flash-Next: qwen38_syssafe.jinja (or the model's template), <tool_call> XML calls."""
    name = "qwen"
    Parser = Parser

    def parse_calls(self, text, tools, ended=False):
        return parse_calls(text, tools, ended)

    def settled(self, template):
        """Every turn of the history stays as it was written once: unless the client asks to drop old reasoning, or numbers the images"""
        if template in ("4ea182f215ca6e18", "58b96a97258605e6"):  # qwen38_syssafe.jinja, Qwen4-35B-A3B's own
            return Rule({"enable_thinking": None, "reasoning_effort": None, "preserve_thinking": lambda v: v is True})

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        text = gen.tmpl.render(r_msgs, r_tools, **kw)
        if guard and guard_think and getattr(gen.args, "loop_guard_think", 0) > 0 and kw.get("enable_thinking") is False \
                and gen.can_force and text.endswith(EMPTY_THINK):  # (review 2 L6: only with the budget enforced)
            # a looping agent on a no-think server: this turn reasons first (session 92997599: 10/10 replays broke the
            # loop, presence / note alone did not). The prompt is rendered without thinking (same system header and
            # history, so the cached prefix holds) and only the generation prompt's empty think block is opened.
            text = text[:len(text) - len(EMPTY_THINK)] + "<think>\n"
            kw["enable_thinking"] = True
            guard["think"] = gen.args.loop_guard_think
        return text


class Qwen4Format(QwenFormat):
    """[qwen4-35b] Qwen4-35B-A3B: the Qwen reply format, its own template's efforts."""
    name = "qwen4"

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        # [qwen4-35b] the Qwen4 template: efforts xhigh / high / low / off; thinking off must not carry an
        # effort (the template refuses enable_thinking=false with one); medium -> high, minimal -> low
        kw = dict(kw)
        eff = kw.get("reasoning_effort")
        if kw.get("enable_thinking") is False:
            kw.pop("reasoning_effort", None)
        elif eff is not None:
            kw["reasoning_effort"] = {"medium": "high", "minimal": "low", "max": "xhigh"}.get(str(eff), eff)
        return gen.tmpl.render(r_msgs, r_tools, **kw)
