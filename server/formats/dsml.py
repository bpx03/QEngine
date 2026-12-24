"""DeepSeek-V4.1 (DSV4) chat format: DSML tool-call blocks (dsv4_chat.py renders the prompt)."""
from content_markers import mark, unmark
from core.runtime import diag
from features import tool_choice
from formats.base import ChatFormat
from formats.qwen import Parser
from formats.tools import _schema_types, _tool_props, coerce_tool_arg


class DsmlParser(Parser):
    """[shared-srv] DSV4 (DeepSeek-V4.1): reasoning ends at the real </think> token, a tool-call block starts with the
    text "\n\n<｜DSML｜ calls>" (as dsv4_app's Stream / dsv4_chat.parse_completion)."""
    CALL = "<｜DSML｜ calls>"  # (the blank line before it stays in the content: Parser's lead strip may eat it)
    TAGS = (Parser.THINK, Parser.END_THINK, CALL)
    END_CALL = "</｜DSML｜ calls>"
    CALL_BODY = "\n<｜DSML｜ invoke"
    HOLD = len(CALL)
    LEAD = "\n\n"  # the blank line the format puts before a block: held back, dropped when the block follows (review M3)

    def _hold(self, s):
        n = super()._hold(s)  # a partial tag at the end, and the newlines right before it (or at the very end)
        if self.mode == "content":
            head = s[:len(s) - n]
            n += min(len(head) - len(head.rstrip("\n")), len(self.LEAD))
        return n

    def feed(self, text, final=False, promote=False):
        self.buf += text
        if self.mode == "content" and self.LEAD + self.CALL in self.buf:
            self.buf = self.buf.replace(self.LEAD + self.CALL, self.CALL, 1)
        return super().feed("", final, promote)


def parse_tool_calls_dsml(text, tools):
    """[shared-srv] DSV4: "\n\n<｜DSML｜ calls>" blocks (dsv4_chat.parse_completion); arguments as a dict"""
    import dsv4_chat
    calls = []
    schemas = _tool_props(tools)
    t = unmark(text)
    t = t if t.startswith("\n\n") else "\n\n" + t.lstrip()  # (the parser's tool text starts at the block's tag)
    for c in dsv4_chat.parse_calls(t):  # per parameter: a value that is not JSON stays its raw string (review M4)
        args = {}
        for k, v, is_s in c["params"]:
            if is_s:
                args[k] = v
                continue
            sch = (schemas.get(c["name"]) or {}).get(k)
            args[k] = coerce_tool_arg(v, sch)
            if args[k] is v and _schema_types(sch) != {"string"}:
                diag("TOOL_ARG_RAW", f"{c['name']}.{k}: not JSON, kept as text ({v[:120]!r})")
        calls.append({"name": c["name"], "arguments": args})
    return calls


class DsmlFormat(ChatFormat):
    """DSV4: dsv4_chat.encode renders the prompt (Dsv4Template), DSML call blocks in the reply."""
    name = "dsml"
    Parser = DsmlParser
    CALL_TAGS = ("<｜DSML｜ invoke", "</｜DSML｜ invoke>")  # (a block's calls close one by one)
    CALL_TEXT = True
    REPLY_TAGS = ("<think>", "</think>", "｜DSML｜", "<｜end▁of▁sentence｜>")
    VALUE_TAGS = ("<｜DSML｜ parameter", "</｜DSML｜ parameter>")
    CALL_ENDS = ()  # (stop strings never match inside a block: Job.dsml_spans)

    def call_follows(self, rest, call):
        """Also the block's end, then nothing or the next block. The tags are text of several tokens: a cut can leave a
        part of one."""
        if rest.startswith(DsmlParser.END_CALL):
            rest, call = rest[len(DsmlParser.END_CALL):].lstrip(), DsmlParser.CALL
            return rest.startswith(call) or call.startswith(rest)
        return rest.startswith(call) or call.startswith(rest) or DsmlParser.END_CALL.startswith(rest)

    def parse_calls(self, text, tools, ended=False):
        return parse_tool_calls_dsml(text, tools)

    def tier(self):
        from dsv4_engine import DsmlTier  # [shared-srv] DSV4: the call header is a DSML block
        return DsmlTier

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        # DeepSeek-V4.1 (dsv4_chat): enable_thinking ends the prompt with <think> or </think>; the loop guard's
        # thinking turn renders the same messages with thinking on
        text = gen.tmpl.render(r_msgs, r_tools, **kw)
        if guard and guard_think and getattr(gen.args, "loop_guard_think", 0) > 0 and kw.get("enable_thinking") is False \
                and gen.can_force and text.endswith("</think>"):
            # (the same non-thinking render, so the cached prefix holds: only the generation prompt opens <think>;
            # a thinking render would add the effort line to the system turn: review M5)
            text = text[:-len("</think>")] + "<think>"
            kw["enable_thinking"] = True
            guard["think"] = gen.args.loop_guard_think
        return text

    def answer_call(self, job):
        """[dsv4-rel8-dsml] the calls are plain text, so the reply's own parser decides (a DSML block in the answer, not
        one quoted in the reasoning), as the HTTP side does."""
        ans = job.text_mk
        if mark("</think>") in ans:
            ans = ans.split(mark("</think>"), 1)[1]
        g = job.gen
        p = DsmlParser(bool(g.think_ids.ok and g.think_ids.open_at_end(job.ids, g.im_start)))
        p.feed(job.text_mk)
        p.feed("", final=True)
        call = False
        if p.mode == "tool" and p.tool_text:  # review rel8 L9: a call only if the block parses (as the HTTP side)
            import dsv4_chat
            t = unmark(p.tool_text)
            try:  # (the calls the reply returns: under its tool_choice, rel re-review L3)
                call = bool(tool_choice.filter_calls(job.p.get("tool_choice"),
                                                     dsv4_chat.parse_calls(t if t.startswith("\n\n") else "\n\n" + t.lstrip())))
            except Exception:
                call = False
        return (ans.split(DsmlParser.CALL, 1)[0] if call else ans), call
