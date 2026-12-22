"""Tencent Hy4-flash chat format: <think:opensource>...</think:opensource> and
<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource>."""
import json
import re

from content_markers import OUT_MARK, mark, unmark
from features import tool_choice as _tc
from features.think_budget import LOOP_WRAP, WRAP, EffortRules
from formats.base import ChatFormat
from formats.qwen import Parser
from formats.tools import _tool_props, coerce_tool_arg
from qe_env import env_str

HY4_START = "<｜hy_start:opensource｜>"
HY4_END = "<｜hy_end:opensource｜>"
HY4_THINK_START = "<think:opensource>"
HY4_THINK_END = "</think:opensource>"
HY4_TOOLCALLS_START = "<tool_calls:opensource>"
HY4_TOOLCALLS_END = "</tool_calls:opensource>"
HY4_TOOLCALL_START = "<tool_call:opensource>"
HY4_TOOLCALL_END = "</tool_call:opensource>"
HY4_ARGKEY_START = "<arg_key:opensource>"
HY4_ARGKEY_END = "</arg_key:opensource>"
HY4_ARGVAL_START = "<arg_value:opensource>"
HY4_ARGVAL_END = "</arg_value:opensource>"

HY4_EFFORT_RULES = EffortRules(
    "hy4-flash", ("high",), "high", "high",
    client={"minimal": "high", "low": "high", "medium": "high", "xhigh": "high", "max": "high"},
    other="high",
)


def marks(tok):
    """{token id: marked text} for Hy4's real thinking / tool-call special tokens (Detok)."""
    tags = (HY4_THINK_START, HY4_THINK_END, HY4_TOOLCALLS_START, HY4_TOOLCALLS_END,
            HY4_TOOLCALL_START, HY4_TOOLCALL_END)
    return {i: mark(t) for t in tags for i in [tok.token_to_id(t)] if i is not None}


class Hy4Parser(Parser):
    """Hy4-flash streaming reply split: <think:opensource>...</think:opensource> and
    <tool_calls:opensource><tool_call:opensource>..."""
    THINK = mark(HY4_THINK_START)
    END_THINK = mark(HY4_THINK_END)
    CALL = mark(HY4_TOOLCALLS_START)
    END_CALL = mark(HY4_TOOLCALLS_END)
    CALL_BODY = mark(HY4_TOOLCALL_START)
    TAGS = (THINK, END_THINK, CALL)
    HOLD = 24


def parse_tool_calls_hy4(text, tools, coerce=coerce_tool_arg):
    """Hy4-flash: <tool_calls:opensource><tool_call:opensource>name<arg_key:opensource>k</arg_key:opensource>
    <arg_value:opensource>v</arg_value:opensource>...</tool_call:opensource></tool_calls:opensource>."""
    schemas = _tool_props(tools)
    calls = []
    if OUT_MARK in text:
        c0 = re.escape(mark(HY4_TOOLCALL_START))
        c1 = re.escape(mark(HY4_TOOLCALL_END))
        blocks = [unmark(b) for b in re.findall(c0 + "(.*?)(?:" + c1 + "|$)", text, re.S)]
    else:
        c0 = re.escape(HY4_TOOLCALL_START)
        c1 = re.escape(HY4_TOOLCALL_END)
        blocks = re.findall(c0 + "(.*?)(?:" + c1 + "|$)", text, re.S)
    arg_rx = re.compile(
        re.escape(HY4_ARGKEY_START) + "(.*?)" + re.escape(HY4_ARGKEY_END) + r"\s*" +
        re.escape(HY4_ARGVAL_START) + "(.*?)(?:" + re.escape(HY4_ARGVAL_END) + "|$)",
        re.S,
    )
    for block in blocks:
        name = block.split(HY4_ARGKEY_START, 1)[0].strip()
        if not re.fullmatch(r"[A-Za-z0-9_.:\-]{1,128}", name):
            continue
        props = schemas.get(name)
        args = {}
        for key, val in arg_rx.findall(block):
            key = key.strip()
            sch = (props or {}).get(key)
            if coerce is not None:
                val = coerce(val, sch)
            else:
                ptype = (sch or {}).get("type")
                if ptype != "string":
                    try:
                        val = json.loads(val)
                    except Exception:
                        pass
            args[key] = val
        calls.append({"name": name, "arguments": args})
    return calls


class Hy4ThinkIds:
    """Thinking-budget forced-close token sequences for Hy4-flash (<think:opensource> / </think:opensource>)."""

    def __init__(self, tok, after=""):
        self.start = tok.token_to_id(HY4_THINK_START)
        self.end = tok.token_to_id(HY4_THINK_END)
        self.hy_start = tok.token_to_id(HY4_START)
        self.tok, self.spaces = tok, {}
        self.ok = self.start is not None and self.end is not None
        body = env_str("QE_THINK_WRAP", WRAP).strip()
        loop_body = env_str("QE_THINK_LOOP_WRAP", LOOP_WRAP).strip()
        enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
        self.wrap = {p: enc(p + body + "\n" + HY4_THINK_END + after) for p in ("", "\n", "\n\n")}
        self.wrap_loop = {p: enc(p + loop_body + "\n" + HY4_THINK_END + after) for p in ("", "\n", "\n\n")}
        self.bare = {p: enc(p + HY4_THINK_END + after) for p in ("", "\n", "\n\n")}
        k = 2 if after else 1
        self.wrap_max = max(len(v) for d in (self.wrap, self.wrap_loop) for v in d.values())
        for d in (self.wrap, self.wrap_loop, self.bare):
            for _p, ids in d.items():
                if not self.ok or ids.count(self.end) != 1 or len(ids) < k or ids[-k] != self.end:
                    self.ok = False

    def is_space(self, t):
        v = self.spaces.get(t)
        if v is None:
            v = self.spaces[t] = not self.tok.decode([t], skip_special_tokens=False).strip()
        return v

    def open_at_end(self, ids, im_start):
        stops = {x for x in (self.hy_start, im_start) if x is not None}
        for t in reversed(ids):
            if t == self.end:
                return False
            if t == self.start:
                return True
            if t in stops:
                return False
        return False


class Hy4ToolTier(_tc.Tier):
    """tool_choice enforcement for Hy4-flash (<tool_calls:opensource><tool_call:opensource>NAME)."""
    think_lead = ""

    def __init__(self, tok, think_ids, eos, im_start):
        self.tok, self.ti = tok, think_ids
        self.call = tok.token_to_id(HY4_TOOLCALLS_START)
        self.ok = self.call is not None
        self.blocked_think = {self.call, *eos}
        tc1 = tok.token_to_id(HY4_TOOLCALL_START)
        if tc1 is not None:
            self.blocked_think.add(tc1)
        self._masks = {}
        self._tries = {}

    def header(self, lead, name):
        pfx = lead + HY4_TOOLCALLS_START + HY4_TOOLCALL_START + name
        h = self.enc(pfx)
        for tail in (HY4_ARGKEY_START + "x" + HY4_ARGKEY_END + HY4_ARGVAL_START + "v" + HY4_ARGVAL_END + HY4_TOOLCALL_END,
                     HY4_TOOLCALL_END):
            f = self.enc(pfx + tail)
            k = 0
            while k < len(h) and k < len(f) and h[k] == f[k]:
                k += 1
            h = h[:k]
        return h


class Hy4Format(ChatFormat):
    """Tencent Hy4-flash: own chat_template.jinja (reasoning_effort no_think / high), <tool_calls:opensource> calls."""
    name = "hy4"
    Parser = Hy4Parser
    CALL_TOKEN = HY4_TOOLCALLS_START
    CALL_TAGS = (HY4_TOOLCALL_START, HY4_TOOLCALL_END)
    VALUE_TAGS = (HY4_ARGVAL_START, HY4_ARGVAL_END)
    CALL_ENDS = (HY4_TOOLCALL_END, HY4_TOOLCALLS_END)
    effort_rules = HY4_EFFORT_RULES

    def marks(self, tok):
        return marks(tok)

    def think_ids(self, tok, default):
        return Hy4ThinkIds(tok, "")

    def tier(self):
        return Hy4ToolTier

    def system_end(self, tok, ids):
        hy_start = tok.token_to_id(HY4_START)
        if hy_start is None:
            return 0
        try:
            j = ids.index(hy_start, 1)
            return j if j >= 1024 else 0
        except ValueError:
            return 0

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        # Hy4-flash chat_template.jinja strictly accepts reasoning_effort in ('no_think', 'high')
        kw_in, kw = kw, dict(kw)
        think = kw.pop("enable_thinking", True) is not False
        eff = kw.get("reasoning_effort")
        if not think or str(eff or "").strip().lower() in ("no_think", "none", "off"):
            kw["reasoning_effort"] = "no_think"
            kw["enable_thinking"] = kw_in["enable_thinking"] = False
        else:
            kw["reasoning_effort"] = "high"
            kw["enable_thinking"] = kw_in["enable_thinking"] = True
        text = gen.tmpl.render(r_msgs, r_tools, **kw)
        if not kw["enable_thinking"] and guard and guard_think and getattr(gen.args, "loop_guard_think", 0) > 0 \
                and gen.can_force and text.endswith(HY4_THINK_START + HY4_THINK_END):
            text = text[:-len(HY4_THINK_END)]
            kw["enable_thinking"] = kw_in["enable_thinking"] = True
            guard["think"] = gen.args.loop_guard_think
        return text

    def parse_calls(self, text, tools, ended=False):
        return parse_tool_calls_hy4(text, tools)

    def call_follows(self, rest, call):
        end_blk = mark(HY4_TOOLCALLS_END) if OUT_MARK in call else HY4_TOOLCALLS_END
        if rest.startswith(end_blk):
            rest = rest[len(end_blk):].lstrip()
            start_blk = mark(HY4_TOOLCALLS_START) if OUT_MARK in call else HY4_TOOLCALLS_START
            return not rest or rest.startswith(start_blk) or rest.startswith(call)
        return super().call_follows(rest, call)

    def whole_at_stop(self, text_mk, stop):
        part = self.split_open(text_mk.rsplit(Hy4Parser.END_THINK, 1)[-1])[1]
        return (bool(part) and stop.lstrip().startswith("</") and any(x in stop for x in self.CALL_ENDS)
                and self.values_closed(part + stop))

    def answer_call(self, job):
        ans = job.text_mk
        if Hy4Parser.END_THINK in ans:
            ans = ans.split(Hy4Parser.END_THINK, 1)[1]
        has_call = Hy4Parser.CALL in job.text_mk or Hy4Parser.CALL_BODY in job.text_mk
        cut_tag = Hy4Parser.CALL if Hy4Parser.CALL in ans else Hy4Parser.CALL_BODY
        return ans.split(cut_tag, 1)[0], has_call
