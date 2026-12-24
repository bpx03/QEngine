"""GLM-5.3 chat format: <tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value></tool_call> and the GLM
render rules. Exported only with the GLM family (tools/release/manifest.json families)."""
import re

from content_markers import PARSER_TAGS, OUT_MARK, mark, unmark
from features import tool_choice
from formats.base import ChatFormat
from formats.qwen import Parser
from formats.tools import _tool_props, coerce_tool_arg


def parse_tool_calls_glm(text, tools):
    """GLM-5.3: <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>"""
    schemas = _tool_props(tools)
    calls = []
    if OUT_MARK in text:  # from Parser (master 99bce1ac): only the real <tool_call> / </tool_call> tokens delimit a call
        blocks = [unmark(b) for b in re.findall(re.escape(mark("<tool_call>")) + "(.*?)(?:" +
                                                re.escape(mark("</tool_call>")) + "|$)", text, re.S)]
    else:
        blocks = re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S)
    for block in blocks:
        name = block.split("<arg_key>", 1)[0].strip()
        # round 17: a name is one identifier (OpenAI's [A-Za-z0-9_-], plus . and :); prose after <tool_call> (the model
        # answering inside the tag) is no call, so tool_calls_or_text returns it as text
        if not re.fullmatch(r"[A-Za-z0-9_.:\-]{1,128}", name):
            continue
        props = schemas.get(name)
        args = {}
        for key, val in re.findall(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)(?:</arg_value>|$)", block, re.S):
            key = key.strip()
            args[key] = coerce_tool_arg(val, (props or {}).get(key))
        calls.append({"name": name, "arguments": args})
    return calls


class GlmFormat(ChatFormat):
    """GLM-5.3-Flash: the model's own template (reasoning_effort low / high / max), <arg_key> / <arg_value> calls."""
    name = "glm"
    Parser = Parser
    VALUE_TAGS = ("<arg_value>", "</arg_value>")
    CALL_ENDS = ("</tool_call>",)
    REPLY_TAGS = (*PARSER_TAGS, "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")  # (its end tokens <|user|>, <|observation|> open turns)

    def parse_calls(self, text, tools, ended=False):
        return parse_tool_calls_glm(text, tools)

    def tier(self):
        return tool_choice.GlmTier  # [glm-rel-tools] GLM: <tool_call>NAME<arg_key>..

    def render(self, gen, r_msgs, r_tools, kw, guard, guard_think):
        # GLM template: reasoning_effort in (low, high), anything else -> max; no enable_thinking variable: the
        # generation prompt ends with <think>, so thinking off closes it right away
        kw_in, kw = kw, dict(kw)
        eff = kw.get("reasoning_effort")
        if eff is not None:
            kw["reasoning_effort"] = {"minimal": "low", "low": "low", "medium": "high", "high": "max"}.get(str(eff), eff)
        think = kw.pop("enable_thinking", True)
        text = gen.tmpl.render(r_msgs, r_tools, **kw)
        if not think and guard and guard_think and getattr(gen.args, "loop_guard_think", 0) > 0 \
                and gen.can_force and text.endswith("<think>"):
            # the loop guard's thinking turn on GLM (master e4489b18, PLAN.md GLM merge list): the same prompt with
            # the generation prompt's <think> left open, so this turn reasons first
            kw["enable_thinking"] = kw_in["enable_thinking"] = True  # review r17 L8: the caller sees it too
            guard["think"] = gen.args.loop_guard_think
        else:
            kw["enable_thinking"] = think
            text += "" if think else "</think>"
        return text
