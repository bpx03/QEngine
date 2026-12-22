"""Model-free unit tests for Tencent Hy4-flash format, profile, turn-key canonicalization, and CLI flags."""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

from content_markers import mark
from core.args import parse_args
from core.turns import canon_turn, turn_key
from features.think_budget import empty_reply
import formats
from formats.hy4 import (
    HY4_ARGKEY_END, HY4_ARGKEY_START, HY4_ARGVAL_END, HY4_ARGVAL_START, HY4_EFFORT_RULES,
    HY4_THINK_END, HY4_THINK_START, HY4_TOOLCALL_END, HY4_TOOLCALL_START, HY4_TOOLCALLS_END, HY4_TOOLCALLS_START,
    Hy4Format, Hy4Parser, parse_tool_calls_hy4,
)
from model_profile import COMMON, FAMILIES, HY4, SEATS_MAX, common_settings, ignored_settings


def test_registry_and_profile():
    fmt = formats.get("hy4")
    assert isinstance(fmt, Hy4Format)
    prof = types.SimpleNamespace(is_hy4=True, is_glm=False, q35=False, is_gptoss=False,
                                 is_inkling=False, is_mistral5=False, is_dsv4=False)
    assert formats.of_profile(prof) is fmt
    assert "hy4" in FAMILIES
    assert FAMILIES["hy4"]["tool_format"] == "hy4"
    assert FAMILIES["hy4"]["lib"] == "build_hy4/libqhy4.so"
    assert HY4 in COMMON["QE_MAX_SEQS"][1]
    assert HY4 in COMMON["QE_KV_ARCHIVE_GB"][1]
    assert SEATS_MAX[HY4] == 64

    host = dict(q35=False, cards=4, max_ctx=262144, gib=lambda w=0: (24.0, 20.0),
                ram_gib=lambda: 256.0, windows=False, share=1, kv_ram=False, ctx_fit=True)
    own, lines, seats = common_settings(HY4, {}, {"QE_MAX_SEQS": "12", "QE_KV_ARCHIVE_GB": "40"}, host)
    assert own["--max-active"] == 12
    assert own["--archive-gib"] == 40.0
    assert seats[0] == 12

    # HY4 flags should not warn on HY4, and should warn on Qwen3.8-27B
    assert ignored_settings(HY4, {"engram_ram": 1, "disk_cache": "/tmp/x", "cpu_lane": "0"}, {"HY4_KV": "ram"}) == []
    warn = ignored_settings("qwen38-27b", {"engram_ram": 1}, {"HY4_KV": "ram"})
    assert len(warn) == 2


def test_parser_and_tool_calls():
    p = Hy4Parser(thinking=True)
    stream = (
        "Let me compute." + mark(HY4_THINK_END) + "\n\nAnswer text."
        + mark(HY4_TOOLCALLS_START)
        + mark(HY4_TOOLCALL_START) + "get_weather"
        + HY4_ARGKEY_START + "city" + HY4_ARGKEY_END
        + HY4_ARGVAL_START + "Lisbon" + HY4_ARGVAL_END
        + HY4_ARGKEY_START + "days" + HY4_ARGKEY_END
        + HY4_ARGVAL_START + "3" + HY4_ARGVAL_END
        + mark(HY4_TOOLCALL_END)
        + mark(HY4_TOOLCALLS_END)
    )
    chunks = []
    # Feed in awkward small chunks to exercise HOLD=24 partial-tag buffering
    for i in range(0, len(stream), 7):
        chunks.extend(p.feed(stream[i:i + 7], final=False))
    chunks.extend(p.feed("", final=True))
    reasoning = "".join(t for k, t in chunks if k == "reasoning")
    content = "".join(t for k, t in chunks if k == "content")
    assert reasoning == "Let me compute."
    assert content == "Answer text."
    tools = [{"function": {"name": "get_weather", "parameters": {
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
    }}}]
    calls = parse_tool_calls_hy4(p.tool_text, tools)
    assert calls == [{"name": "get_weather", "arguments": {"city": "Lisbon", "days": 3}}]

    # split_cut: complete call followed by </tool_calls:opensource> is whole; truncated second call is split off
    fmt = formats.get("hy4")
    whole, part = fmt.split_open(p.tool_text)
    assert whole == p.tool_text and part == ""

    trunc = (
        mark(HY4_TOOLCALLS_START)
        + mark(HY4_TOOLCALL_START) + "a" + HY4_ARGKEY_START + "k" + HY4_ARGKEY_END
        + HY4_ARGVAL_START + "1" + HY4_ARGVAL_END + mark(HY4_TOOLCALL_END)
        + mark(HY4_TOOLCALL_START) + "b" + HY4_ARGKEY_START + "k" + HY4_ARGKEY_END
        + HY4_ARGVAL_START + "partial"
    )
    whole, part = fmt.split_open(trunc)
    assert mark(HY4_TOOLCALL_END) in whole
    assert "partial" in part and "partial" not in whole


def test_canon_turn_and_empty_reply():
    t1 = (HY4_TOOLCALLS_START + HY4_TOOLCALL_START + "fn"
          + HY4_ARGKEY_START + "b" + HY4_ARGKEY_END + HY4_ARGVAL_START + "2" + HY4_ARGVAL_END
          + HY4_ARGKEY_START + "a" + HY4_ARGKEY_END + HY4_ARGVAL_START + "1" + HY4_ARGVAL_END
          + HY4_TOOLCALL_END + HY4_TOOLCALLS_END)
    t2 = (HY4_TOOLCALLS_START + HY4_TOOLCALL_START + "fn"
          + HY4_ARGKEY_START + "a" + HY4_ARGKEY_END + HY4_ARGVAL_START + "1" + HY4_ARGVAL_END
          + HY4_ARGKEY_START + "b" + HY4_ARGKEY_END + HY4_ARGVAL_START + "2" + HY4_ARGVAL_END
          + HY4_TOOLCALL_END + HY4_TOOLCALLS_END)
    assert canon_turn(t1) == canon_turn(t2)
    assert turn_key(t1) == turn_key(t2)

    # empty_reply recognizes Hy4 tool calls & </think:opensource>
    gen = types.SimpleNamespace(profile=types.SimpleNamespace(is_hy4=True))
    job_tc = types.SimpleNamespace(
        finish="stop", text_mk=mark(HY4_THINK_END) + mark(HY4_TOOLCALLS_START),
        text_all="", gen=gen, tc=None,
    )
    assert empty_reply(job_tc) is None

    job_ans = types.SimpleNamespace(
        finish="stop", text_mk="thought" + mark(HY4_THINK_END) + "hello",
        text_all="", gen=gen, tc=None,
    )
    assert empty_reply(job_ans) is None


def test_effort_rules_and_render():
    assert HY4_EFFORT_RULES.level("xhigh") == "high"
    assert HY4_EFFORT_RULES.level("low") == "high"
    assert HY4_EFFORT_RULES.client_effort({"reasoning_effort": "xhigh"})["reasoning_effort"] == "high"
    fmt = formats.get("hy4")
    seen = {}

    class DummyTmpl:
        def render(self, msgs, tools, **kw):
            seen.clear()
            seen.update(kw)
            return "<prompt><think:opensource></think:opensource>"

    gen = types.SimpleNamespace(tmpl=DummyTmpl(), can_force=True, args=types.SimpleNamespace(loop_guard_think=2048))
    kw = {"enable_thinking": True, "reasoning_effort": "xhigh"}
    out = fmt.render(gen, [], None, kw, None, True)
    assert seen["reasoning_effort"] == "high" and kw["enable_thinking"] is True and out.endswith("</think:opensource>")

    kw2 = {"enable_thinking": False, "reasoning_effort": "none"}
    guard = {"turns": 3}
    out2 = fmt.render(gen, [], None, kw2, guard, True)
    assert seen["reasoning_effort"] == "no_think"
    assert kw2["enable_thinking"] is True
    assert guard["think"] == 2048
    assert out2.endswith("<think:opensource>")


def test_hy4_cli_flags():
    # Smoke-test CLI parser accepts all Hy4 flags cleanly without a checkpoint
    args = parse_args(["--model", "/nonexistent", "--engram-ram", "1", "--kv-ram", "ram",
                       "--kv-ram-tokens", "4M", "--cpu-lane", "0", "--cpu-threads", "16",
                       "--dfly-tau", "0.45", "--no-dfly"])
    assert args.engram_ram == 1
    assert args.kv_ram == "ram"
    assert args.kv_ram_tokens == 4 * 1024 * 1024
    assert args.cpu_lane == "0"
    assert args.cpu_threads == 16
    assert args.no_dfly is True


if __name__ == "__main__":
    test_registry_and_profile()
    test_parser_and_tool_calls()
    test_canon_turn_and_empty_reply()
    test_effort_rules_and_render()
    test_hy4_cli_flags()
    print("OK test_hy4_format.py")
