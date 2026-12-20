#!/usr/bin/env python3
"""Unit tests for Muse Glimmer 1.5 chat format (server/formats/muse_glimmer.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

from content_markers import mark
from formats.muse_glimmer import MuseGlimmerFormat, effort, parse_calls, prepare

START, MSG, EOM, EOT = (mark(t) for t in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"))


def run_stream(fmt, text, step):
    p = fmt.Parser()
    out = []
    for i in range(0, len(text), step):
        out.extend(p.feed(text[i:i + step], final=False))
    out.extend(p.feed("", final=True))
    return out, p


def test_streaming_and_tools():
    fmt = MuseGlimmerFormat()
    sample = (
        f" to=self{MSG}Analyze prompt carefully.{EOM}"
        f"{START}assistant to=commentary{MSG}Running tools...{EOM}"
        f'{START}assistant to=read_file{MSG}<atem:function_calls>\n'
        f'<atem:invoke name="read_file">\n'
        f'<atem:parameter name="path">/tmp/a.txt</atem:parameter>\n'
        f'<atem:parameter name="limit">42</atem:parameter>\n'
        f'<atem:parameter name="raw">true</atem:parameter>\n'
        f"</atem:invoke>\n</atem:function_calls>{EOM}"
        f'{START}assistant to=list_dir{MSG}<atem:function_calls>\n'
        f'<atem:invoke name="list_dir">\n'
        f'<atem:parameter name="dir">/tmp</atem:parameter>\n'
        f"</atem:invoke>\n</atem:function_calls>{EOM}"
        f"{START}assistant to=user{MSG}All done!{EOT}"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"},
                        "raw": {"type": "boolean"},
                    },
                },
            },
        }
    ]
    for step in (1, 2, 3, 7, 19, len(sample)):
        out, p = run_stream(fmt, sample, step)
        r = "".join(t for k, t in out if k == "reasoning")
        c = "".join(t for k, t in out if k == "content")
        calls = parse_calls(p.tool_text, tools)
        assert r == "Analyze prompt carefully.", f"step={step}: {r!r}"
        assert c == "Running tools...All done!", f"step={step}: {c!r}"
        assert len(calls) == 2, f"step={step}: {calls}"
        assert calls[0] == {"name": "read_file", "arguments": {"path": "/tmp/a.txt", "limit": 42, "raw": True}}
        assert calls[1] == {"name": "list_dir", "arguments": {"dir": "/tmp"}}


def test_effort_and_prepare():
    assert effort({"enable_thinking": False}) == {"reasoning_effort": "low"}
    assert effort({"reasoning_effort": "max"}) == {"reasoning_effort": "xhigh"}
    assert effort({"reasoning_effort": "none"}) == {"reasoning_effort": "low"}
    assert effort({"reasoning_effort": "high"}) == {"reasoning_effort": "high"}

    msgs = prepare([
        {"role": "developer", "content": "Be brief."},
        {"role": "assistant", "content": None, "thinking": "hmm",
         "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": '{"a": 1}'}}]},
    ])
    assert msgs[0]["role"] == "system"
    assert msgs[1]["reasoning_content"] == "hmm"
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == {"a": 1}


if __name__ == "__main__":
    test_streaming_and_tools()
    test_effort_and_prepare()
    print("test_glimmer_format: ALL PASSED")
