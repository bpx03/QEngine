#!/usr/bin/env python3
"""Unit tests for Muse Glimmer 1.5 chat format (server/formats/muse_glimmer.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))

from content_markers import mark
from formats.muse_glimmer import (
    LogprobTrack,
    MuseGlimmerFormat,
    MuseGlimmerTier,
    answer_start,
    effort,
    parse_calls,
    prepare,
    stop_spans,
)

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
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Describe this."},
        ]},
        {"role": "assistant", "content": None, "thinking": "hmm",
         "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": '{"a": 1}'}}]},
    ])
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"] == [{"type": "image"}, {"type": "text", "text": "Describe this."}]
    assert msgs[2]["reasoning_content"] == "hmm"
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == {"a": 1}


def test_stop_spans_and_answer_start():
    # Stop strings must never match inside `to=self` reasoning or tool-call blocks
    txt = (
        f" to=self{MSG}Count: 1, 2, 3, 4, 5{EOM}"
        f"{START}assistant to=user{MSG}1, 2, 3, 4, 5"
    )
    spans, tail = stop_spans(txt)
    assert tail is True
    assert len(spans) == 1
    assert txt[spans[0][0]:spans[0][1]] == "1, 2, 3, 4, 5"
    assert answer_start(txt) == spans[0][0]

    # Reasoning-only prefix has no content span yet
    only_think = f" to=self{MSG}1, 2, 3, 4, 5"
    assert stop_spans(only_think) == ([], False)
    assert answer_start(only_think) is None

    # Tool-call body is excluded from stop spans
    with_tool = (
        f" to=self{MSG}think{EOM}"
        f'{START}assistant to=get_weather{MSG}<atem:function_calls>\n'
        f'<atem:invoke name="get_weather"><atem:parameter name="city">NYC</atem:parameter></atem:invoke>'
        f"</atem:function_calls>{EOM}"
    )
    assert stop_spans(with_tool) == ([], False)

    # Raw unheaded JSON schema output counts as content
    raw_json = '{"city": "Tokyo"}'
    assert stop_spans(raw_json) == ([(0, len(raw_json))], True)


def test_tool_tier_and_logprob_track():
    model_dir = os.environ.get("QE_GLIMMER_MODEL", "")
    tok_path = os.path.join(model_dir, "tokenizer.json") if model_dir else ""
    if not tok_path or not os.path.exists(tok_path):
        return
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)

    # LogprobTrack: only `to=user` / `to=commentary` body tokens return True
    tr = LogprobTrack(tok)
    seq = tok.encode(
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hello world<|eot|>",
        add_special_tokens=False,
    ).ids
    kept = [tok.decode([t], skip_special_tokens=False) for t in seq if tr.feed(t)]
    assert "".join(kept) == "hello world", f"unexpected logprob tokens: {kept}"

    # MuseGlimmerTier: required/named forces header after optional `to=self`
    tier = MuseGlimmerTier(tok, None, [tok.token_to_id("<|eot|>")], tok.token_to_id("<|start|>"))
    assert tier.ok and tier.none_ids() == []
    m = tier.matcher({"mode": "required", "names": ["get_time"]}, opens_in_think=False)
    for t in tok.encode(" to=self<|message|>thinking...<|eom|>", add_special_tokens=False).ids:
        assert m.consume_token(t), f"failed on think token {t}"
    assert not m.released()
    ff = m.compute_ff_tokens()
    assert len(ff) >= 10
    for t in ff:
        assert m.consume_token(t)
    assert m.released() and m.is_accepting()


if __name__ == "__main__":
    test_streaming_and_tools()
    test_effort_and_prepare()
    test_stop_spans_and_answer_start()
    test_tool_tier_and_logprob_track()
    print("test_glimmer_format: ALL PASSED")
