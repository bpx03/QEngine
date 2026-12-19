"""CPU-only: tool-call parsing (closed / unclosed / unknown parameters). python tests/test_toolcall_parse.py"""
import os, sys, tempfile
LOG = os.path.join(tempfile.mkdtemp(), "diag.log")
os.environ["QE_DIAG_LOG"] = LOG
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
from app import parse_tool_calls

TOOLS = [{"type": "function", "function": {"name": "Write", "parameters": {
    "type": "object", "required": ["file_path", "content"],
    "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "Free", "parameters": {"type": "object"}}}]


def call(body, fn="Write", **kw):
    return parse_tool_calls(f"<tool_call>\n<function={fn}>\n{body}</function>\n</tool_call>", TOOLS, **kw)


def log():
    return open(LOG).read() if os.path.exists(LOG) else ""


FP = "<parameter=file_path>\n/a.txt\n</parameter>\n"
c = call(FP + "<parameter=content>\nhello\n</parameter>\n")
assert c == [{"name": "Write", "arguments": {"file_path": "/a.txt", "content": "hello"}}], c

c = call(FP + "<parameter=content>\nhello\nworld\n")
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "hello\nworld"}, c
assert "TOOL_PARAM_UNCLOSED Write.content" in log()

c = call(FP + "<parameter=content>\nbody\n</parameter>\n<parameter=section>\n" + "x" * 2079 + "\n")
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "body"}, c
assert "TOOL_PARAM_DROPPED Write.section" in log()

c = call(FP + "<parameter=content>\nuse <parameter=x> here\n</parameter>\n")
assert c[0]["arguments"]["content"] == "use <parameter=x> here", c

c = call(FP + "<parameter=content>\nuse <parameter=x> open\n")  # unclosed, literal inside
assert c[0]["arguments"]["content"] == "use <parameter=x> open", c

c = call(FP + "<parameter=content>\nbody\n</parameter>\n<parameter=mode>\nfast\n</parameter>\n")
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "body"}, c
assert "TOOL_PARAM_DROPPED Write.mode not in schema" in log()

c = call("<parameter=anything>\n{\"n\": 1}\n</parameter>\n<parameter=open>\ntail\n", fn="Free")
assert c[0]["arguments"] == {"anything": {"n": 1}, "open": "tail"}, c  # no properties: unchanged
# [tc-param-repair] '<parameter=NAME' + newline (no '>'): repaired for a declared name at a parameter boundary
BUD = [{"type": "function", "function": {"name": "record_budget", "parameters": {
    "type": "object", "required": ["usd"], "properties": {"usd": {"type": "number"}}}}}]
c = parse_tool_calls("<tool_call>\n<function=record_budget>\n<parameter=usd\n6000\n</parameter>\n</function>\n</tool_call>", BUD)
assert c == [{"name": "record_budget", "arguments": {"usd": 6000}}], c
assert "TOOL_PARAM_REPAIRED record_budget.usd" in log()
two = ("<tool_call>\n<function=Write>\n<parameter=file_path>\n/a.txt\n</parameter>\n</function>\n</tool_call>\n"
       "<tool_call>\n<function=record_budget>\n<parameter=usd\n4500\n</parameter>\n</function>\n</tool_call>")
c = parse_tool_calls(two, TOOLS + BUD)  # second call of a reply, as in the mix
assert c[1] == {"name": "record_budget", "arguments": {"usd": 4500}}, c
c = call(FP + "<parameter=content\nhello\n</parameter>\n")  # after a closed parameter
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "hello"}, c
c = call(FP + "<parameter=content\nhello\n")  # missing '>' and unclosed
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "hello"}, c
c = call(FP + "<parameter=mode\nfast\n</parameter>\n")  # not in the schema: not repaired (dropped as before)
assert c[0]["arguments"] == {"file_path": "/a.txt"}, c
c = call(FP + "<parameter=file_path\n/b.txt\n</parameter>\n")  # already set: not repaired
assert c[0]["arguments"] == {"file_path": "/a.txt"}, c
c = call("<parameter=anything\n{\"n\": 1}\n</parameter>\n", fn="Free")  # no properties: a plain identifier is repaired
assert c[0]["arguments"] == {"anything": {"n": 1}}, c
c = call("<parameter=a b\n1\n</parameter>\n", fn="Free")  # no properties, not an identifier: not repaired
assert c[0]["arguments"] == {}, c
# a value that holds the malformed text (not at a parameter boundary): unchanged
c = call(FP + "<parameter=content>\nsee <parameter=file_path\nx\n</parameter>\n")
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "see <parameter=file_path\nx"}, c
c = call("<parameter=file_path>\n/a.txt\n</parameter>\n<parameter=content>\nline1\n<parameter=content\nline2\n</parameter>\n")
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "line1\n<parameter=content\nline2"}, c
# [tc-close-cut] only a reply the model ended itself is repaired. Cut (max_tokens, context end, stop string, loop guard) it
# parses as before the repair: a Write whose content quotes this XML must not become a call with a shortened file
QUOTE = "<tool_call>\n<function=Write>\n" + FP + "<parameter=content>\nline1\n</parameter>\n"
for tail in ["</function", "</f", "<", "<parameter", "</"]:
    c = parse_tool_calls(QUOTE + tail, TOOLS)
    assert c[0]["arguments"] == {"file_path": "/a.txt"}, (tail, c)
# [tc-close-repair] the call's closing markup broken after the last complete parameter (forms from the server's raw
# tool dumps, 20 of 407 lost calls): the parameters before it are kept, the broken closer is dropped
SF = [{"type": "function", "function": {"name": "search_files", "parameters": {
    "type": "object", "required": ["query"], "properties": {"query": {"type": "string"}, "path": {"type": "string"}}}}}]
Q = "<tool_call>\n<function=search_files>\n<parameter=query>\nJohnson proposal\n</parameter>\n"
GOLD = [{"name": "search_files", "arguments": {"query": "Johnson proposal"}}]
for tail in ["</function",                    # '>' missing, reply ended
             "</</function>\n</tool_call>",   # stray '</' before the closer
             "</</tool_call>",                # stray '</', no </function>
             "</f",                           # closer cut short
             "<",                             # reply ended on '<'
             "<parameter",                    # a next parameter started without its name
             "</function\n</tool_call>"]:     # '>' missing, then the real end of the call
    c = parse_tool_calls(Q + tail, SF, ended=True)
    assert c == GOLD, (tail, c)
assert "TOOL_CLOSE_REPAIRED search_files" in log()
c = parse_tool_calls(Q.replace("Johnson proposal", "a") + "<parameter=path>\n.\n</parameter>\n</function", SF, ended=True)
assert c == [{"name": "search_files", "arguments": {"query": "a", "path": "."}}], c
# not a closer: unchanged (the value is lost as before; no guessing on other markup)
c = parse_tool_calls(Q + "</div", SF, ended=True)
assert c == [{"name": "search_files", "arguments": {}}], c
# a value that quotes '</parameter>' + a closer fragment, with its real </parameter> after it: unchanged
c = call(FP + "<parameter=content>\nsee </parameter>\n</f here\n</parameter>\n", ended=True)
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "see </parameter>\n</f here"}, c
# a value ending in a literal </parameter> (a chat template, this parser's tests): unchanged (review M1)
c = call(FP + "<parameter=content>\nx\n</parameter>\n</parameter>\n", ended=True)
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "x\n</parameter>"}, c
# other markup after the last </parameter>: unchanged (review L1)
for tail in ["<p>\nhi\n", "</p>\n"]:
    c = call(FP + "<parameter=content>\nbody\n</parameter>\n" + tail, ended=True)
    assert c[0]["arguments"] == {"file_path": "/a.txt"}, (tail, c)
# a quoted '</parameter>' not on its own line, then the reply cut on '<': not taken as the closer (review L2)
c = parse_tool_calls("<tool_call>\n<function=Write>\n" + FP + "<parameter=content>\nsee </parameter>\n<", TOOLS, ended=True)
assert c[0]["arguments"] == {"file_path": "/a.txt"}, c
# the real tokens (marked text), no schema, the second call of a reply, both repairs in one body
from content_markers import mark
c = parse_tool_calls(mark("<tool_call>") + Q[len("<tool_call>"):] + "</function" + mark("</tool_call>"), SF, ended=True)
assert c == GOLD, c
c = parse_tool_calls("<tool_call>\n<function=Free>\n<parameter=a>\n1\n</parameter>\n</</tool_call>", TOOLS, ended=True)
assert c == [{"name": "Free", "arguments": {"a": 1}}], c
c = parse_tool_calls("<tool_call>\n<function=Write>\n" + FP + "</function>\n</tool_call>\n" + Q + "</function", TOOLS + SF, ended=True)
assert c[1] == GOLD[0], c
c = parse_tool_calls("<tool_call>\n<function=Write>\n" + FP + "<parameter=content\nhello\n</parameter>\n</function", TOOLS, ended=True)
assert c[0]["arguments"] == {"file_path": "/a.txt", "content": "hello"}, c
for tail in ["</function", "</f", "<", "<parameter", "</"]:  # [tc-close-cut] the same calls in a reply that was cut
    c = parse_tool_calls(Q + tail, SF)
    assert c == [{"name": "search_files", "arguments": {}}], (tail, c)
# the last value never closed and ending in quoted markup: not a broken closer, also when the model ended the reply
for val in ["line1\n</parameter>\n</function>\n",                                # quoted closers, then the real </function>
            "line1\n</parameter>\n</tool_call>\n",
            "line1\n<parameter=x>\n1\n</parameter>\n</function\n",                # a quoted parameter, its closer cut short
            "<parameter=x>\n1\n</parameter>\nline2\n</parameter>\n</\n",          # a quoted parameter and one more closer
            "line1\n</parameter>\n</</function>\nmore text\n"]:                    # text after the quoted </function>
    c = parse_tool_calls(mark("<tool_call>") + "\n<function=Write>\n" + FP + "<parameter=content>\n" + val + "</function>\n" +
                         mark("</tool_call>"), TOOLS, ended=True)  # (marked: as the server's reply parser passes it)
    assert c[0]["arguments"] == {"file_path": "/a.txt"}, (val, c)
for body in ["<parameter=file_path>\n/a\n<parameter=content>\nline1\n</parameter>\nx\n</parameter>\n</",            # file_path left open
             "<parameter=file_path>\n/a <parameter=q>\n</parameter>\n<parameter=content>\nline1\n</parameter>\nx\n</parameter>\n</"]:
    t = "<tool_call>\n<function=Write>\n" + body
    assert parse_tool_calls(t, TOOLS, ended=True) == parse_tool_calls(t, TOOLS), body  # as without the repair
# the server passes the reply's end through: a Write cut by max_tokens on both call paths of formats.tool_calls_or_text
import formats
for end, want in [(False, {"file_path": "/a.txt"}), (True, {"file_path": "/a.txt", "content": "line1"})]:
    p = formats.PARSER(False)
    p.feed(mark("<tool_call>") + QUOTE[len("<tool_call>"):] + "</function")
    p.feed("", final=True)
    c, _ = formats.tool_calls_or_text(p, TOOLS, None, False, end)
    assert c[0]["arguments"] == want, (end, c)
# Job.model_ended: the rule the routes use (stats "ended")
from core.job import Job
import types
IM_END, EOT = 248046, 248044  # EOT: the engines' made-up end token of a sequence without KV room (a cut)
for eos, tok, cut, fin, want in [(True, IM_END, False, "stop", True), (True, EOT, False, "stop", False), (False, None, False, "length", False),
                                 (False, None, False, "stop", False), (True, IM_END, True, "stop", False), (True, IM_END, False, "length", False)]:
    j = Job.__new__(Job)
    j.gen, j.eos_end, j.end_tok, j.cut, j.finish = types.SimpleNamespace(im_end=IM_END), eos, tok, cut, fin
    assert j.model_ended() is want, (eos, tok, cut, fin)
# well-formed calls: same parse with and without the repair code
import app
from formats.qwen import _repair_close_tag
for body in [FP + "<parameter=content>\nhello\n</parameter>\n", FP + "<parameter=content>\nuse <parameter=x> here\n</parameter>\n"]:
    assert _repair_close_tag(body) is None, body
for body in [FP + "<parameter=content>\nhello\n</parameter>\n", FP + "<parameter=content>\nuse <parameter=x> here\n</parameter>\n",
             FP + "<parameter=content>\n</parameter>\n<parameter=file_path\n</parameter>\n"]:
    assert app._repair_param_tags(body, {"file_path": {}, "content": {}}, {"file_path", "content"}) is None, body
print("ok")
