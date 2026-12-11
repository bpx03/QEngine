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


def call(body, fn="Write"):
    return parse_tool_calls(f"<tool_call>\n<function={fn}>\n{body}</function>\n</tool_call>", TOOLS)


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
# well-formed calls: same parse with and without the repair code
import app
for body in [FP + "<parameter=content>\nhello\n</parameter>\n", FP + "<parameter=content>\nuse <parameter=x> here\n</parameter>\n",
             FP + "<parameter=content>\n</parameter>\n<parameter=file_path\n</parameter>\n"]:
    assert app._repair_param_tags(body, {"file_path": {}, "content": {}}, {"file_path", "content"}) is None, body
print("ok")
