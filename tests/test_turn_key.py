"""CPU-only: the assistant-turn key (issue #101, [i101-turnkey]). A turn sent back with its tool-call arguments in
another key order keys like the generated one (its generated ids are reused); a changed value, "True" vs true, or a call
that does not parse keys by the text as before. python tests/test_turn_key.py"""
import os, sys, tempfile
os.environ["QE_DIAG_LOG"] = os.path.join(tempfile.mkdtemp(), "diag.log")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
import app
from app import turn_key as K, canon_turn

n = 0


def check(cond, what):
    global n
    assert cond, what
    n += 1


H, E = "<|im_start|>assistant\n<think>\nplan\n</think>\n\nSure.\n\n", "<|im_end|>"


def qx(*ps, fn="create_issue"):
    return (H + f"<tool_call>\n<function={fn}>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in ps)
            + "</function>\n</tool_call>" + E)


# Qwen XML: reordered keys -> same key; values / names / call order matter
a = qx(("body", "Line one.\nLine two."), ("title", "Bug"))
check(K(a) == K(qx(("title", "Bug"), ("body", "Line one.\nLine two."))), "xml reorder same key")
check(K(a) == K(a.replace("\n", "  \n")), "whitespace still ignored")
check(K(a) != K(qx(("body", "Line one.\nLine two."), ("title", "Bugs"))), "xml changed value differs")
check(K(a) != K(qx(("body", "Line one.\nLine two."), ("titel", "Bug"))), "xml changed key differs")
check(K(a) != K(qx(("title", "Bug"), ("body", "Line one.\nLine two."), fn="create_pr")), "xml changed name differs")
check(K(qx(("flag", "True"))) != K(qx(("flag", "true"))), "'True' (text) vs true differs")
check(K(qx(("o", '{"b": 1, "a": [2, {"d": 3, "c": 4}]}'), ("x", 1))) ==
      K(qx(("x", 1), ("o", '{"a": [2, {"c": 4, "d": 3}], "b": 1}'))), "nested object keys sorted")
check(K(qx(("o", "[1, 2]"))) != K(qx(("o", "[2, 1]"))), "array order matters")
two = H + ("<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>\n"
           "<tool_call>\n<function=g>\n<parameter=a>\n2\n</parameter>\n</function>\n</tool_call>") + E
two_sw = H + ("<tool_call>\n<function=g>\n<parameter=a>\n2\n</parameter>\n</function>\n</tool_call>\n"
              "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>") + E
check(K(two) != K(two_sw), "call order matters")

# JSON form (Hermes / 27B): arguments object or string, any key order
j1 = H + '<tool_call>\n{"name": "w", "arguments": {"path": "/a", "content": "x"}}\n</tool_call>' + E
j2 = H + '<tool_call>\n{"arguments": {"content": "x", "path": "/a"}, "name": "w"}\n</tool_call>' + E
j3 = H + '<tool_call>\n{"name": "w", "arguments": "{\\"content\\": \\"x\\", \\"path\\": \\"/a\\"}"}\n</tool_call>' + E
check(K(j1) == K(j2), "json reorder same key")
check(K(j1) == K(j3), "json string arguments same key")
check(K(j1) != K(j1.replace('"x"', '"y"')), "json changed value differs")
check(K(j1.replace('"x"', '"True"')) != K(j1.replace('"x"', "true")), "json 'True' vs true differs")

# GLM form
g1 = H + "<tool_call>w<arg_key>path</arg_key><arg_value>/a</arg_value><arg_key>n</arg_key><arg_value>2</arg_value></tool_call>" + E
g2 = H + "<tool_call>w<arg_key>n</arg_key><arg_value>2</arg_value><arg_key>path</arg_key><arg_value>/a</arg_value></tool_call>" + E
check(K(g1) == K(g2), "glm reorder same key")
check(K(g1) != K(g2.replace(">2<", ">3<")), "glm changed value differs")

# fall back to the text key: arguments / calls that do not parse
bad = H + '<tool_call>\n{"name": "w", "arguments": {"path": "/a", "content": "x"\n</tool_call>' + E
check(canon_turn(bad) == bad, "non-JSON call: text unchanged")
bad2 = H + '<tool_call>\n{"name": "w", "arguments": "not json"}\n</tool_call>' + E
check(canon_turn(bad2) == bad2, "non-JSON arguments string: text unchanged")
junk = qx(("b", 1), ("a", 2)).replace("</parameter>\n</function>", "</parameter>\nstray\n</function>")
check(canon_turn(junk) == junk, "stray text between parameters: text unchanged")
mixed = bad[:-len(E)] + "\n" + qx(("b", 1), ("a", 2))[len(H):]
check(canon_turn(mixed) == mixed, "one bad call: whole turn by text")
check(K(bad) != K(bad.replace('"x"', '"y"')), "fallback: changed value differs")
check(K(bad) == K(bad.replace("\n", " \n")), "fallback: whitespace ignored as before")
plain = H + "No tools here." + E
check(canon_turn(plain) is plain, "no tool call: text untouched")
open_call = H + "<tool_call>\n<function=f>\n<parameter=b>\n1\n</parameter>\n<parameter=a>\n2\n" + E
check(canon_turn(open_call) == open_call, "unclosed call: text unchanged")

# [tc-open-repair] the opening tag without its '>': the client got the call and sends it back whole, keys in any order
for head in ("<function=create_issue\n", "<function=create_issue", "<function=create_issue\n</parameter>\n"):
    b = a.replace("<function=create_issue>\n", head)
    check(K(b) == K(a) == K(qx(("title", "Bug"), ("body", "Line one.\nLine two."))), f"{head!r}: same key as the whole call")
    check(K(b) != K(a.replace("Bug", "Bugs")) and K(b) != K(a.replace("create_issue", "create_pr")), f"{head!r}: another value or name differs")
for half in ("<function=create_issue", "<function=create_issue\n", "<function=create_issue\n<parameter=bo"):
    t = H + "<tool_call>\n" + half + "\n</tool_call>" + E
    check(canon_turn(t) == t, f"{half!r}: text unchanged")

# off-switch: the text as sent
app.TURN_KEY_CANON = False
try:
    check(K(a) != K(qx(("title", "Bug"), ("body", "Line one.\nLine two."))), "QE_TURN_KEY_CANON=0: order matters")
finally:
    app.TURN_KEY_CANON = True

print(f"test_turn_key: {n} of {n} checks pass")
