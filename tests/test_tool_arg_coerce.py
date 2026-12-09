"""CPU-only: tool-call argument types (issue #100, [i100-toolbool]). Non-string parameters the model writes as Python
literals (True / False / None / [True, False] / {'a': True}) come back as the declared JSON type; JSON values parse as
before; declared strings and anything the schema does not allow stay text. Covers the helper and the Qwen/Hermes, GLM
and DSV4 parsers. python tests/test_tool_arg_coerce.py"""
import os, sys, tempfile
os.environ["QE_DIAG_LOG"] = os.path.join(tempfile.mkdtemp(), "diag.log")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
import app
from app import coerce_tool_arg as co

B, S, I, N = {"type": "boolean"}, {"type": "string"}, {"type": "integer"}, {"type": "number"}
A, O = {"type": "array"}, {"type": "object"}
n = 0


def eq(got, want, what):
    global n
    assert got == want and type(got) is type(want), f"{what}: {got!r:.200} ({type(got).__name__}) != {want!r:.200}"
    n += 1


# booleans, any case; JSON spellings unchanged
for v, w in (("True", True), ("TRUE", True), ("true", True), ("false", False), ("False", False), (" False\n", False)):
    eq(co(v, B), w, f"bool {v!r}")
# type lists and anyOf / oneOf
eq(co("True", {"type": ["boolean", "null"]}), True, "bool|null True")
eq(co("None", {"type": ["boolean", "null"]}), None, "bool|null None")
eq(co("null", {"type": ["boolean", "null"]}), None, "bool|null null")
eq(co("False", {"anyOf": [{"type": "boolean"}, {"type": "null"}]}), False, "anyOf bool")
eq(co("None", {"oneOf": [{"type": "integer"}, {"type": "null"}]}), None, "oneOf null")
# None: only where null is allowed or no type is declared
eq(co("None", None), None, "no schema None")
eq(co("None", {}), None, "no type None")
eq(co("None", B), "None", "bool param None stays text")
eq(co("None", I), "None", "int param None stays text")
# arrays / objects as Python literals
eq(co("[True, False]", {"type": "array", "items": B}), [True, False], "array literal")
eq(co("(1, 2)", A), "(1, 2)", "tuple text is no array")
eq(co("{'a': True}", O), {"a": True}, "object literal")
eq(co("{'a': [None, 1.5, 'x']}", O), {"a": [None, 1.5, "x"]}, "nested object literal")
eq(co("[('a', 1)]", A), [["a", 1]], "tuple inside -> list")
eq(co("{'a': True}", A), "{'a': True}", "object literal for an array param stays text")
eq(co("[True]", O), "[True]", "array literal for an object param stays text")
eq(co("[True, False]", B), "[True, False]", "array literal for a bool param stays text")
eq(co("[True, False]", None), "[True, False]", "no schema: literal stays text")
# invalid / unsafe literals stay text (never evaluated)
for v in ("[True, False", "{'a': foo}", "[__import__('os').system('true')]", "[1, 2] + [3]", "{'a'}", "[b'x']",
          "[float('nan')]", "[1e999, True]", "[" * 5000 + "True" + "]" * 5000):
    eq(co(v, {"type": ["array", "object"]}), v, f"invalid literal {v[:30]!r}")
eq(co("yes", B), "yes", "yes stays text")
eq(co("Truth", B), "Truth", "Truth stays text")
# declared strings never touched (also JSON-looking text)
for v in ("True", "5", "null", "[1, 2]", '"q"', "None"):
    eq(co(v, S), v, f"string {v!r}")
    eq(co(v, {"type": ["string"]}), v, f"[string] {v!r}")
# a type list that allows string: JSON as before, no literal guessing
eq(co("True", {"type": ["string", "boolean"]}), "True", "string|bool True stays text")
eq(co("true", {"type": ["string", "boolean"]}), True, "string|bool JSON true as before")
eq(co("None", {"type": ["string", "null"]}), "None", "string|null None stays text")
# numbers: JSON as before
eq(co("5", I), 5, "int 5")
eq(co(" 5\n", I), 5, "int 5 with spaces")
eq(co("2.5", N), 2.5, "number 2.5")
eq(co("five", I), "five", "int five stays text")
eq(co("True", I), "True", "int param True stays text")
eq(co('{"a": 1}', O), {"a": 1}, "JSON object")
eq(co("[1, 2]", None), [1, 2], "no schema JSON array")
eq(co("True", None), "True", "no schema True stays text")
eq(co(7, B), 7, "non-str passes through")
eq(co("True", True), "True", "schema true (any) stays text")

# ---- the parsers
TOOLS = [{"type": "function", "function": {"name": "forest_growth_forecast", "parameters": {"type": "object", "properties": {
    "location": {"type": "string"}, "years": {"type": "integer"}, "include_human_impact": {"type": "boolean"},
    "flags": {"type": "array", "items": {"type": "boolean"}}, "note": {"type": ["string", "null"]},
    "opt": {"type": ["boolean", "null"]}}, "required": ["location", "years"]}}}]
WANT = {"location": "True", "years": 5, "include_human_impact": True, "flags": [True, False], "note": "None", "opt": None}
VALS = {"location": "True", "years": "5", "include_human_impact": "True", "flags": "[True, False]", "note": "None",
        "opt": "None"}

body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in VALS.items())
c = app.parse_tool_calls(f"<tool_call>\n<function=forest_growth_forecast>\n{body}</function>\n</tool_call>", TOOLS)
eq(c, [{"name": "forest_growth_forecast", "arguments": WANT}], "qwen parser")

app.TOOL_FORMAT = "glm"
try:
    body = "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in VALS.items())
    c = app.parse_tool_calls(f"<tool_call>forest_growth_forecast{body}</tool_call>", TOOLS)
    eq(c, [{"name": "forest_growth_forecast", "arguments": WANT}], "glm parser")

    app.TOOL_FORMAT = "dsml"
    D = "｜DSML｜"
    ps = "".join(f'<{D} parameter name="{k}" string="{"true" if k == "location" else "false"}">{v}</{D} parameter>\n'
                 for k, v in VALS.items())
    c = app.parse_tool_calls(f'\n\n<{D} calls>\n<{D} invoke name="forest_growth_forecast">\n{ps}</{D} invoke>\n'
                             f'</{D} calls>', TOOLS)
    eq(c, [{"name": "forest_growth_forecast", "arguments": WANT}], "dsml parser")
finally:
    app.TOOL_FORMAT = "qwen"

print(f"test_tool_arg_coerce: {n} of {n} checks pass")
