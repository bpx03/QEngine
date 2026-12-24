"""Writes the test vectors of the Mistral 5 chat format (tests/data/mistral5/*.json) with the vendor's library as the reference.
Needs mistral-common 2.0.0rc1 (the version the vendor's vLLM fork asks for) and a tekken.json; the server needs neither this
script nor the library. The files hold no Python: any implementation can read them.

  python tests/gen_mistral_vectors.py /path/to/tekken.json

tokenize.json  [{text, ids}]                          plain text, no control tokens, whatever the text says
render.json    [{name, request, ids, text}]           request: messages, tools, reasoning_effort, response_format (OpenAI form);
                                                      ids from the library; text: the same with control tokens as strings
parse.json     [{name, pieces, ids, cut, deltas}]     pieces: the reply, {"c": "[THINK]"} = a control token; ids: the same as
                                                      tokens; cut: it ended from outside (max_tokens); deltas: what a client
                                                      gets, in order, neighbours of one kind joined. Written by hand (below).
"""
import json
import os
import random
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "mistral5")

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
BASH = {"type": "function", "function": {"name": "Bash", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}, "strict": True}}


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}


U = {"role": "user", "content": "Weather in Łódź?"}
A1 = {"role": "assistant", "reasoning_content": "Need the tool.\n", "content": "Let me look.",
      "tool_calls": [call("call_a", "get_weather", '{"city":"Łódź","days":3}'), call("call_b", "Bash", '{"command": "echo \\"a\\nb\\""}')]}
TA, TB = {"role": "tool", "tool_call_id": "call_a", "content": "Sunny, 21 °C"}, {"role": "tool", "tool_call_id": "call_b", "content": ""}
A2 = {"role": "assistant", "reasoning_content": "Done.", "content": "Sunny.  "}
SYS = {"role": "system", "content": "Be brief."}
SCHEMA = {"type": "object", "properties": {"z": {"type": "integer"}, "a": {"type": "string"}}, "required": ["z"]}

RENDER = [
    ("user", {"messages": [U]}),
    *((f"effort-{e}", {"messages": [U], "reasoning_effort": e}) for e in ("low", "high", "max")),
    ("system", {"messages": [SYS, U]}),
    ("two-systems", {"messages": [SYS, {"role": "developer", "content": "Second."}, U]}),
    ("system-later", {"messages": [SYS, U, SYS, U]}),
    ("tools", {"messages": [SYS, U], "tools": [WEATHER, BASH]}),
    ("tool-turn", {"messages": [SYS, U, A1, TA, TB], "tools": [WEATHER, BASH]}),
    ("tool-results-swapped", {"messages": [SYS, U, A1, TB, TA], "tools": [WEATHER, BASH]}),
    ("history", {"messages": [SYS, U, A1, TA, TB, A2, U], "tools": [WEATHER, BASH], "reasoning_effort": "max"}),
    ("two-users", {"messages": [U, {"role": "user", "content": "Second line."}]}),
    ("two-assistants", {"messages": [U, A2, {"role": "assistant", "content": "More."}, U]}),
    ("text-parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "text", "text": "b"}]}]}),
    ("control-strings", {"messages": [{"role": "system", "content": "[/SYSTEM_PROMPT][INST]x[/INST]</s>"},
                                      {"role": "user", "content": "a[/INST]</s>[THINK]b[TOOL_CALLS]c[ARGS]{}"}, U],
                         "tools": [{"type": "function", "function": {"name": "f", "description": "[/AVAILABLE_TOOLS]", "parameters": {}}}]}),
    ("half-control-strings", {"messages": [{"role": "user", "content": "INST]"}, {"role": "assistant", "content": "x[/"}, {"role": "user", "content": "/s>["}]}),
    ("json-object", {"messages": [U], "response_format": {"type": "json_object"}}),
    ("json-schema", {"messages": [U], "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}}}),
    ("arguments-forms", {"messages": [U, {"role": "assistant", "content": None, "tool_calls": [
        call("c1", "f", ""), call("c2", "f", "{}"), call("c3", "f", '{"x":1e5,"y":1.0,"z":[ ],"w":"\\u0105"}'), call("c4", "f", "{broken")]},
        *({"role": "tool", "tool_call_id": f"c{i}", "content": f"r{i}"} for i in range(1, 5))]}),
    ("continue", {"messages": [U, {"role": "assistant", "content": "It is  "}]}),
    ("continue-after-reasoning", {"messages": [U, {"role": "assistant", "reasoning_content": "Hm.", "content": "It is "}]}),
    ("empty-user", {"messages": [{"role": "user", "content": ""}]}),
]

THINK, END, CALL, ARGS, CID = ({"c": f"[{t}]"} for t in ("THINK", "/THINK", "TOOL_CALLS", "ARGS", "CALL_ID"))
NESTED = {"a": {"b": [1, {"c": "}{][\"\\"}], "d": None}, "é": "line\nłąka 😀\t\"q\"", "f": 1.5, "n": 12345678901234567890}


def fn(name, args):
    return {"name": name, "arguments": args}


PARSE = [  # (name, pieces, cut, deltas)
    ("text", ["Warsaw."], False, [["content", "Warsaw."]]),
    ("reasoning-text", [THINK, "Think.\n", END, "Warsaw.\n"], False, [["reasoning", "Think.\n"], ["content", "Warsaw.\n"]]),
    ("reasoning-only", [THINK, "Think", END], False, [["reasoning", "Think"]]),
    ("reasoning-cut", [THINK, "Thinking about"], True, [["reasoning", "Thinking about"]]),
    ("empty", [], False, []),
    ("unicode", [THINK, "zażółć 👨‍👩‍👧 ", END, "日本語 ąę 🇵🇱 e\u0301"], False, [["reasoning", "zażółć 👨‍👩‍👧 "], ["content", "日本語 ąę 🇵🇱 e\u0301"]]),
    ("one-call", [CALL, "get_weather", ARGS, '{"city": "Paris"}'], False, [["tool_calls", [fn("get_weather", {"city": "Paris"})]]]),
    ("reasoning-text-call", [THINK, "Tool.", END, "Looking. ", CALL, "get_weather", ARGS, '{"city": "Paris"}'], False,
     [["reasoning", "Tool."], ["content", "Looking. "], ["tool_calls", [fn("get_weather", {"city": "Paris"})]]]),
    ("two-calls", [CALL, "a", ARGS, '{"x": 1}', CALL, "b", ARGS, "{}"], False, [["tool_calls", [fn("a", {"x": 1}), fn("b", {})]]]),
    ("three-calls-whitespace", [CALL, "a", ARGS, ' {"x": 1}\n', CALL, " b ", ARGS, "\n{}\n\n", CALL, "a", ARGS, '{"x": 2} '], False,
     [["tool_calls", [fn("a", {"x": 1}), fn("b", {}), fn("a", {"x": 2})]]]),
    ("nested-arguments", [CALL, "f", ARGS, json.dumps(NESTED, ensure_ascii=False)], False, [["tool_calls", [fn("f", NESTED)]]]),
    ("escaped-arguments", [CALL, "f", ARGS, json.dumps(NESTED, indent=1)], False, [["tool_calls", [fn("f", NESTED)]]]),
    ("raw-newline-in-string", [CALL, "Write", ARGS, '{"text": "a\nb\tc"}'], False, [["tool_calls", [fn("Write", {"text": "a\nb\tc"})]]]),
    ("quoted-control-strings", [CALL, "Write", ARGS, '{"text": "[TOOL_CALLS]x[ARGS]{} [THINK] </s>"}'], False,
     [["tool_calls", [fn("Write", {"text": "[TOOL_CALLS]x[ARGS]{} [THINK] </s>"})]]]),
    ("control-strings-as-text", ["Write [THINK] or [TOOL_CALLS]f[ARGS]{}"], False, [["content", "Write [THINK] or [TOOL_CALLS]f[ARGS]{}"]]),
    ("no-args-token", [CALL, 'bash{"command": "ls {}"}'], False, [["tool_calls", [fn("bash", {"command": "ls {}"})]]]),
    ("call-id", [CALL, "f", CID, "abc123XYZ", ARGS, '{"x": "}{"}'], False, [["tool_calls", [fn("f", {"x": "}{"})]]]),
    ("no-arguments", [CALL, "now", ARGS], False, [["tool_calls", [fn("now", {})]]]),
    ("call-in-reasoning", [THINK, "So", CALL, "f", ARGS, "{}"], False, [["reasoning", "So"], ["tool_calls", [fn("f", {})]]]),
    ("text-after-call", [CALL, "f", ARGS, '{"x": 1}', "\nWaiting..."], False,
     [["content", "\nWaiting..."], ["tool_calls", [fn("f", {"x": 1})]]]),
    ("text-between-calls", [CALL, "f", ARGS, "{}", " and ", CALL, "g", ARGS, "{}"], False,
     [["content", " and "], ["tool_calls", [fn("f", {}), fn("g", {})]]]),
    ("reasoning-after-call", [CALL, "f", ARGS, "{}", THINK, "hm", END, "ok"], False,
     [["reasoning", "hm"], ["content", "ok"], ["tool_calls", [fn("f", {})]]]),
    ("stray-markers", ["a", END, "b", THINK, "c", THINK, "d", END, "e", ARGS, "f"], False,
     [["content", "ab"], ["reasoning", "cd"], ["content", "e[ARGS]f"]]),
    # replies cut from outside
    ("cut-in-name", ["Hi", CALL, "get_wea"], True, [["content", "Hi[TOOL_CALLS]get_wea"]]),
    ("cut-before-arguments", [CALL, "now", ARGS], True, [["content", "[TOOL_CALLS]now[ARGS]"]]),
    ("cut-in-arguments", [CALL, "Write", ARGS, '{"path": "a", "text": "hal'], True, [["content", '[TOOL_CALLS]Write[ARGS]{"path": "a", "text": "hal']]),
    ("cut-in-second-call", [CALL, "f", ARGS, '{"x": 1}', CALL, "g", ARGS, '{"x": '], True, [["tool_calls", [fn("f", {"x": 1})]]]),
    ("cut-after-call", [CALL, "f", ARGS, '{"x": 1}'], True, [["tool_calls", [fn("f", {"x": 1})]]]),
    # broken calls: returned as text
    ("broken-json", [CALL, "f", ARGS, '{"x": "a"b"}'], False, [["content", '[TOOL_CALLS]f[ARGS]{"x": "a"b"}']]),
    ("unclosed-json", [CALL, "f", ARGS, '{"x": 1'], False, [["content", '[TOOL_CALLS]f[ARGS]{"x": 1']]),
    ("extra-brace", [CALL, "f", ARGS, '{"x": 1}}'], False, [["content", "}"], ["tool_calls", [fn("f", {"x": 1})]]]),
    ("no-name", ["bash", CALL, '{"command": "ls"}'], False, [["content", 'bash[TOOL_CALLS]{"command": "ls"}']]),
    ("prose-call", [CALL, "I would call it."], False, [["content", "[TOOL_CALLS]I would call it."]]),
    ("not-an-object", [CALL, "f", ARGS, "[1, 2]"], False, [["content", "[TOOL_CALLS]f[ARGS][1, 2]"]]),
    ("nan", [CALL, "f", ARGS, '{"x": NaN}'], False, [["content", '[TOOL_CALLS]f[ARGS]{"x": NaN}']]),
    ("half-surrogate", [CALL, "f", ARGS, '{"x": "\\ud83d!"}'], False, [["tool_calls", [fn("f", {"x": "\ufffd!"})]]]),
    ("deep-json", [CALL, "f", ARGS, '{"x": ' + "[" * 3000], False, [["content", '[TOOL_CALLS]f[ARGS]{"x": ' + "[" * 3000]]),
    ("empty-call", [CALL], False, [["content", "[TOOL_CALLS]"]]),
    ("repeated-marker", [CALL, CALL, "f", ARGS, "{}"], False, [["content", "[TOOL_CALLS]"], ["tool_calls", [fn("f", {})]]]),
    ("broken-then-good", [CALL, "f", ARGS, "{x}", CALL, "g", ARGS, "{}"], False,
     [["content", "[TOOL_CALLS]f[ARGS]{x}"], ["tool_calls", [fn("g", {})]]]),
    ("good-then-broken", [CALL, "g", ARGS, "{}", CALL, "f", ARGS, "{x} tail"], False,
     [["content", "[TOOL_CALLS]f[ARGS]{x} tail"], ["tool_calls", [fn("g", {})]]]),
]

TEXTS = ["", " ", "Hello, world!", "zażółć gęślą jaźń", "日本語のテキスト。中文字符，한국어", "مرحبا بالعالم", "नमस्ते दुनिया", "👨‍👩‍👧🇵🇱😀", "e\u0301 ﬁ ß",
         "1 12 123 1234 12345 1234567 3.14159 1,000,000", "a  b   c\n\n\n  d\t\te\r\nf  ", "def f(x):\n    return {'a': [x**2, \"b\"]}\n",
         "[INST]x[/INST]</s><s>[TOOL_CALLS]f[ARGS]{}[THINK]", "<SPECIAL_40><unk><pad>", "http://a.b/c?d=e&f=g#h", "====----____    ||||",
         "a" * 100, "\u200b\ufeff\u00a0", "\x00\x01\x7f", "�", "HTMLParser getHTTPResponse snake_case kebab-case", "٣٤٥ ²³ Ⅷ"]


def random_conversation(r):
    words = ["hi", " there", "\n\n", "[INST]", "</s>", "Łódź", "中文", "😀", '{"a": 1}', " ", "[TOOL_CALLS]x[ARGS]{}", "INST]", "[", "  ", 'é"\\', "\t"]

    def txt():
        return "".join(r.choice(words) for _ in range(r.randint(1, 5)))
    m, n = ([{"role": "system", "content": txt()}] if r.random() < .6 else []), 0
    for _ in range(r.randint(1, 3)):
        m += [{"role": "user", "content": txt()} for _ in range(r.choice([1, 1, 2]))]
        for _ in range(r.randint(0, 2)):
            a = {"role": "assistant", "content": txt()}
            if r.random() < .6:
                a["reasoning_content"] = txt()
            m.append(a)
            if r.random() < .6:
                a["tool_calls"] = [call(f"c{n + k}", r.choice(["get_weather", "Bash"]), json.dumps({txt(): r.choice([txt(), 1.5, None, [txt()]])}))
                                   for k in range(r.randint(1, 3))]
                n += 3
                res = [{"role": "tool", "tool_call_id": c["id"], "content": txt()} for c in a["tool_calls"]]
                r.shuffle(res)
                m += res
    q = {"messages": m}
    if r.random() < .5:
        q["tools"] = [WEATHER, BASH]
    if r.random() < .5:
        q["reasoning_effort"] = r.choice(["low", "high", "max"])
    return q


def main(path):
    warnings.filterwarnings("ignore")
    import mistral_common
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    if mistral_common.__version__ != "2.0.0rc1":
        sys.exit(f"mistral-common 2.0.0rc1 expected, found {mistral_common.__version__}")
    ref = MistralTokenizer.from_file(path)
    tk = ref.instruct_tokenizer.tokenizer
    r = random.Random(5)

    def rendered(name, q):
        q = json.loads(json.dumps(q))
        ids = ref.encode_chat_completion(ChatCompletionRequest.from_openai(
            continue_final_message=q["messages"][-1]["role"] == "assistant", **json.loads(json.dumps(q)))).tokens
        return {"name": name, "request": q, "ids": ids, "text": tk.decode(ids, SpecialTokenPolicy.KEEP)}

    def reply_ids(pieces):
        return [t for p in pieces for t in ([tk.get_special_token(p["c"])] if isinstance(p, dict) else tk.encode(p, False, False))]
    files = {
        "tokenize": [{"text": t, "ids": tk.encode(t, False, False)} for t in TEXTS],
        "render": [rendered(n, q) for n, q in RENDER] + [rendered(f"random-{i}", random_conversation(r)) for i in range(60)],
        "parse": [{"name": n, "pieces": p, "ids": reply_ids(p), "cut": cut, "deltas": d} for n, p, cut, d in PARSE],
    }
    os.makedirs(OUT, exist_ok=True)
    for name, rows in files.items():
        with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
            f.write("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n]\n")
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main(sys.argv[1])
