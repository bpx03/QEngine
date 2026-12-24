#!/usr/bin/env python3
"""Real requests to a running Mistral 5 server over both HTTP routes: streaming, reasoning, tool calls, tool_choice, JSON schema, stop string, max_tokens, forced close of the
reasoning, seeds, a client that leaves, the end of the context. Needs the server with the model (3 cards), --max-ctx 16384, QE_THINK_TAIL not set (its 0, which
_params_test.py needs, turns off the close of the reasoning near max_tokens: "max_tokens 90 closes the reasoning" fails then); start it under the GPU lock, then:

  python3 tests/mistral5_server_test.py [PORT]
  python3 tests/mistral5_server_test.py PORT nan    the server was started with M5_TEST_NAN=2: the second reply ends with an error after its good tokens, the third is whole
  python3 tests/mistral5_server_test.py PORT dead   with M5_TEST_DEAD=2: the second reply ends with an error event, then the process ends with code 75"""
import http.client, json, sys, time
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18931
good = n = 0
def post(path, body, stream=False):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); d = r.read().decode()
    if r.status != 200: return {"status": r.status, "body": d[:400]}
    if not stream: return json.loads(d)
    return [json.loads(l[6:]) for l in d.split("\n") if l.startswith("data: ") and l[6:].strip() != "[DONE]"]
def say(name, ok, note):
    global good, n
    n += 1; good += bool(ok)
    print(("ok     " if ok else "FAILED ") + name + ": " + str(note)[:420].replace("\n", "\\n"), flush=True)
def oai(**k): return dict({"model": "m", "max_tokens": 1500, "reasoning_effort": "low"}, **k)
U = lambda t: [{"role": "user", "content": t}]
W = {"type": "object", "properties": {"city": {"type": "string"}, "date": {"type": "string"}}, "required": ["city", "date"]}
T = [{"type": "function", "function": {"name": "get_weather", "description": "Weather forecast of a city", "parameters": W}}]
def joined(ev):
    c = r = ""; calls = []; fin = None; use = None
    for e in ev:
        use = e.get("usage") or use
        for ch in e["choices"]:
            d = ch["delta"]; c += d.get("content") or ""; r += d.get("reasoning_content") or ""; calls += d.get("tool_calls") or []; fin = ch["finish_reason"] or fin
    return c, r, calls, fin, use
SEA = oai(messages=U("Write a long story about the sea, at least 3,000 words."), temperature=0)
if len(sys.argv) > 2:
    a = post("/v1/chat/completions", dict(SEA, max_tokens=300))
    say("first reply", a.get("choices"), a.get("usage", a))
    ev = post("/v1/chat/completions", dict(SEA, max_tokens=300, stream=True), True)
    err = [e["error"] for e in ev if "error" in e]
    t = "".join((c["delta"].get("content") or "") + (c["delta"].get("reasoning_content") or "") for e in ev for c in e.get("choices", []))
    m = a["choices"][0]["message"]
    whole = (m.get("reasoning_content") or "") + (m.get("content") or "")
    say("second reply: the tokens before the fault, then the error", len(err) == 1 and len(t) > 100 and whole.startswith(t.strip()[:100]), (len(t), err))
    if sys.argv[2] == "nan":
        b = post("/v1/chat/completions", dict(SEA, max_tokens=300))
        say("third reply equals the first", b.get("choices") and b["choices"][0]["message"] == m, b.get("usage", b))
    if sys.argv[2] == "dead":                               # (the server gives the error events two seconds to arrive)
        gone = False
        for _ in range(80):
            time.sleep(0.1)
            try: http.client.HTTPConnection("127.0.0.1", PORT, timeout=1).connect()
            except OSError: gone = True; break
        say("the process ends by itself", gone, "port closed" if gone else "still there after 8 s")
    print(f"{good} of {n} requests as expected")
    sys.exit(good != n)
c, r, k, f, u = joined(post("/v1/chat/completions", oai(messages=U("What is the capital of Australia? One sentence."), stream=True), True))
say("openai stream", "Canberra" in c and f == "stop", (c, f, u))
c, r, k, f, u = joined(post("/v1/chat/completions", oai(messages=U("A tank is filled by two pipes in 6 and 9 hours. How long do both need together?"), stream=True, reasoning_effort="high"), True))
say("openai stream, reasoning", len(r) > 50 and ("3.6" in c or "18" in c) and f == "stop", (r[:120], c[-160:], f, u))
c, r, k, f, u = joined(post("/v1/chat/completions", oai(messages=U("What is the weather in Warsaw on 2026-06-06?"), tools=T, stream=True), True))
say("openai stream, tool call", len(k) == 1 and json.loads(k[0]["function"]["arguments"]).get("city") == "Warsaw" and f == "tool_calls", (k, f))
m = U("What is the weather in Warsaw on 2026-06-06?") + [{"role": "assistant", "content": None, "reasoning_content": r, "tool_calls": [{"id": "c1", "type": "function", "function": k[0]["function"]}]}, {"role": "tool", "tool_call_id": "c1", "content": "{\"temp_c\": 21, \"sky\": \"clear\"}"}] if k else U("hi")
x = post("/v1/chat/completions", oai(messages=m, tools=T))
say("openai, turn after the tool result", "21" in str(x.get("choices")), x.get("choices", x))
x = post("/v1/chat/completions", oai(messages=U("Tell me about Warsaw."), tools=T, tool_choice="required"))
say("openai, tool_choice required", x.get("choices") and x["choices"][0]["message"].get("tool_calls"), x.get("choices", x))
x = post("/v1/chat/completions", oai(messages=U("What is the weather in Warsaw on 2026-06-06? Use the tool."), tools=T, tool_choice="none"))
say("openai, tool_choice none", x.get("choices") and not x["choices"][0]["message"].get("tool_calls"), x.get("choices", x))
S = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3}}, "required": ["name", "age", "tags"], "additionalProperties": False}
x = post("/v1/chat/completions", oai(messages=U("Invent a person."), response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": S}}))
try: j = json.loads(x["choices"][0]["message"]["content"]); ok = set(j) == {"name", "age", "tags"} and type(j["age"]) is int
except Exception as e: j, ok = repr(e), False
say("openai, JSON schema", ok, (j, x if not ok else ""))
x = post("/v1/chat/completions", oai(messages=U("Count from 1 to 50, separated by commas."), stop=["20"], temperature=0))
say("openai, stop string", x.get("choices") and "19" in x["choices"][0]["message"]["content"] and "20" not in x["choices"][0]["message"]["content"] and x["choices"][0]["finish_reason"] == "stop", x.get("choices", x))
for lim in (1, 7, 64):
    x = post("/v1/chat/completions", oai(messages=U("Write a long story about the sea."), max_tokens=lim, temperature=0))
    say(f"openai, max_tokens {lim}", x.get("usage", {}).get("completion_tokens") == lim and x["choices"][0]["finish_reason"] == "length", x.get("usage", x))
# the close is due from the first tokens on: the engine may not decode ahead of the server there (M7a: it did, the forced tokens came too late and the reply had no text)
x = post("/v1/chat/completions", oai(messages=U("Write a long story about the sea, at least 3,000 words."), max_tokens=90, temperature=0, reasoning_effort="high"))
ok = x.get("choices") and x["choices"][0]["message"]["content"]
say("openai, max_tokens 90 closes the reasoning", ok, ("" if ok else "(a server with QE_THINK_TAIL=0 never closes the reasoning; start it without) ") + str(x.get("choices", x)))
x = post("/v1/chat/completions", oai(messages=U("Prove in detail that there are infinitely many primes, in three different ways."), reasoning_effort="high", thinking_budget=100))
say("openai, thinking budget 100", x.get("choices") and x["choices"][0]["message"]["content"] and x["usage"]["completion_tokens_details"]["reasoning_tokens"] <= 140, (x.get("usage"), x.get("choices", x)))
a = post("/v1/messages", {"model": "m", "max_tokens": 1500, "messages": U("What is the capital of Australia? One sentence."), "stream": True}, True)
t = "".join((e.get("delta") or {}).get("text") or "" for e in a) if isinstance(a, list) else a
say("anthropic stream", "Canberra" in str(t) and a[-1]["type"] == "message_stop", (t, [e["type"] for e in a][-3:] if isinstance(a, list) else ""))
x = post("/v1/messages", {"model": "m", "max_tokens": 1500, "messages": U("What is the weather in Warsaw on 2026-06-06?"), "tools": [{"name": "get_weather", "description": "Weather forecast of a city", "input_schema": W}]})
say("anthropic, tool call", any(b["type"] == "tool_use" and b["input"].get("city") == "Warsaw" for b in x.get("content", [])) and x["stop_reason"] == "tool_use", x.get("content", x))
x = post("/v1/messages", {"model": "m", "max_tokens": 3000, "messages": U("What is 17 * 23? Think first."), "thinking": {"type": "enabled", "budget_tokens": 1024}})
say("anthropic, thinking", any(b["type"] == "thinking" for b in x.get("content", [])) and "391" in str(x["content"]), x.get("content", x))
# a client that leaves in the middle: the next request starts at once, not after the 8,000 tokens of the first
c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
c.request("POST", "/v1/chat/completions", json.dumps(dict(SEA, max_tokens=8000, stream=True, ignore_eos=True)), {"Content-Type": "application/json"})
q = c.getresponse(); q.read(3000); q.close(); c.close()
t0 = time.time(); x = post("/v1/chat/completions", oai(messages=U("Say hi."), max_tokens=20)); t0 = time.time() - t0
say("a client leaves, the next one is served", x.get("choices") and t0 < 2, f"{t0:.2f} s")
# the end of the context: a prompt that leaves little room
x = post("/v1/chat/completions", oai(messages=U("Repeat: " + "sea wind salt " * 5400), max_tokens=4000, temperature=0, ignore_eos=True))
say("the reply ends with the context", x.get("choices") and x["choices"][0]["finish_reason"] == "length" and 16000 < x["usage"]["total_tokens"] <= 16384, x.get("usage", x))
x = post("/v1/chat/completions", oai(messages=U("sea wind salt " * 6000)))
say("a prompt that is too long", x.get("status") == 400 and "context" in x["body"], x)
p = [post("/v1/chat/completions", oai(messages=U("Write four lines about rain."), seed=11)) for _ in range(2)]
say("same seed, same text", p[0]["choices"][0]["message"] == p[1]["choices"][0]["message"], p[0]["choices"][0]["message"]["content"])
print(f"{good} of {n} requests as expected")
sys.exit(good != n)
