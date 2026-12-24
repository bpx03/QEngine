#!/usr/bin/env python3
"""Several conversations at once on a running Mistral 5 server: every reply has the text it has alone (greedy, seeded, JSON schema, tools, stop strings), replies go on while a long prompt is
read, clients that leave free their slots. Needs the server with the model (3 cards), started under the GPU lock, --max-ctx 16384 or more:

  python3 tests/mistral5_multi_test.py [PORT]"""
import http.client, json, sys, threading, time
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18931
good = n = 0
def say(name, ok, note=""):
    global good, n
    n += 1; good += bool(ok)
    print(("ok     " if ok else "FAILED ") + name + ": " + str(note)[:400].replace("\n", "\\n"), flush=True)
def post(body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); d = json.loads(r.read().decode()); c.close()
    return d
def chunks(body, leave=0):
    """times of the stream's chunks; leave: goes away after that many"""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
    r = c.getresponse(); t = []
    while True:
        l = r.readline()
        if not l: break
        if l.startswith(b"data: {"): t.append(time.time())
        if leave and len(t) >= leave: break
    r.close(); c.close()
    return t
def together(bodies):
    out = [None] * len(bodies)
    def one(i):
        try: out[i] = post(bodies[i])
        except Exception as e: out[i] = {"error": repr(e)}
    th = [threading.Thread(target=one, args=(i,)) for i in range(len(bodies))]
    for i, t in enumerate(th): t.start(); time.sleep(0.03 * (i % 3))
    for t in th: t.join()
    return out
def msg(x): return x["choices"][0]["message"] if x.get("choices") else x
def key(x):
    m = msg(x)
    return json.dumps([m.get("content"), m.get("reasoning_content"), [c["function"] for c in m.get("tool_calls") or []]]) if x.get("choices") else repr(x)
TOPIC = ["the sea", "a clock", "winter bread", "an old bridge", "bees", "a chess game", "the moon", "a lost key", "rain in Warsaw", "a violin", "sand", "a night train", "tea", "maps", "a red door", "glass"]
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3}}, "required": ["name", "age", "tags"], "additionalProperties": False}
TOOL = [{"type": "function", "function": {"name": "get_weather", "description": "Weather forecast of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
def job(i):
    b = {"model": "m", "max_tokens": 150 + 40 * (i % 5), "reasoning_effort": "low", "messages": [{"role": "user", "content": f"Number {i}: write a short story about {TOPIC[i % 16]}."}], "temperature": 0}
    k = i % 8
    if k in (1, 5): b.update(temperature=1.0, min_p=0.005, seed=100 + i)
    if k == 2: b.update(temperature=0.8, top_p=0.9, top_k=50, seed=100 + i)
    if k == 3: b.update(messages=[{"role": "user", "content": f"Invent person number {i}."}], max_tokens=1200, response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": SCHEMA}})
    if k == 4: b.update(messages=[{"role": "user", "content": f"What is the weather in {['Warsaw', 'Rome', 'Oslo', 'Lima'][i // 8 % 4]}?"}], tools=TOOL, tool_choice="required", max_tokens=1200)
    if k == 6: b.update(messages=[{"role": "user", "content": f"Count from {i} to 90, separated by commas."}], stop=["44"], max_tokens=800)
    return b
if __name__ == "__main__":
    # 32 twice: from the second round on the server has run batches (graphs replayed, rows and pages reused); a forced close of the reasoning that came
    # late there (the worker's run-ahead jumped over the server's window, tests/mistral5_ahead_unit.py) changed one reply in every such round
    for rnd, size in enumerate((3, 8, 32, 32)):
        jobs = [job(i) for i in range(size)]
        alone = [key(post(b)) for b in jobs]
        t0 = time.time(); both = [key(x) for x in together(jobs)]; t0 = time.time() - t0
        same = [a == b for a, b in zip(alone, both)]
        bad = [(i, alone[i][:150], both[i][:150]) for i in range(size) if not same[i]]
        say(f"{size} conversations at once{', again' if rnd == 3 else ''}: text as alone", all(same) and not any('"error"' in a or "'error'" in a for a in alone), f"{sum(same)} of {size}, {t0:.1f} s {bad[:2]}")
    # a running reply goes on while a prompt of some 9,000 tokens is read
    words = " ".join(f"{w}{i}" for i in range(1500) for w in ("stone", "river"))
    run = []
    t = threading.Thread(target=lambda: run.extend(chunks({"model": "m", "messages": [{"role": "user", "content": "Write a very long story about the sea."}], "temperature": 0, "max_tokens": 1500, "ignore_eos": True})))
    t.start(); time.sleep(1.0); a = time.time()
    x = post({"model": "m", "messages": [{"role": "user", "content": "How many words? " + words}], "temperature": 0, "max_tokens": 4}); b = time.time(); t.join()
    inside = [c for c in run if a < c < b]
    say("a reply goes on while a prompt is read", len(inside) >= 5 and x.get("usage"), (x.get("usage"), f"{b - a:.2f} s, {len(inside)} chunks in it"))
    # 8 clients that leave, then 32 new ones are served
    th = [threading.Thread(target=chunks, args=(dict(job(0), max_tokens=8000, ignore_eos=True, messages=[{"role": "user", "content": f"{i}: a long story"}]), 20 + i)) for i in range(8)]
    for t in th: t.start()
    for t in th: t.join()
    t0 = time.time(); r = together([dict(job(0), max_tokens=8, messages=[{"role": "user", "content": f"Say {i}."}]) for i in range(32)]); t0 = time.time() - t0
    say("32 new ones after 8 that left", all(x.get("choices") for x in r) and t0 < 10, f"{sum(bool(x.get('choices')) for x in r)} of 32, {t0:.2f} s")
    print(f"{good} of {n} checks as expected")
    sys.exit(good != n)
