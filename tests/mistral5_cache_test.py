#!/usr/bin/env python3
"""The archive of conversations on a running Mistral 5 server: a follow-up computes only what is new, also after a stop string, a client that left, another text for the reply, and right after
the reply; the text stays the one of a server without it as far as it can be told; memory of 24 conversations goes through the pool. Needs the server with the model, under the GPU lock:

  python3 tests/mistral5_cache_test.py [PORT]
  python3 tests/mistral5_cache_test.py PORT off     the server was started with QE_KV_ARCHIVE_GB=0: nothing is reused, every request is served
  python3 tests/mistral5_cache_test.py PORT LOG     the server was started with M5_KV=ram M5_TEST_CACHED=1 and writes to LOG: also, at no start did a cached K/V row of a kept page differ from its
                                                    host row [m5-warm-cache]. A kernel that writes host rows and leaves the row cache's map alone shows here"""
import http.client, json, re, sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import mistral5_multi_test as m
OFF = len(sys.argv) > 2 and sys.argv[2] == "off"
LOG = sys.argv[2] if len(sys.argv) > 2 and not OFF else None
say, post, together = m.say, m.post, m.together
def words(tag, n): return " ".join(f"{tag}{i} stone river" for i in range(n))
def ask(msgs, **k): return post(dict({"model": "m", "messages": msgs, "temperature": 0, "max_tokens": 300, "reasoning_effort": "low"}, **k))
def use(x):
    u = x.get("usage") or {}
    return u.get("prompt_tokens", 0), (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0), u.get("completion_tokens", 0)
def user(t): return {"role": "user", "content": t}
def back(x): return {k: v for k, v in x["choices"][0]["message"].items() if v}
def check(name, x, least, note=""):
    n, c, _ = use(x)
    say(name, x.get("choices") and (c == 0 if OFF else n - c <= least), f"{n} tokens, {c} from the archive, {n - c} computed {note if x.get('choices') else x}")
if __name__ == "__main__":
    t = str(int(time.time()))                              # no run finds the conversations of another
    h = [user(f"Run {t}. The code word is PELICAN. " + words("a", 900) + " What is the code word?")]
    a = ask(h)
    say("first message", "PELICAN" in str(m.msg(a)) and use(a)[1] == 0, (use(a), str(m.msg(a))[:200]))
    h += [back(a), user("Write the code word backwards, then one sentence about it.")]
    b = ask(h)
    check("second message, right after the reply", b, 60, str(m.msg(b))[:120])
    h += [back(b), user("And the code word once more?")]
    c = ask(h); check("third message", c, 60); say("it still knows the first message", "PELICAN" in str(m.msg(c)), str(m.msg(c))[:200])
    d = ask(h); check("the same request again", d, 1); say("... with the same text", m.key(c) == m.key(d), str(m.msg(d))[:100])
    e = ask(h[:2] + [user("What was the code word?")]); check("a branch in the middle", e, 700); say("... that knows the first message", "PELICAN" in str(m.msg(e)), str(m.msg(e))[:200])
    f = ask([h[0], {"role": "assistant", "content": "It is a bird."}, user("Which word did I mean?")]); check("another text for the reply", f, 60); say("... that knows the first message", "PELICAN" in str(m.msg(f)), str(m.msg(f))[:200])
    # a stop string, and a client that leaves: the engine was ahead of the text
    h = [user(f"Run {t}, count. " + words("b", 500) + " Count from 1 to 200, separated by commas, nothing else.")]
    a = ask(h, stop=["150"], max_tokens=2500); check("after a stop string", ask(h + [back(a), user("Go on.")], max_tokens=20), 1100, f"reply of {use(a)[2]} tokens")
    h = [user(f"Run {t}, story. " + words("c", 500) + " Write a very long story about the sea.")]
    m.chunks({"model": "m", "messages": h, "temperature": 0, "max_tokens": 3000, "ignore_eos": True, "reasoning_effort": "low"}, 60)
    check("the request of a client that left, again", ask(h, max_tokens=20), 1)
    # one system part for several conversations at once, while the first one is still running
    s = {"role": "system", "content": f"Run {t}. You answer in one short sentence. " + words("d", 1200)}
    r = together([{"model": "m", "messages": [s, user(f"What is {i} + {i}?")], "temperature": 0, "max_tokens": 400, "reasoning_effort": "low"} for i in range(1, 7)])
    say("a system part for 6 at once", all(x.get("choices") for x in r) and (OFF or sum(use(x)[1] > 2000 for x in r) >= 3), [use(x) for x in r])
    r = ask([s, user("What is 9 + 9?")]); check("the system part later", r, 600)
    # more than the pool holds: they wait, and all are served
    q = [{"model": "m", "messages": [user(f"Run {t}, number {i}. " + words("e", 2600) + f" Reply with the number {i}.")], "temperature": 0, "max_tokens": 200, "reasoning_effort": "low"} for i in range(24)]
    t0 = time.time(); r = together(q); say("24 long conversations at once", all(x.get("choices") for x in r), f"{sum(bool(x.get('choices')) for x in r)} of 24 in {time.time() - t0:.1f} s, {sum(use(x)[0] for x in r)} prompt tokens")
    r = together([dict(x, messages=x["messages"] + [back(y), user("Which number was it?")]) for x, y in zip(q, r)])
    say("their second messages", all(x.get("choices") for x in r) and (OFF or all(use(x)[0] - use(x)[1] < 100 for x in r)) and sum(str(i) in str(m.msg(x)) for i, x in enumerate(r)) >= 22, f"{sum(use(x)[1] for x in r)} of {sum(use(x)[0] for x in r)} tokens from the archive, {sum(str(i) in str(m.msg(x)) for i, x in enumerate(r))} of 24 know their number")
    if LOG:
        v = [tuple(map(int, x)) for x in re.findall(r"mistral5: test: (\d+) rows of (\d+) kept pages lie in the row caches, (\d+) of them not as", open(LOG, errors="replace").read())]
        say("cached rows of kept pages as in host memory", v and max(x[0] for x in v) > 0 and not any(x[2] for x in v), f"{len(v)} starts, {sum(x[0] for x in v)} rows, {sum(x[2] for x in v)} differ")
    print(f"{m.good} of {m.n} checks as expected")
    sys.exit(m.good != m.n)
