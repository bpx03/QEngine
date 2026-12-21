#!/usr/bin/env python3
"""Penalties, logit_bias and logprobs on a running Mistral 5 server (3 cards, under the GPU lock): python3 tests/mistral5_params_test.py [PORT]"""
import collections, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server"))
import mistral5_multi_test as m
from model_profile import Profile
import formats
tok = Profile(os.environ.get("QE_MISTRAL5_MODEL", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "Mistral-5-Nano")))
formats.select("mistral"); tok = tok.tokenizer()[0]
ids = lambda t: tok.encode(t, add_special_tokens=False).ids
def ask(t, **k): return m.post(dict({"model": "m", "messages": [{"role": "user", "content": t}], "temperature": 0, "max_tokens": 400, "reasoning_effort": "low"}, **k))
text = lambda x: str(m.msg(x).get("content") if x.get("choices") else x)
whole = lambda x: " ".join(str(m.msg(x).get(k) or "") for k in ("reasoning_content", "content")) if x.get("choices") else ""   # a penalty can keep it in its reasoning
def rep(t):                                                # share of words that came before
    w = t.lower().split(); return 1 - len(set(w)) / max(len(w), 1)
P = "Write a list of 30 short sentences that all begin with 'The cat'."
a, b, c = ask(P), ask(P, frequency_penalty=1.5), ask(P, presence_penalty=2.0, temperature=1.0, seed=5)
m.say("frequency penalty: fewer repeated words", a.get("choices") and b.get("choices") and rep(whole(b)) < rep(whole(a)) - 0.05 and len(whole(b)) > 500, f"{rep(whole(a)):.2f} -> {rep(whole(b)):.2f}")
m.say("presence penalty, sampled", c.get("choices") and len(text(c)) > 50, f"{rep(text(c)):.2f} {text(c)[:100]}")
m.say("the same request twice", m.key(ask(P, frequency_penalty=1.5)) == m.key(b))
Q = "What is the capital of Australia? Answer with one word."
w = {t for s in ("Canberra", " Canberra") for t in ids(s)[:1]}
x, y = ask(Q), ask(Q, logit_bias={str(t): -100 for t in w})
m.say("logit_bias -100: the token never comes", "Canberra" in text(x) and y.get("choices") and not w & set(ids(text(y))), (text(x), text(y)[:200]))
t = ids(" banana")[0]
y = ask("Say something.", logit_bias={str(t): 60}, max_tokens=20)
m.say("logit_bias +60: the token always comes", y.get("choices") and m.key(y).count("banana") >= 5, m.key(y)[:150])
m.say("refused: an id outside the vocabulary", "choices" not in ask(Q, logit_bias={"999999999": 1}))
y = ask(Q, logprobs=True, top_logprobs=5)
L = ((y.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
ok = L and all(e["logprob"] <= 1e-6 and len(e["top_logprobs"]) == 5 and abs(e["top_logprobs"][0]["logprob"] - e["logprob"]) < 1e-5 and sum(math.exp(q["logprob"]) for q in e["top_logprobs"]) <= 1.0001 for e in L)
m.say("logprobs: the greedy token is the first candidate", ok and "".join(e["token"] for e in L).strip() == text(y).strip() and text(y) == text(x), (text(y), [(e["token"], round(e["logprob"], 4)) for e in L][:4], y if not L else ""))
jobs = [dict({"model": "m", "messages": [{"role": "user", "content": P}], "temperature": 0, "max_tokens": 120, "reasoning_effort": "low"}, **k) for k in ({"frequency_penalty": 1.5}, {}, {"presence_penalty": 1.0, "temperature": 1.0, "seed": 3}, {"logprobs": True, "top_logprobs": 2}, {"logit_bias": {str(t): -5}})]
alone = [m.key(m.post(j)) for j in jobs]
both = [m.key(q) for q in m.together(jobs)]
m.say("5 at once, each with its own: text as alone", alone == both, f"{sum(p == q for p, q in zip(alone, both))} of 5")
print(f"{m.good} of {m.n} checks as expected")
sys.exit(m.good != m.n)
