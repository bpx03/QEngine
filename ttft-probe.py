#!/usr/bin/env python3
# TTFT profundo para la ventana TP6: profundidades 32K y 262K con haystack
# fresco salado por medida (cache-bust = prefill honesto), calibrando palabras
# contra usage.prompt_tokens del warmup (no-stream), y una pareja cache-warm
# (mismo prompt 32K dos veces: primera fria, segunda golpe de prefijo).
# TTFT medido en el primer chunk con contenido (stream=true).
import json, random, string, sys, time, urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
FILLER = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "
MODEL = None

def prompt_words(target_tok):
    words = max(1, int(target_tok / 1.3))
    return " ".join(FILLER.split()[:8] * (words // 8 + 1))[: words * 20]

def post(body, stream=False):
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=1800)

def chat(prompt, max_tokens=8, stream=False):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": stream,
            "stream_options": {"include_usage": True}}
    return post(body, stream)

def salt():
    return "".join(random.choices(string.ascii_lowercase, k=8))

def run_cold(target, label, n=2):
    # calibracion: warmup no-stream con haystack fresco -> usage.prompt_tokens
    p = f"{salt()} {prompt_words(target)}"
    with chat(p, stream=False) as r:
        d = json.load(r)
    got = d["usage"]["prompt_tokens"]
    scale = target / got if got else 1.0
    words2 = int(target * scale / 1.3)
    ttfts = []
    for i in range(n):
        p = f"{salt()} " + " ".join(FILLER.split()[:8] * (words2 // 8 + 1))[: words2 * 20]
        t0 = time.perf_counter()
        first = None
        with chat(p, stream=True) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                s = line[6:].strip()
                if s == b"[DONE]":
                    break
                j = json.loads(s)
                dl = j.get("choices", [{}])[0].get("delta", {})
                if dl.get("content"):
                    first = (time.perf_counter() - t0) * 1000
                    break
        if first is None:
            print(f"{label} run-{i+1} FAIL (no first token)", flush=True)
            continue
        ttfts.append(first)
        print(f"{label} run-{i+1} ttft={first:7.0f}ms (cal {got}->{int(got*scale)} tok)", flush=True)
    if ttfts:
        m = sum(ttfts) / len(ttfts)
        print(f"== {label}: mean={m:.0f}ms n={len(ttfts)}", flush=True)
    return ttfts

def run_warm(target, label):
    words = int(target / 1.3)
    p = f"{salt()} " + " ".join(FILLER.split()[:8] * (words // 8 + 1))[: words * 20]
    res = []
    for i in range(2):
        t0 = time.perf_counter()
        first = None
        with chat(p, stream=True) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                s = line[6:].strip()
                if s == b"[DONE]":
                    break
                j = json.loads(s)
                dl = j.get("choices", [{}])[0].get("delta", {})
                if dl.get("content"):
                    first = (time.perf_counter() - t0) * 1000
                    break
        res.append(first)
        print(f"{label} {'cold' if i==0 else 'warm'} ttft={first if first is None else round(first)}ms", flush=True)
    return res

def main():
    with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10) as r:
        d = json.load(r)
    global MODEL
    MODEL = d["data"][0]["id"]
    print(f"model={MODEL}", flush=True)
    run_cold(10000, "ttft-10k")
    run_cold(32768, "ttft-32k")
    run_cold(262000, "ttft-262k", n=1)
    run_warm(32768, "cache-32k")
    print("PROBE-DONE", flush=True)

main()
