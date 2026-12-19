#!/usr/bin/env python3
"""Image positions (M-RoPE tables) reach the kernels of the worker that wrote them (GPU, Qwen4 or Flash-Next).

  QE_LIB=build/libqflash_q35.so DEVICES=0,1 python3 tests/test_mm_tables.py <model dir> [d3 | d3-lost]

Two Qwen4 cards at the defaults hold two workers per card (TP rank + D3 C worker): only there can one worker's kernels use
the other's tables. `d3` requires that setup (without it the run proves nothing about two workers and says so); `d3-lost`
(with FLASH_TEST_CP_LOAD_OOM=4050: the C worker runs out of memory after it made its tables) requires that D3 is off.
No vision encoder: the image rows carry token embeddings, only the positions matter. Checks, each against a control run:
  1. an image prompt with its (t, h, w) positions, with plain 1-D ones, with h and w swapped: other logits; twice: equal
  2. the shift of the text after the image changed for the decode only: other logits (single steps)
  3. the image chat beside three text chats in batched steps, the shift changed: the image chat's tokens change
  4. an image chat decodes while a long text prompt prefills (D3 when it is on): both as on their own
Exit 0 and "PASS" when all hold."""
import ctypes
import json
import os
import struct
import sys

import numpy as np
import torch

ROOT = os.environ.get("QE_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "server"))
from engine import Engine  # noqa: E402
from model_profile import Profile  # noqa: E402

IMG = 1 << 30  # ids from here on are image rows (src/common/common.h kImgToken)
LONG = 9000    # rows of the long text prompt (> FLASH_CP_MIN_TOKENS)


def main(model, want):
    tok = Profile(model).tokenizer()[0]

    def enc(s):
        return list(tok.encode(s, add_special_tokens=False).ids)

    hay = enc("".join(f"Line {i}: the value of item {i * 7919 % 1000} is {i * 104729 % 9973}.\n" for i in range(900)))
    before, after = enc("<|im_start|>user\n<|vision_start|>"), enc(
        "<|vision_end|>\nContinue the text.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    h, w, a = 24, 40, len(before)
    n = a + h * w + len(after)
    r3 = np.array([(i,) * 3 for i in range(a)] + [(a, a + r, a + c) for r in range(h) for c in range(w)] +
                  [(a + max(h, w) + i,) * 3 for i in range(len(after))], np.int32)
    flat = np.repeat(np.arange(n, dtype=np.int32)[:, None], 3, 1).copy(order="C")
    delta = max(h, w) - h * w
    with open(os.path.join(model, "base.safetensors"), "rb") as f:
        hn = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(hn))["model.language_model.embed_tokens.weight"]
        dim, emb = meta["shape"][1], []
        for t in hay[:h * w]:
            f.seek(8 + hn + meta["data_offsets"][0] + t * dim * 2)
            emb.append(np.frombuffer(f.read(dim * 2), np.int16))
    emb = torch.from_numpy(np.stack(emb)).view(torch.bfloat16)

    e = Engine(model, devices=os.environ.get("DEVICES", "0,1"), max_t=65536)
    e.lib.qe_debug_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    buf = (ctypes.c_float * e.vocab())()
    e.set_sampling(0)
    e.set_concurrent(True)
    serial = [0]
    d3 = e.par.get("mode") == "pp_prefill"  # the C workers are loaded

    def image():  # new image ids per start: no prefix reuse past the image start
        serial[0] += 1
        return before + [IMG + serial[0] * 100000 + i for i in range(h * w)] + after

    def start(ids, k, mm=None):
        s = e.start_begin(ids, k, mm=mm)
        while not e.prefill_more(1 << 30, s):  # (a D3 prompt runs beside the caller: polled until it is done)
            pass
        return s, e.start_finish(s)[0]  # (token, reused, slot): the slot can differ between two equal runs

    def logits():
        e.lib.qe_debug_logits(e.h, buf)
        return np.frombuffer(buf, np.float32).copy()

    def single(ids, mm=None, steps=1):  # logits of the prompt end and of the decode steps after it
        e.reset()
        s, _ = start(ids, 0, mm)
        x = [logits()]
        for _ in range(steps):
            e.step()
            x.append(logits())
        e.release(s)
        return x

    def batch(shift, n_tok=48):  # tokens of [text, image, text, text] in batched steps
        e.reset()
        sl = []
        for p in ("Explain how a hash table works.", None, "List the planets.", "Describe how bread is made."):
            ids = image() if p is None else enc(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            s, t = start(ids, 3, (emb, r3, shift) if p is None else None)
            sl.append((s, [t]))
        for _ in range(4 * n_tok):  # (every step gives each chat a token)
            if min(len(o) for _, o in sl) >= n_tok:
                break
            for (_, o), r in zip(sl, e.step_batch([s for s, _ in sl])):
                o += r
        for s, _ in sl:
            e.release(s)
        return [o[:n_tok] for _, o in sl], [s for s, _ in sl]

    def diff(x, y):
        if np.isnan(x).any() or np.isnan(y).any():
            return float("nan")  # (fails every check)
        return float(np.abs(x - y)[np.isfinite(x) & np.isfinite(y)].max())

    bad = 0

    def check(name, ok, what):
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {what}", flush=True)

    if want:
        check("workers", d3 == (want == "d3"), f"parallel mode {e.par.get('mode')} (want D3 {'on' if want == 'd3' else 'off'})")
    ref, again = single(image(), (emb, r3, delta)), single(image(), (emb, r3, delta))
    d = max(diff(x, y) for x, y in zip(ref, again))
    check("repeat", d == 0, f"the same image prompt twice, largest logit difference {d:.4f} (want 0)")
    d = diff(ref[0], single(image(), (emb, flat, 0))[0])
    check("image positions", d > 0.1, f"(t, h, w) against 1-D positions, largest logit difference {d:.4f} (want > 0.1)")
    r3s = r3.copy()
    r3s[a:a + h * w] = r3[a:a + h * w][:, [0, 2, 1]]
    d = diff(ref[0], single(image(), (emb, r3s, delta))[0])
    check("height / width", d > 0.1, f"h and w of the image rows swapped, largest logit difference {d:.4f} (want > 0.1)")
    d = diff(ref[1], single(image(), (emb, r3, delta + 777))[1])
    check("text shift, single steps", d > 0.1, f"shift + 777 after the prompt, largest logit difference {d:.4f} (want > 0.1)")
    (b0, s0), (b1, s1), (b2, s2) = batch(delta), batch(delta), batch(delta + 777)

    def eq(x, y):  # equal leading tokens per chat
        return [next((j for j, (u, v) in enumerate(zip(p, q)) if u != v), len(p)) for p, q in zip(x, y)]

    check("repeat, batched steps", b0 == b1, f"the same four chats twice, equal tokens {eq(b0, b1)} of 48 (slots {s0}, {s1})")
    check("text shift, batched steps", b0[1] != b2[1], f"shift + 777 of the image chat (second), equal tokens {eq(b0, b2)} of 48 (slots {s2})")
    long_text = enc("<|im_start|>user\n") + hay[:LONG] + after[1:]
    alone = single(long_text, steps=0)[0]
    e.reset()
    s0 = e.start_begin(image(), 0, mm=(emb, r3, delta))
    while not e.prefill_more(1 << 30, s0):
        pass
    chat = [e.start_finish(s0)[0]]
    s1 = e.start_begin(long_text, 0)
    during = 0  # steps of the image chat while the long prompt was in the C workers' hands
    while not e.prefill_more(1 << 30, s1):
        chat += e.step_batch([s0])[0]
        during += 1
    e.start_finish(s1)
    d = diff(alone, logits())
    e.release(s0)
    e.release(s1)
    e.reset()
    s0, t = start(image(), 0, (emb, r3, delta))
    own = [t]
    for _ in range(during):
        own += e.step_batch([s0])[0]
    e.release(s0)
    check("long text beside an image chat", d == 0, f"largest logit difference to the prompt alone {d:.4f} (want 0)")
    n_eq = next((i for i, (u, v) in enumerate(zip(chat, own)) if u != v), min(len(chat), len(own)))
    check("image chat beside the long text", chat == own and (during > 0 or not d3),
          f"{during} steps during the prefill, {n_eq} of {len(own)} tokens as on its own" + (" (want > 0 steps)" if d3 else ""))
    e.close()
    print(("PASS" if not bad else f"FAIL: {bad} checks") + ("" if d3 else " (one worker per card: not the two-worker case)"))
    return bad != 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["d3"], ["d3-lost"]):
        sys.exit(__doc__)
    if sys.argv[2:] == ["d3-lost"]:  # the C worker must fail in this very process, after it made its tables
        if os.environ.get("FLASH_PAR_FALLBACK"):
            sys.exit("FAIL: the engine restarted itself in plain TP2, no C worker was ever loaded here")
        if not os.environ.get("FLASH_TEST_CP_LOAD_OOM"):
            sys.exit("d3-lost needs FLASH_TEST_CP_LOAD_OOM=4050")
        os.environ["FLASH_D3_OFF_RESTART_GB"] = "0"  # no restart in plain TP2 after the failure
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else ""))
