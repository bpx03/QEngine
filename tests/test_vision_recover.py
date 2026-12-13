"""CPU test [i127-vision-oom] (issue #127): a device failure of the vision encoder (CUDA error / out of memory) no longer
poisons a server. The encode is retried once after the engine lends room (reclaim); if the retry fails too, the encoder
is marked broken: image requests get VisionUnavailable (HTTP 503) at once, a retry happens at most every retry_s, and a
successful retry clears it. A bad input (not a CUDA error) still raises as before and changes nothing. Router: image
requests avoid replicas whose /health says vision broken (all broken: routed as usual), the router's /health says
degraded with vision_down. No GPU, no model files.
Usage: python3 tests/test_vision_recover.py"""
import contextlib
import io
import os
import sys
import types

import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "server"))
import vision  # noqa: E402
from vision import VisionEncoder, VisionUnavailable, cuda_failure  # noqa: E402

fails = []


def check(c, what):
    print(("PASS " if c else "FAIL ") + what)
    if not c:
        fails.append(what)


def fake_encoder(script):
    """script: one entry per device encode: None = works, an exception = raised by it"""
    v = VisionEncoder.__new__(VisionEncoder)  # (no weights: encode / preprocess replaced)
    v.cache, v.cache_bytes, v.cache_limit = {}, 0, 1 << 30
    v.dt, v.w, v.hw, v.pe_w = torch.bfloat16, {}, None, None
    v.dim, v.retry_s = 4, 60.0
    v.gate = contextlib.nullcontext
    v.preprocess = lambda img: (torch.zeros(16, 4).numpy(), (1, 4, 4))
    v.calls, v.lent = 0, []
    v.reclaim = lambda b: v.lent.append(b)

    def encode(patches, grid):
        i = v.calls
        v.calls += 1
        ex = script[i] if i < len(script) else None
        if ex is not None:
            raise ex
        return torch.ones((4, 4), dtype=torch.bfloat16)
    v.encode = encode
    return v


def img(seed):
    b = io.BytesIO()
    Image.new("RGB", (8, 8), (seed, 0, 0)).save(b, "PNG")
    return b.getvalue()


OOM = RuntimeError("CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported")
UNK = RuntimeError("CUDA error: unknown error")
now = [1000.0]
vision.time = types.SimpleNamespace(time=lambda: now[0])  # (a fake clock for the retry interval)

check(cuda_failure(OOM) and cuda_failure(UNK) and cuda_failure(torch.cuda.OutOfMemoryError("CUDA out of memory.")),
      "CUDA errors / out of memory are device failures")
check(not cuda_failure(ValueError("cannot identify image file")) and not cuda_failure(RuntimeError("bad shape")),
      "input errors are not device failures")

# 1. one failure, the retry after the lending works: the request is served
v = fake_encoder([OOM])
dg, e, grid = v.embed(img(1))
h = v._health()
check(e.shape == (4, 4) and v.calls == 2, "OOM then retry: served (2 encodes)")
check(len(v.lent) == 1 and v.lent[0] == v.need_bytes(16), "the retry lent need_bytes(patches) from the engine first")
check(h["cuda_errors"] == 1 and h["recovered"] == 1 and not h["broken"] and v.broken_at is None,
      "counters: 1 CUDA error, 1 recovery, not broken")
check(dg in v.cache, "the recovered encode is cached")
v.embed(img(1))
check(v.calls == 2, "a cache hit needs no encode")

# 2. the retry fails too: broken, 503 at once, retried after retry_s, recovered
v = fake_encoder([OOM, UNK])
try:
    v.embed(img(2))
    check(False, "OOM + failed retry raises VisionUnavailable")
except VisionUnavailable as ex:
    check("unknown error" in str(ex), "OOM + failed retry raises VisionUnavailable naming the error")
h = v._health()
check(h["broken"] and h["broken_since"] == 1000.0 and h["cuda_errors"] == 2 and h["unavailable"] == 1,
      "broken: since recorded, 2 CUDA errors, 1 refused")
n0 = v.calls
for t in (1001.0, 1059.0):
    now[0] = t
    try:
        v.embed(img(3))
        check(False, "broken: refused at once")
    except VisionUnavailable:
        pass
check(v.calls == n0 and h["unavailable"] == 3 and not v.retry_due(), "broken: refused without a device call before retry_s")
now[0] = 1061.0
check(v.retry_due(), "retry due after retry_s")
dg, e, grid = v.embed(img(3))
check(v.calls == n0 + 1 and not h["broken"] and v.broken_at is None and h["recovered"] == 1,
      "after retry_s: one encode, recovered, not broken")
check(len(v.lent) == 2, "every recovery attempt lends first")

# 3. a broken encoder whose retry fails again stays broken (no extra log state), the next retry after retry_s again
v = fake_encoder([UNK, UNK, UNK])
now[0] = 2000.0
for _ in range(1):
    try:
        v.embed(img(4))
    except VisionUnavailable:
        pass
now[0] = 2061.0
try:
    v.embed(img(4))
    check(False, "a failed retry stays broken")
except VisionUnavailable:
    check(v._health()["broken"] and v.broken_at == 2061.0 and v._health()["broken_since"] == 2000.0,
          "a failed retry stays broken; broken_since kept, next retry counted from now")
now[0] = 2100.0
check(not v.retry_due(), "no retry 39 s after the failed one")
now[0] = 2122.0
check(v.selftest() and not v._health()["broken"], "selftest (the /health probe) recovers it")

# 4. a bad input is not a device failure: raised as before, no counters, not broken
v = fake_encoder([ValueError("not an image")])
try:
    v.embed(img(5))
    check(False, "a non-CUDA error propagates")
except ValueError:
    h = v._health()
    check(h["cuda_errors"] == 0 and not h["broken"] and v.lent == [], "a non-CUDA error propagates, nothing changes")

# 5. resident mode: need_bytes without the weights (on device already); on demand as before
v = fake_encoder([])
v.act_bytes_per_patch = 26 * 1024
check(v.need_bytes(1000) == 1000 * 26 * 1024 + (128 << 20), "resident need_bytes = activations + 128 MiB")

# 6. router: image requests avoid a broken encoder
import replica  # noqa: E402

rt = replica.Router.__new__(replica.Router)
rt.n, rt.up, rt.load, rt.newconv = 2, [True, True], [0, 0], [0, 0]
rt.keys, rt.sticky, rt.moves, rt.vision_ok = {}, 0, 0, [True, True]
body_img = b'{"messages":[{"role":"user","content":[{"type": "image_url","image_url":{"url":"data:x"}}]}]}'
body_ant = b'{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","data":"x"}}]}]}'
body_txt = b'{"messages":[{"role":"user","content":"describe the \\"type\\": \\"image\\" field"}]}'
check(replica.IMAGE_PART.search(body_img) and replica.IMAGE_PART.search(body_ant), "image parts detected (OpenAI, Anthropic)")
check(not replica.IMAGE_PART.search(body_txt), "text mentioning an image type in a string is no image part")
rt.set_vision(1, False, "CUDA error: unknown error")
rt.load = [3, 0]  # (r1 least loaded: a text request still goes there)
check(rt.route([], image=True)[0] == 0, "image request: the broken replica is skipped")
check(rt.route([], image=False)[0] == 1, "text request: the broken replica still serves text")
rt.vision_ok = [False, False]
check(rt.route([], image=True)[0] == 1, "every encoder broken: routed as usual (the replica answers 503)")
rt.vision_ok = [True, False]
rt.ready = True
from fastapi.testclient import TestClient  # noqa: E402

c = TestClient(replica.build_router_app(rt))
hj = c.get("/health").json()
check(hj.get("status") == "degraded" and hj.get("vision_down") == [1], f"router /health degraded with vision_down [1] ({hj})")
rt.set_vision(1, True)
hj = c.get("/health").json()
check(hj == {"status": "ok", "replicas": 2}, f"router /health ok again ({hj})")

print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAIL'}")
sys.exit(1 if fails else 0)
