"""Qwen3.5 vision tower (ViT, 27 blocks) in plain PyTorch, plus image preprocessing and the
multimodal RoPE positions of a prompt. Only torch, safetensors, numpy and PIL are needed (no
transformers), so the server does not depend on a transformers version that knows qwen3_5.

The engine consumes the encoder output as the prompt embeddings of the image rows; their token
ids are content-derived (>= IMG_TOKEN) so that the engine's prefix cache tells images apart."""
import contextlib
import hashlib
import json
import math
import os
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from features.image_files import read
from features.vision_input import IMG_TOKEN, VisionUnavailable, content_ids, load_image_bytes  # noqa: F401 (also read from here)
from qe_env import env_int, env_str


def cuda_failure(ex):
    """[i127-vision-oom] an exception of the encoder's device work (CUDA error, out of memory, cuBLAS), not of the input"""
    if isinstance(ex, torch.cuda.OutOfMemoryError) or isinstance(ex, getattr(torch, "AcceleratorError", ())):
        return True
    m = str(ex)
    return isinstance(ex, RuntimeError) and ("CUDA" in m or "CUBLAS" in m or "cuDNN" in m)


CPU_THREADS = 4  # of PyTorch, for each thread that calls it: rows checked and joined on the host


class VisionEncoder:
    # [i127-vision-oom] (class defaults: also for encoders built without __init__, the CPU tests)
    ondemand = False
    reclaim = None  # callable(bytes): the server's VRAM lending hook, used to recover from a device failure (both modes)
    broken_at = None  # time of the last failed recovery: the encoder is unavailable until a retry succeeds
    retry_s = 60.0  # QE_VISION_RETRY_S: a broken encoder is tried again at most this often (a request or the /health probe)

    def few_threads(self):
        """PyTorch starts a team as large as the cores for each worker thread that joins an image's rows, and keeps it: 769 threads. For an encoder on a card four
        do that work as fast (one thread: 23 ms more for a large image); one on the CPU needs them all"""
        if self.dev.type != "cpu":
            torch.set_num_threads(min(CPU_THREADS, torch.get_num_threads()))

    def __init__(self, model_dir, device="cuda:0", max_pixels=4 * 1024 * 1024, res32=None, min_pixels=None):
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        v = cfg["vision_config"]
        self.cfg = cfg
        mt = cfg.get("model_type", "")
        # [q35-vision] Qwen4-35B-A3B (qwen4_moe): the same tower shape as Flash-Next's (27 x 1152, out 2048); the Flash-Next
        # precision defaults (fp32 residual, fp16 GEMMs) apply, checked against an HF fp32 forward
        flashlike = mt.startswith("qwen4_exp") or mt.startswith("qwen4_moe")
        self.q35 = mt.startswith("qwen4_moe")
        # fp32 residual stream (GEMMs stay bf16): Qwen3.8-Flash-Next's tower is more sensitive to the bf16 residual
        # than the 27B one (vs HF fp32, test_screen.png: cos min 0.81 -> 0.88, mean 0.9981 -> 0.9992; 27B: already
        # 0.992 / 0.9997 in bf16, unchanged). Default: on for Flash-Next only (QE_VISION_RES32=0/1 overrides).
        if res32 is None:
            res32 = bool(env_int("QE_VISION_RES32", int(flashlike)))
        self.res32 = res32
        # GEMM dtype: fp16 for Flash-Next (vs HF fp32 on test_screen.png: cos min 0.998 / mean 0.99998 / rel err 0.008,
        # bf16 0.88 / 0.9992 / 0.050 at the same speed; the largest GEMM output, MLP fc2, stays ~10.6K < 65504 on
        # screenshots, photos, flat / noise images up to 4 MPix; a non-finite output falls back to bf16), bf16 for
        # the 27B (unchanged). QE_VISION_DTYPE=fp16|bf16|fp32 overrides.
        self.dev = torch.device(device)
        # a CPU host has no fp16 / bf16 hardware on most desktop chips (no AVX512_BF16): fp32 AVX2 is the fast lane
        dt_def = "fp16" if flashlike else ("fp32" if self.dev.type == "cpu" else "bf16")
        dt = env_str("QE_VISION_DTYPE", dt_def).strip().lower()
        if dt not in ("fp16", "bf16", "fp32"):
            print(f"[env] warning: QE_VISION_DTYPE={dt!r} is not fp16, bf16 or fp32, using the default", flush=True)
            dt = dt_def
        self.dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dt]
        self.patch, self.merge, self.tps = v["patch_size"], v["spatial_merge_size"], v["temporal_patch_size"]
        self.dim, self.heads, self.depth = v["hidden_size"], v["num_heads"], v["depth"]
        self.side = int(v["num_position_embeddings"] ** 0.5)
        self.image_token = cfg["image_token_id"]
        self.vstart, self.vend = cfg["vision_start_token_id"], cfg["vision_end_token_id"]
        pp = json.load(open(os.path.join(model_dir, "processor_config.json"))).get("image_processor")
        if pp is None:  # [q35-vision] Qwen4: the image processor settings live in preprocessor_config.json
            pp = json.load(open(os.path.join(model_dir, "preprocessor_config.json")))
        self.mean = np.array(pp["image_mean"], np.float32)
        self.std = np.array(pp["image_std"], np.float32)
        self.min_pixels = pp["size"]["shortest_edge"]
        self.max_pixels = min(pp["size"]["longest_edge"], max_pixels)
        # [vision-floor] CLI override for the upscale floor; clamped to the cap so a min>max stamp
        # cannot upscale past it (smart_resize checks the cap branch first).
        if min_pixels is not None:
            self.min_pixels = min(int(min_pixels), self.max_pixels)
        self.n_floored = 0  # [vision-floor] images upscaled to the floor so far (/api/stats vision.floored)
        rp = (v.get("rope_parameters") or {})
        theta = rp.get("rope_theta", 10000.0)
        hd = self.dim // self.heads
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, hd // 2, 2, dtype=torch.float32) / (hd // 2)))
        self.inv_freq = self.inv_freq.to(self.dev)

        # QE_VISION_STREAM=1: the 27 blocks' weights stay in pinned host memory and are copied to the GPU block by
        # block (one block ahead, on a side stream) during each encode: less resident VRAM next to the Flash-Next
        # expert cache, ~30 MB copied per block
        self.stream = self.dev.type == "cuda" and bool(
            env_int("QE_VISION_STREAM", int(flashlike)))
        # [q35-vision] QE_VISION_ONDEMAND=1 (Qwen4 default): no resident VRAM at all. Every weight (the blocks and the
        # small rest: patch embedding, position table, merger) stays in pinned host memory; an encode allocates its
        # device buffers, streams the weights in and gives everything back to the driver afterwards (torch's cached
        # pool emptied). Before an encode the server may make room on the card (self.reserve(bytes), the engine's
        # VRAM lending); a text-only request never touches the encoder.
        self.ondemand = self.stream and bool(env_int("QE_VISION_ONDEMAND", int(self.q35)))
        self.reserve = None  # callable(bytes): the server's VRAM lending hook (ondemand)
        self.retry_s = float(env_int("QE_VISION_RETRY_S", 60))
        self.hw = None
        ip = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(ip):
            idx = json.load(open(ip))["weight_map"]
        else:  # single-file checkpoint (e.g. tools/quant_int8.py output): no index
            with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as st:
                idx = {k: "model.safetensors" for k in st.keys()}
        names = [k for k in idx if k.startswith("model.visual.")]
        w = {}
        for f in sorted({idx[k] for k in names}):
            with safe_open(os.path.join(model_dir, f), "pt") as st:
                for k in names:
                    if idx[k] == f:
                        kk = k[len("model.visual."):]
                        host = self.stream and (kk.startswith("blocks.") or self.ondemand)
                        w[kk] = st.get_tensor(k).to("cpu" if host else self.dev, self.dt)
        if self.stream:  # blocks: pinned host copies (moved off the GPU before anything else is allocated)
            self.hw = [{k: w.pop(k).pin_memory() for k in [k for k in w if k.startswith(f"blocks.{i}.")]}
                       for i in range(self.depth)]
            self.copy_stream = torch.cuda.Stream(self.dev)
            self.wfree = [None, None]  # event: the compute stream is done with the buffer
            if self.ondemand:  # the rest pinned too; device buffers per encode (_dev_alloc)
                w = {k: t.pin_memory() for k, t in w.items()}
                self.wbuf = None
            else:  # two fixed device buffers (block i in buffer i % 2): no allocator churn across streams
                self.wbuf = [{k: torch.empty_like(t, device=self.dev) for k, t in self.hw[0].items()} for _ in range(2)]
        self.whost = w if self.ondemand else None
        self.w = w
        self.pe_w = w["patch_embed.proj.weight"].reshape(self.dim, -1)
        self.cache = {}  # image digest -> (embeddings on CPU, (t, h, w))
        # the encoder's launches go through gate() (a context manager; the server sets the engine's driver gate,
        # Engine.driver_gate): with LAZY module loading a new image shape loads kernels, which must not happen while
        # the engine's collectives spin on this card. The start-up encode below runs
        # before the engine exists: no gate needed
        self.gate = contextlib.nullcontext
        self.cache_bytes, self.cache_limit = 0, env_int("QE_VISION_CACHE_MB", 2048) << 20
        # largest image once: PyTorch's pool then already holds the encoder's peak memory, so a
        # KV cache planned afterwards (engine start) leaves room for it. A CPU host has no pool to
        # pre-heat, and the max-size encode takes minutes there - the first real image pays it once
        if not self.ondemand and self.dev.type == "cuda":
            side = int(math.sqrt(self.max_pixels))
            self.encode(*self.preprocess(Image.new("RGB", (side, side))))
            torch.cuda.synchronize(self.dev)
        else:  # [i71-vision-lend] one small encode before the engine plans: what torch keeps after its first encode (cuBLAS
            # handles, lazily loaded kernels, ~60 MB) is then part of the plan instead of taking that much of the experts
            # back from every later lend (host-backed for good, slower decode), and the first image is not slower
            self.encode(*self.preprocess(Image.new("RGB", (1344, 768))))

    # ------------------------------------------------------------------ on-demand device memory ([q35-vision])
    def need_bytes(self, n):
        """device bytes an encode of n patches takes (ondemand): the small weights + two block buffers + the peak of the
        activations (measured; a margin on top)"""
        wb = 0
        if self.ondemand:  # (resident: the weights are on the device already)
            wb = sum(t.numel() for t in self.whost.values()) * 2 + 2 * sum(t.numel() for t in self.hw[0].values()) * 2
        return int(wb + n * self.act_bytes_per_patch + (128 << 20))

    # activations: measured peaks (fp16, fp32 residual, Qwen4 tower) 292 / 371 / 512 MiB at 3.9K / 7.8K / 15.6K patches =
    # ~220 MiB + 19.6 KB per patch (weights included): 26 KB per patch + 128 MiB over the weights bounds them
    act_bytes_per_patch = 26 * 1024

    def _dev_alloc(self):
        self.w = {k: t.to(self.dev, non_blocking=True) for k, t in self.whost.items()}
        self.wbuf = [{k: torch.empty_like(t, device=self.dev) for k, t in self.hw[0].items()} for _ in range(2)]
        self.wfree = [None, None]
        self.pe_w = self.w["patch_embed.proj.weight"].reshape(self.dim, -1)

    def _dev_free(self):
        torch.cuda.current_stream(self.dev).synchronize()
        self.copy_stream.synchronize()
        self.w, self.wbuf, self.wfree = self.whost, None, [None, None]
        self.pe_w = self.w["patch_embed.proj.weight"].reshape(self.dim, -1)
        try:  # cuBLAS keeps a workspace per stream in torch's pool: released too
            torch._C._cuda_clearCublasWorkspaces()
        except Exception:
            pass
        torch.cuda.empty_cache()  # the pool back to the driver: the engine takes the memory back (its VRAM regrow)

    # ------------------------------------------------------------------ preprocessing
    def smart_resize(self, h, w):
        f = self.patch * self.merge
        hb, wb = max(f, round(h / f) * f), max(f, round(w / f) * f)
        if hb * wb > self.max_pixels:
            beta = math.sqrt(h * w / self.max_pixels)
            hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
        elif hb * wb < self.min_pixels:
            self.n_floored += 1  # [vision-floor] this image upscales to the floor: counted in /api/stats
            beta = math.sqrt(self.min_pixels / (h * w))
            hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
            if hb * wb > self.max_pixels:  # [vision-floor] the cap is the hard limit: when the floor's patch
                # rounding (ceil) would pass it, round down instead — a slightly smaller upscale beats a cap breach
                hb, wb = max(f, math.floor(h * beta / f) * f), max(f, math.floor(w * beta / f) * f)
        if hb * wb > self.max_pixels:  # a very thin image: its shorter side is one patch already, the longer one gives way
            n = max(f, self.max_pixels // min(hb, wb) // f * f)
            hb, wb = (n, wb) if hb > wb else (hb, n)
        return hb, wb

    def preprocess(self, img):
        """PIL image -> (patches [N, 3*2*16*16] float32, grid (t, h, w)) as Qwen2VLImageProcessor."""
        img = img.convert("RGB")
        H, W = self.smart_resize(img.height, img.width)
        img = img.resize((W, H), Image.BICUBIC)
        x = (np.asarray(img, np.float32) / 255.0 - self.mean) / self.std  # [H, W, 3]
        x = x.transpose(2, 0, 1)[None].repeat(self.tps, 0)  # [T=2, 3, H, W]
        p, m = self.patch, self.merge
        gh, gw = H // p, W // p
        x = x.reshape(1, self.tps, 3, gh // m, m, p, gw // m, m, p)
        x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return np.ascontiguousarray(x.reshape(gh * gw, 3 * self.tps * p * p)), (1, gh, gw)

    # ------------------------------------------------------------------ encoder
    def _pos_embed(self, gh, gw):
        m, side = self.merge, self.side
        n = gh * gw
        k = torch.arange(n, device=self.dev)
        bw = gw // m
        row = (k // (m * m * bw)) * m + (k // m) % m
        col = ((k // (m * m)) % bw) * m + k % m

        def taps(i, size):
            src = i.float() * (side - 1) / max(size - 1, 1)
            fl = torch.floor(src)
            t = (fl.long()[:, None] + torch.arange(2, device=self.dev)).clamp(0, side - 1)
            wt = (1 - (src[:, None] - fl[:, None] - torch.arange(2, device=self.dev)).abs()).clamp(min=0)
            return t, wt
        ht, hw_ = taps(row, gh)
        wt, ww = taps(col, gw)
        ind = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4)
        wgt = (hw_[:, :, None] * ww[:, None, :]).reshape(-1, 4)
        tab = self.w["pos_embed.weight"]
        e = tab[ind[:, 0]].float() * wgt[:, 0, None]
        for j in range(1, 4):  # tap by tap: no [n, 4, dim] fp32 temporary
            e += tab[ind[:, j]].float() * wgt[:, j, None]
        return e.to(self.dt), row, col

    def encode(self, patches, grid):
        if not self.ondemand:
            return self._encode(patches, grid)
        if self.reserve is not None:
            self.reserve(self.need_bytes(patches.shape[0]))
        self._dev_alloc()
        try:
            return self._encode(patches, grid).cpu()
        finally:
            self._dev_free()

    @torch.no_grad()
    def _encode(self, patches, grid):
        _, gh, gw = grid
        w = self.w
        x = torch.from_numpy(patches).to(self.dev, self.dt)
        x = F.linear(x, self.pe_w, w["patch_embed.proj.bias"])
        pe, row, col = self._pos_embed(gh, gw)
        x = x.float() + pe.float() if self.res32 else x + pe
        fr = torch.cat([row.float()[:, None] * self.inv_freq, col.float()[:, None] * self.inv_freq], -1)
        fr = torch.cat([fr, fr], -1)
        cos, sin = fr.cos()[:, None, :], fr.sin()[:, None, :]  # [n, 1, hd]
        n, hd = x.shape[0], self.dim // self.heads

        CH = 4096  # row chunks bound the temporaries (same math)

        def ln(t, b, w=w):  # LayerNorm -> GEMM input (in fp32 for the fp32 residual)
            if self.res32:
                return F.layer_norm(t, (self.dim,), w[b + "weight"].float(), w[b + "bias"].float(), 1e-6).to(self.dt)
            return F.layer_norm(t, (self.dim,), w[b + "weight"], w[b + "bias"], 1e-6)

        cur = torch.cuda.current_stream(self.dev) if self.stream else None

        def fetch(i):  # block i's weights -> device buffer i % 2 on the copy stream (streamed mode)
            buf = self.wbuf[i % 2]
            with torch.cuda.stream(self.copy_stream):
                if self.wfree[i % 2] is not None:
                    self.copy_stream.wait_event(self.wfree[i % 2])
                for k, t in self.hw[i].items():
                    buf[k.replace(f"blocks.{i}.", "blocks.0.")].copy_(t, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
            return {k.replace("blocks.0.", f"blocks.{i}."): t for k, t in buf.items()}, ev
        nxt = fetch(0) if self.stream else None

        def rot(t):
            out = torch.empty_like(t)
            for s in range(0, n, CH):
                u = t[s:s + CH].float()
                u2 = torch.cat([-u[..., hd // 2:], u[..., :hd // 2]], -1)
                out[s:s + CH] = (u * cos[s:s + CH] + u2 * sin[s:s + CH]).to(self.dt)
            return out
        for i in range(self.depth):
            b = f"blocks.{i}."
            if self.stream:
                w, ev = nxt
                cur.wait_event(ev)
                if i + 1 < self.depth:
                    nxt = fetch(i + 1)
            h = ln(x, b + "norm1.", w)
            qkv = F.linear(h, w[b + "attn.qkv.weight"], w[b + "attn.qkv.bias"]).view(n, 3, self.heads, hd)
            del h
            q, k, v = rot(qkv[:, 0]), rot(qkv[:, 1]), qkv[:, 2]
            a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                               v.transpose(0, 1)[None])
            a = a[0].transpose(0, 1).reshape(n, self.dim)
            del q, k, v, qkv
            x += F.linear(a, w[b + "attn.proj.weight"], w[b + "attn.proj.bias"])
            del a
            for s in range(0, n, CH):
                h = ln(x[s:s + CH], b + "norm2.", w)
                h = F.gelu(F.linear(h, w[b + "mlp.linear_fc1.weight"], w[b + "mlp.linear_fc1.bias"]),
                           approximate="tanh")
                x[s:s + CH] += F.linear(h, w[b + "mlp.linear_fc2.weight"], w[b + "mlp.linear_fc2.bias"])
            if self.stream:  # buffer i % 2 may take block i + 2 once this block's kernels are done
                self.wfree[i % 2] = torch.cuda.Event()
                self.wfree[i % 2].record(cur)
        w = self.w
        x = ln(x, "merger.norm.", w)
        x = x.view(-1, self.dim * self.merge ** 2)
        x = F.gelu(F.linear(x, w["merger.linear_fc1.weight"], w["merger.linear_fc1.bias"]))
        x = F.linear(x, w["merger.linear_fc2.weight"], w["merger.linear_fc2.bias"])
        return x.to(torch.bfloat16)  # [tokens, out_hidden] bf16 (the engine input)

    def embed(self, data):
        """Raw image bytes -> (digest, embeddings [tokens, hidden] bf16 CPU, grid (t, h, w))."""
        dg = hashlib.sha256(data).digest()
        hit = self.cache.get(dg)
        if hit is not None:
            self.cache[dg] = self.cache.pop(dg)  # LRU order
            return (dg,) + hit
        patches, grid = self.preprocess(read(data))
        e = self.encode_safe(patches, grid)
        self.cache[dg] = (e, grid)
        self.cache_bytes += e.numel() * e.element_size()
        while self.cache_bytes > self.cache_limit and len(self.cache) > 1:
            old = next(iter(self.cache))
            e0 = self.cache.pop(old)[0]
            self.cache_bytes -= e0.numel() * e0.element_size()
        return dg, e, grid

    # ------------------------------------------------------------------ device failures ([i127-vision-oom])
    def _health(self):
        h = self.__dict__.get("health")
        if h is None:
            h = self.__dict__["health"] = {"encodes": 0, "cuda_errors": 0, "recovered": 0, "unavailable": 0,
                                           "broken": False, "broken_since": None, "last_error": None}
        return h

    def retry_due(self):
        return self.broken_at is not None and time.time() - self.broken_at >= self.retry_s

    def encode_safe(self, patches, grid):
        return self._safe(lambda: self._encode_dev(patches, grid), lambda: self.need_bytes(patches.shape[0]))

    def _safe(self, run, need, n=1):
        """run(), an encode of n images (embeddings on the CPU; need(): its device bytes), with recovery from a device failure: a CUDA error / OOM in the encoder (seen when
        the expert cache had filled the card, issue #127) frees the encoder's device memory, has the engine lend room
        (reclaim) and retries once. If that fails too, the encoder is marked broken (log line, /health, /api/stats) and
        image requests get VisionUnavailable (HTTP 503) at once until a retry, at most every retry_s, succeeds."""
        h = self._health()
        if self.broken_at is not None and not self.retry_due():
            h["unavailable"] += 1
            raise VisionUnavailable(self.broken_msg())
        first = None
        if self.broken_at is None:
            try:
                e = run()
                h["encodes"] += n
                return e
            except Exception as ex:
                if not cuda_failure(ex):
                    raise
                first = ex
                h["cuda_errors"] += 1
                h["last_error"] = str(ex).splitlines()[0][:300]
                print(f"vision: encoder CUDA error ({h['last_error']}); freeing its device memory, lending "
                      f"{need() / 2**20:.0f} MiB from the engine and retrying\n"
                      + "".join(traceback.format_exception(ex, limit=-4)).rstrip(), flush=True)
        self._release()
        try:
            if self.reclaim is not None:
                with self.gate():  # (the engine's lending runs under its driver gate)
                    self.reclaim(need())
            e = run()
        except Exception as ex:
            if not cuda_failure(ex):
                raise
            self._release()
            was = self.broken_at is not None
            self.broken_at = time.time()
            h["broken"] = True
            h["broken_since"] = h["broken_since"] or self.broken_at
            h["cuda_errors"] += 1
            h["unavailable"] += 1
            h["last_error"] = str(ex).splitlines()[0][:300]
            if not was:  # (one line when it breaks; the failed retries only count)
                print(f"vision: the encoder is UNAVAILABLE ({h['last_error']}): image requests answer 503 (text is not "
                      f"affected); retried at most every {self.retry_s:.0f} s; /health shows vision: broken\n"
                      + "".join(traceback.format_exception(ex, limit=-4)).rstrip(), flush=True)
            raise VisionUnavailable(self.broken_msg()) from ex
        if self.broken_at is not None:
            print(f"vision: encoder recovered after {time.time() - h['broken_since']:.0f} s unavailable", flush=True)
        elif first is not None:
            print("vision: encoder recovered on the retry", flush=True)
        self.broken_at = None
        h["broken"], h["broken_since"] = False, None
        h["recovered"] += 1
        h["encodes"] += n
        return e

    def broken_msg(self):
        h = self._health()
        return (f"the vision encoder is unavailable on this server after a device error ({h['last_error']}); "
                f"retried at most every {self.retry_s:.0f} s")

    def _release(self):
        """after a device failure: the encoder's device memory of the failed encode back (on demand: all of it, as
        _dev_free; resident: torch keeps its pool, the lending makes the room). The encoder's own streams only, never a
        device-wide sync (the engine's collectives may spin on this card), inside the gate as _dev_free"""
        with self.gate():
            for f in (lambda: torch.cuda.current_stream(self.dev).synchronize(),
                      lambda: self.copy_stream.synchronize() if getattr(self, "copy_stream", None) is not None else None):
                try:
                    f()
                except Exception:
                    pass
            if self.ondemand and getattr(self, "whost", None) is not None:
                self.w, self.wbuf, self.wfree = self.whost, None, [None, None]
                self.pe_w = self.w["patch_embed.proj.weight"].reshape(self.dim, -1)
                try:
                    torch._C._cuda_clearCublasWorkspaces()
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def selftest(self):
        """/health's probe of a broken encoder (replicas: the router sends it no images while broken): one small encode,
        not cached. True when the encoder works again."""
        try:
            self.encode_safe(*self.preprocess(Image.new("RGB", (64, 64), (127, 0, 0))))
            return True
        except VisionUnavailable:
            return False

    def _encode_dev(self, patches, grid):
        """the encode of one image (fp16 with the bf16 re-encode on a non-finite output): embeddings on the CPU"""
        with self.gate():  # (the launches only: the kernels then run next to the engine's steps)
            e = self.encode(patches, grid)
            # (the finiteness check's kernels launch inside the gate too, review q27_perf L4; read after it, no sync here)
            fin = torch.isfinite(e).all() if self.dt == torch.float16 else None
        if fin is not None and not bool(fin):  # fp16 overflow: this image again in bf16
            print("vision: non-finite fp16 encoder output, image re-encoded in bf16", flush=True)
            if self.ondemand:  # [q35-vision] bf16 pinned copies for this encode only
                dt, wh0, hw0 = self.dt, self.whost, self.hw
                try:
                    with self.gate():
                        self.dt = torch.bfloat16
                        self.whost = {k: v.to(torch.bfloat16).pin_memory() for k, v in wh0.items()}
                        self.hw = [{k: v.to(torch.bfloat16).pin_memory() for k, v in d.items()} for d in hw0]
                        e = self.encode(patches, grid)
                finally:
                    self.dt, self.whost, self.hw = dt, wh0, hw0
                    self.w = wh0
                    self.pe_w = wh0["patch_embed.proj.weight"].reshape(self.dim, -1)
                fin = None
        if fin is not None and not bool(fin):
            dt, w0, hw0 = self.dt, self.w, self.hw
            wb0 = getattr(self, "wbuf", None)
            try:
                with self.gate():  # (bf16 kernels never ran before; pin_memory registers host memory)
                    self.dt, self.w = torch.bfloat16, {k: v.to(torch.bfloat16) for k, v in w0.items()}
                    if hw0:
                        self.hw = [{k: v.to(torch.bfloat16).pin_memory() for k, v in d.items()} for d in hw0]
                        self.wbuf = [{k: torch.empty_like(t, dtype=torch.bfloat16) for k, t in b.items()} for b in wb0]
                    self.pe_w = self.w["patch_embed.proj.weight"].reshape(self.dim, -1)
                    e = self.encode(patches, grid)
            finally:
                self.dt, self.w, self.hw = dt, w0, hw0
                if hw0:
                    self.wbuf = wb0
                self.pe_w = w0["patch_embed.proj.weight"].reshape(self.dim, -1)
        return e.cpu()

    # ------------------------------------------------------------------ prompt assembly
    def expand(self, ids, images):
        """Replaces the i-th <|image_pad|> in ids with images[i]'s rows: content-derived ids
        (>= IMG_TOKEN), and computes the M-RoPE positions. images: list of raw bytes.
        Returns (ids, embeddings [rows, hidden] bf16 or None, rope3 int32 [n, 3] or None, delta)."""
        pads = [i for i, t in enumerate(ids) if t == self.image_token]
        if len(pads) != len(images):
            raise ValueError(f"{len(images)} images but {len(pads)} image placeholders")
        if not images:
            return ids, None, None, 0
        out, embs, pos = [], [], []
        cur, prev = 0, 0
        for p, data in zip(pads, images):
            text = ids[prev:p]
            out += text
            pos += [(cur + i,) * 3 for i in range(len(text))]
            cur += len(text)
            dg, e, (t, gh, gw) = self.embed(data)
            lh, lw = gh // self.merge, gw // self.merge
            out += content_ids(dg, lh * lw)
            pos += [(cur, cur + r, cur + c) for r in range(lh) for c in range(lw)]
            cur += max(lh, lw)
            embs.append(e)
            prev = p + 1
        text = ids[prev:]
        out += text
        pos += [(cur + i,) * 3 for i in range(len(text))]
        cur += len(text)
        emb = torch.cat(embs).contiguous()
        rope3 = np.asarray(pos, np.int32)
        return out, emb, rope3, cur - len(out)
