"""Hy4-flash vision tower (SigLIP2-So400m 27-layer ViT + RMSNorm Conv2d perceive projector +
image_newline) in plain PyTorch, plus official HYV4VLImageProcessor preprocessing and 3D M-RoPE
positions matching vLLM / HuggingFace hy_v4_flash.

Only torch, safetensors, numpy, and PIL are needed (zero transformers dependency).
Supports arbitrary resolutions up to --max-image-pixels (default 4,194,304 = 2048x2048; pass e.g.
--max-image-pixels 8400000 for native 4K 3840x2160 via bilinear position-embedding interpolation).
"""
import contextlib
import hashlib
import io
import json
import math
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from features.vision import IMG_TOKEN, VisionUnavailable, load_image_bytes  # noqa: F401
from qe_env import env_int, env_str


def _rms_norm(x, weight, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def smart_resize(height, width, factor=32, min_pixels=4096, max_pixels=4194304):
    """Exact HYV4VLImageProcessor smart_resize (supports up to arbitrary max_pixels, e.g. 4K)."""
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError("Image dimensions and pixel limits must be positive and ordered")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Image aspect ratio must not exceed 200")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    h, w = max(h, factor), max(w, factor)
    if h * w > max_pixels:
        # Step down the larger side by one factor if rounding pushed slightly over max_pixels
        if h >= w and h > factor:
            h -= factor
        elif w > factor:
            w -= factor
    return h, w


class Hy4VisionEncoder:
    ondemand = False
    reclaim = None
    broken_at = None
    retry_s = 60.0

    def __init__(self, model_dir, device="cuda:0", max_pixels=4 * 1024 * 1024):
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        v = cfg["vision_config"]
        self.model_dir = model_dir
        self.cfg = cfg
        self.dev = torch.device(device)
        self.cuda = self.dev.type == "cuda"
        # On CPU without native AVX-512 BF16 (e.g. Zen 3), PyTorch emulates bfloat16 matmuls ~10x slower;
        # compute in native FP32 on CPU (HY4_VISION_CPU_BF16=1 restores old bf16) and return bf16 embeddings.
        cpu_bf16 = bool(env_int("HY4_VISION_CPU_BF16", 0))
        self.dt = (torch.bfloat16 if cpu_bf16 else torch.float32) if not self.cuda else torch.bfloat16
        self.res32 = bool(env_int("QE_VISION_RES32", 1))
        self.patch = int(v["patch_size"])                      # 16
        self.merge = int(v["spatial_merge_size"])              # 2
        self.dim = int(v["hidden_size"])                       # 1152
        self.heads = int(v["num_attention_heads"])             # 16
        self.depth = int(v["num_hidden_layers"])               # 27
        self.out_dim = int(v["out_hidden_size"])               # 3072
        self.eps = float(v.get("rms_norm_eps", 1e-5))
        self.interp_mode = str(v.get("interpolate_mode", "bilinear"))
        self.pos_edge = int(v["max_image_size"]) // self.patch  # 128
        self.use_newline = bool(v.get("use_image_newline_token", True))
        self.use_2d_rope = bool(v.get("use_2d_rope", False))
        self.image_token = int(cfg.get("image_token_id", 120120))
        self.vstart = int(cfg.get("vision_start_token_id", 120118))
        self.vend = int(cfg.get("vision_end_token_id", 120119))

        pp_path = os.path.join(model_dir, "processor_config.json")
        if os.path.exists(pp_path):
            pp = json.load(open(pp_path)).get("image_processor", {})
        else:
            pp = {}
        self.mean = np.array(pp.get("image_mean", [0.5, 0.5, 0.5]), np.float32)
        self.std = np.array(pp.get("image_std", [0.5, 0.5, 0.5]), np.float32)
        sz = pp.get("size") or {}
        self.min_pixels = int(pp.get("min_pixels") or sz.get("shortest_edge") or 4096)
        # Do NOT clamp down to 2048x2048 if the user explicitly requested a larger --max-image-pixels (e.g. 4K 3840x2160)
        self.max_pixels = int(max_pixels) if max_pixels and max_pixels > 0 else int(pp.get("max_pixels") or 4194304)

        # Default stream=1 on CUDA: keeps the 27 ViT blocks in pinned host RAM (~800 MB) and double-buffers
        # 1 block (~30 MB) onto GPU per layer. With ondemand=1 (default on CUDA), weights & PyTorch buffers
        # are loaded lazily on the first image and borrow/return dpool VMM tail pages per image (0 permanent VRAM tax).
        stream_def = 1 if self.cuda else 0
        self.stream = self.cuda and bool(
            env_int("HY4_VISION_STREAM", env_int("QE_VISION_STREAM", stream_def))
        )
        self.ondemand = self.cuda and self.stream and bool(env_int("QE_VISION_ONDEMAND", 1))
        self.wait_s = float(env_int("QE_VISION_WAIT_S", 600))
        self.retry_s = float(env_int("QE_VISION_RETRY_S", 60))
        self.reserve = None   # callable(bytes): shared reclaim/reserve hook
        self.borrow = None    # callable(bytes) -> bool: engine dpool VMM borrow hook (wired by server/core/generator.py)
        self.release = None   # callable(): return borrowed dpool VMM pages to engine after torch.cuda.empty_cache()
        self.whost = None     # host non-layer tensors (ondemand CUDA)
        self.hw = None        # list[dict] of 27 pinned ViT blocks (stream CUDA)
        self.w = None
        self.pe_w = None
        self.pos_grid = None
        self.copy_stream = None
        self.enc_stream = None
        self.wbuf = None
        self.wfree = [None, None]
        self.cache = {}  # sha256 -> (embeddings [tokens, 3072] bf16 CPU, (1, gh, gw))
        self.gate = contextlib.nullcontext
        self.cache_bytes = 0
        self.cache_limit = env_int("QE_VISION_CACHE_MB", 2048) << 20

        if not self.ondemand:
            self._load_weights()
            # Resident CUDA mode (QE_VISION_ONDEMAND=0): warm up PyTorch's caching allocator before engine plans VRAM.
            if self.cuda:
                warm_px = min(self.max_pixels, 2048 * 2048)
                side = max(self.patch * self.merge, (int(math.sqrt(warm_px)) // (self.patch * self.merge)) * (self.patch * self.merge))
                self.encode(*self.preprocess(Image.new("RGB", (side, side))))
                torch.cuda.synchronize(self.dev)

    def _load_weights(self):
        if self.whost is not None or self.w is not None:
            return
        t0 = time.time()
        ip = os.path.join(self.model_dir, "model.safetensors.index.json")
        if os.path.exists(ip):
            idx = json.load(open(ip))["weight_map"]
        else:
            with safe_open(os.path.join(self.model_dir, "model.safetensors"), "pt") as st:
                idx = {k: "model.safetensors" for k in st.keys()}

        names = [k for k in idx if k.startswith("vit.")]
        if not names:
            raise RuntimeError(f"no vit.* tensors found in {self.model_dir}")

        w = {}
        for f in sorted({idx[k] for k in names}):
            with safe_open(os.path.join(self.model_dir, f), "pt") as st:
                for k in names:
                    if idx[k] == f:
                        kk = k[len("vit."):]
                        if kk == "embeddings.position_embedding.weight":
                            t = st.get_tensor(k).to("cpu" if self.ondemand else self.dev, torch.float32)
                            w[kk] = t.pin_memory() if self.ondemand else t
                        else:
                            host = (self.stream and kk.startswith("layers.")) or self.ondemand
                            t = st.get_tensor(k).to("cpu" if host else self.dev, self.dt)
                            w[kk] = t.pin_memory() if (self.ondemand and not kk.startswith("layers.")) else t

        if self.stream:
            self.hw = []
            for i in range(self.depth):
                pref = f"layers.{i}."
                blk = {}
                for k in [k for k in list(w) if k.startswith(pref)]:
                    blk[k[len(pref):]] = w.pop(k).pin_memory()
                self.hw.append(blk)

        if self.ondemand:
            self.whost = w
            n_b = sum(t.numel() * t.element_size() for t in w.values()) + sum(
                t.numel() * t.element_size() for blk in (self.hw or ()) for t in blk.values()
            )
            print(f"vision: Hy4 SigLIP2 loaded into pinned host memory ({n_b / 1e6:.0f} MB, {time.time() - t0:.1f} s)",
                  flush=True)
            return

        if self.stream:
            self.copy_stream = torch.cuda.Stream(self.dev)
            self.wbuf = [{k: torch.empty_like(t, device=self.dev) for k, t in self.hw[0].items()} for _ in range(2)]
            self.wfree = [None, None]
        self._bind_nonlayer(w)

    def _bind_nonlayer(self, w):
        self.w = w
        self.pe_w = w["embeddings.patch_embedding.weight"].reshape(self.dim, -1)
        # Pre-reshape position grid [1, 1152, 128, 128] fp32 (skip token 0 per HYV4VisionPatchEmbed)
        self.pos_grid = (
            w["embeddings.position_embedding.weight"][1:]
            .reshape(1, self.pos_edge, self.pos_edge, self.dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

    def need_bytes(self, n):
        """Estimated peak GPU bytes for an on-demand encode of n patches (small weights + 2 ViT blocks +
        FP32 residual + Q/K/V/SDPA + chunked MLP + cuBLAS/allocator headroom)."""
        if self.whost is None or self.hw is None:
            rest, blk = 160 << 20, 32 << 20
        else:
            rest = sum(t.numel() * t.element_size() for t in self.whost.values())
            blk = sum(t.numel() * t.element_size() for t in self.hw[0].values())
        # Residual (fp32) + Q/K/V/attn (bf16) ~ 24 KiB/patch + 320 MiB cuBLAS/SDPA/projector headroom
        return int(rest + 2 * blk + n * 24 * 1024 + (320 << 20))

    def _borrow(self, nbytes):
        if self.borrow is None:
            if self.reserve is not None:
                self.reserve(nbytes)
            return
        t0, delay = time.time(), 0.02
        while not self.borrow(nbytes):
            if time.time() - t0 > self.wait_s:
                raise VisionUnavailable(f"no free VRAM for Hy4 vision encoder ({nbytes / 2**20:.0f} MiB) after "
                                        f"{self.wait_s:.0f} s")
            time.sleep(delay)
            delay = min(delay * 2, 0.5)

    def _dev_alloc(self):
        w = {k: t.to(self.dev, non_blocking=True) for k, t in self.whost.items()}
        self._bind_nonlayer(w)
        self.wbuf = [{k: torch.empty_like(t, device=self.dev) for k, t in self.hw[0].items()} for _ in range(2)]
        self.wfree = [None, None]
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(self.dev)

    def _dev_drop(self):
        for st in (self.enc_stream, self.copy_stream):
            try:
                if st is not None:
                    st.synchronize()
            except Exception:
                pass
        self.w = self.pe_w = self.pos_grid = None
        self.wbuf, self.wfree = None, [None, None]
        try:
            torch._C._cuda_clearCublasWorkspaces()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def _give_back(self):
        with self.gate():
            self._dev_drop()
        if self.release is not None:
            self.release()

    # ------------------------------------------------------------------ preprocessing
    def preprocess(self, img):
        """PIL image -> (patches [gh*gw, 3*16*16] float32, grid (1, gh, gw)) matching HYV4VLImageProcessor."""
        img = img.convert("RGB")
        H, W = smart_resize(img.height, img.width, self.patch * self.merge, self.min_pixels, self.max_pixels)
        if img.height != H or img.width != W:
            img = img.resize((W, H), Image.BICUBIC)
        x = (np.asarray(img, np.float32) / 255.0 - self.mean) / self.std  # [H, W, 3]
        x = x.transpose(2, 0, 1)  # [3, H, W]
        p = self.patch
        gh, gw = H // p, W // p
        x = x.reshape(3, gh, p, gw, p).transpose(1, 3, 0, 2, 4)  # [gh, gw, 3, p, p]
        return np.ascontiguousarray(x.reshape(gh * gw, 3 * p * p)), (1, gh, gw)

    # ------------------------------------------------------------------ encoder
    def _pos_embed(self, gh, gw):
        resized = F.interpolate(
            self.pos_grid,
            scale_factor=((gh + 0.1) / self.pos_edge, (gw + 0.1) / self.pos_edge),
            mode=self.interp_mode,
            align_corners=False,
        )
        if resized.shape[-2:] != (gh, gw):
            resized = F.interpolate(self.pos_grid, size=(gh, gw), mode=self.interp_mode, align_corners=False)
        return resized.flatten(2).transpose(1, 2)[0]  # [gh*gw, 1152] fp32

    @torch.no_grad()
    def _encode(self, patches, grid):
        _, gh, gw = grid
        w = self.w
        x = torch.from_numpy(patches).to(self.dev, self.dt)
        x = F.linear(x, self.pe_w, w["embeddings.patch_embedding.bias"])
        pe = self._pos_embed(gh, gw)
        x = x.float() + pe if self.res32 else x + pe.to(self.dt)

        n, hd = x.shape[0], self.dim // self.heads
        CH = 4096  # row chunks bound MLP/LN scratch VRAM

        def ln(t, wt, bs):
            if self.res32 and self.dt != torch.float32:
                return F.layer_norm(t, (self.dim,), wt.float(), bs.float(), self.eps).to(self.dt)
            return F.layer_norm(t, (self.dim,), wt, bs, self.eps)

        cur = torch.cuda.current_stream(self.dev) if self.stream else None

        def fetch(i):
            buf = self.wbuf[i % 2]
            with torch.cuda.stream(self.copy_stream):
                if self.wfree[i % 2] is not None:
                    self.copy_stream.wait_event(self.wfree[i % 2])
                for k, t in self.hw[i].items():
                    buf[k].copy_(t, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
            return buf, ev

        nxt = fetch(0) if self.stream else None

        for i in range(self.depth):
            if self.stream:
                bw, ev = nxt
                cur.wait_event(ev)
                if i + 1 < self.depth:
                    nxt = fetch(i + 1)
                get = lambda k: bw[k]
            else:
                pref = f"layers.{i}."
                get = lambda k, p=pref: w[p + k]

            h = ln(x, get("input_layernorm.weight"), get("input_layernorm.bias"))
            q = F.linear(h, get("self_attn.q_proj.weight"), get("self_attn.q_proj.bias")).view(1, n, self.heads, hd).transpose(1, 2)
            k = F.linear(h, get("self_attn.k_proj.weight"), get("self_attn.k_proj.bias")).view(1, n, self.heads, hd).transpose(1, 2)
            v = F.linear(h, get("self_attn.v_proj.weight"), get("self_attn.v_proj.bias")).view(1, n, self.heads, hd).transpose(1, 2)
            del h
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, self.dim)
            del q, k, v
            x += F.linear(a, get("self_attn.o_proj.weight"), get("self_attn.o_proj.bias"))
            del a

            ln2_w, ln2_b = get("post_attention_layernorm.weight"), get("post_attention_layernorm.bias")
            fc1_w, fc1_b = get("mlp.dense_h_to_4h.weight"), get("mlp.dense_h_to_4h.bias")
            fc2_w, fc2_b = get("mlp.dense_4h_to_h.weight"), get("mlp.dense_4h_to_h.bias")
            for s in range(0, n, CH):
                h = ln(x[s:s + CH], ln2_w, ln2_b)
                h = F.gelu(F.linear(h, fc1_w, fc1_b))
                x[s:s + CH] += F.linear(h, fc2_w, fc2_b)

            if self.stream:
                self.wfree[i % 2] = torch.cuda.Event()
                self.wfree[i % 2].record(cur)

        # HYV4VisionPatchMerger (rmsnorm_mlp_adapter): RMSNorm -> Conv2d(2, stride=2) -> GELU -> Conv2d(1) -> +image_newline
        x = x.to(self.dt).reshape(1, gh, gw, self.dim)
        x = _rms_norm(x, w["perceive.norm.weight"], self.eps)
        x = x.permute(0, 3, 1, 2).contiguous()  # [1, 1152, gh, gw]
        x = F.conv2d(x, w["perceive.proj.0.weight"], w["perceive.proj.0.bias"], stride=self.merge)
        x = F.gelu(x)
        x = F.conv2d(x, w["perceive.proj.2.weight"], w["perceive.proj.2.bias"], stride=1)
        if self.use_newline:
            b, c, mh, _ = x.shape
            nl = w["perceive.image_newline"].reshape(1, c, 1, 1).expand(b, c, mh, 1).to(x.dtype)
            x = torch.cat((x, nl), dim=-1)
        x = x.flatten(2).transpose(1, 2).reshape(-1, self.out_dim)
        return x.to(torch.bfloat16).contiguous()

    def _run_dev(self, patches, grid):
        if self.enc_stream is None:
            self.enc_stream = torch.cuda.Stream(self.dev)
        with torch.cuda.device(self.dev), torch.cuda.stream(self.enc_stream):
            with self.gate():
                self._dev_alloc()
                out = self._encode(patches, grid)
                done = torch.cuda.Event()
                done.record(self.enc_stream)
            done.synchronize()
            return out.cpu().contiguous()

    def encode(self, patches, grid):
        if not self.ondemand:
            with self.gate():
                return self._encode(patches, grid).cpu().contiguous()
        self._load_weights()
        self._borrow(self.need_bytes(patches.shape[0]))
        err = e = None
        try:
            e = self._run_dev(patches, grid)
        except Exception as ex:
            err = ex
            import traceback
            traceback.clear_frames(ex.__traceback__)
        self._give_back()
        if err is not None:
            raise err
        return e

    def _health(self):
        h = self.__dict__.get("health")
        if h is None:
            h = self.__dict__["health"] = {"encodes": 0, "cuda_errors": 0, "recovered": 0, "unavailable": 0,
                                           "broken": False, "broken_since": None, "last_error": None}
        return h

    def retry_due(self):
        return self.broken_at is not None and (time.time() - self.broken_at) >= self.retry_s

    def broken_msg(self):
        if self.broken_at is None:
            return ""
        rem = max(0.0, self.retry_s - (time.time() - self.broken_at))
        return f"Hy4 vision encoder unavailable ({self._health().get('last_error')}); retry in {rem:.0f}s"

    def selftest(self):
        try:
            patches, grid = self.preprocess(Image.new("RGB", (64, 64)))
            e = self.encode(patches, grid)
            ok = e is not None and e.ndim == 2 and e.shape[1] == self.out_dim and torch.isfinite(e.float()).all().item()
            if ok:
                h = self._health()
                if self.broken_at is not None:
                    h["recovered"] += 1
                self.broken_at = None
                h["broken"] = False
                h["broken_since"] = None
            return bool(ok)
        except Exception as ex:
            h = self._health()
            h["cuda_errors"] += 1
            h["broken"] = True
            h["broken_since"] = self.broken_at = time.time()
            h["last_error"] = str(ex)
            return False

    def embed(self, data):
        """Raw image bytes -> (digest, embeddings [tokens, 3072] bf16 CPU, grid (1, gh, gw))."""
        dg = hashlib.sha256(data).digest()
        hit = self.cache.get(dg)
        if hit is not None:
            self.cache[dg] = self.cache.pop(dg)
            return (dg,) + hit
        h = self._health()
        if self.broken_at is not None and not self.retry_due():
            h["unavailable"] += 1
            raise VisionUnavailable(self.broken_msg())
        patches, grid = self.preprocess(Image.open(io.BytesIO(data)))
        try:
            e = self.encode(patches, grid)
        except VisionUnavailable:
            h["unavailable"] += 1
            raise
        except Exception as ex:
            if not self.cuda:
                raise
            h["cuda_errors"] += 1
            h["last_error"] = str(ex)
            if self.ondemand:
                self._give_back()
            else:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                if self.reclaim is not None:
                    try:
                        self.reclaim(self.need_bytes(patches.shape[0]))
                    except Exception:
                        pass
            try:
                e = self.encode(patches, grid)
                h["recovered"] += 1
            except Exception as ex2:
                h["broken"] = True
                h["broken_since"] = self.broken_at = time.time()
                h["last_error"] = str(ex2)
                h["unavailable"] += 1
                raise VisionUnavailable(f"Hy4 vision encode failed after recovery attempt: {ex2}") from ex2
        if self.broken_at is not None:
            h["recovered"] += 1
            self.broken_at = None
            h["broken"] = False
            h["broken_since"] = None
        h["encodes"] += 1
        e = e.cpu().contiguous()
        if self.cuda and not self.ondemand and e.shape[0] >= 1024:
            torch.cuda.empty_cache()
        self.cache[dg] = (e, grid)
        self.cache_bytes += e.numel() * 2
        while self.cache_bytes > self.cache_limit and len(self.cache) > 1:
            old = next(iter(self.cache))
            self.cache_bytes -= self.cache.pop(old)[0].numel() * 2
        return dg, e, grid

    # ------------------------------------------------------------------ prompt assembly
    def expand(self, ids, images):
        """Replaces each image_token_id (120120) with content-derived token IDs (>= IMG_TOKEN)
        matching HYV4's exact (rows, cols = gh//2, gw//2 + use_newline) 3D M-RoPE positions.
        Returns (ids, embeddings [rows, 3072] bf16 CPU or None, rope3 int32 [n, 3] or None, delta)."""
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
            pos += [(cur + i, cur + i, cur + i) for i in range(len(text))]
            cur += len(text)
            dg, e, (_, gh, gw) = self.embed(data)
            rows = gh // self.merge
            cols = gw // self.merge + (1 if self.use_newline else 0)
            n_img = rows * cols
            if e.shape[0] != n_img:
                raise RuntimeError(f"Hy4VisionEncoder: expected {n_img} tokens for grid {(gh, gw)}, got {e.shape[0]}")
            base = int.from_bytes(dg[:4], "little") & (IMG_TOKEN - 1)
            out += [IMG_TOKEN | ((base + j) & (IMG_TOKEN - 1)) for j in range(n_img)]
            pos += [(cur, cur + r, cur + c) for r in range(rows) for c in range(cols)]
            cur += max(rows, cols)
            embs.append(e)
            prev = p + 1
        text = ids[prev:]
        out += text
        pos += [(cur + i, cur + i, cur + i) for i in range(len(text))]
        cur += len(text)
        emb = torch.cat(embs, dim=0).contiguous()
        rope3 = np.asarray(pos, dtype=np.int32)
        return out, emb, rope3, cur - len(out)
