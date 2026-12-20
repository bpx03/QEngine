"""Muse Glimmer 1.5 vision encoder (ViT-G/14, 50 layers, INT4-affine/INT8-symmetric PTQ)
in plain PyTorch — no transformers dependency required.

Matches HuggingFace `MuseGlimmerVisionModel` + `MuseGlimmerImageProcessor` + `MuseGlimmerModel.get_image_features`
bit-for-bit (windowed + full attention, swapped-axis bilinear position interpolation, flipped +1 axial 2D RoPE,
channel-major 2x2 pixel shuffle, 2-layer GELU adapter, projection, and scaleless perception RMSNorm).

On-demand streaming (default on CUDA): quantized shard-4 weights (~1.65 GB) stay in pinned host memory
and stream 1 layer ahead to GPU during an encode -> 0 MB resident VRAM on text-only workloads.
"""
import contextlib
import hashlib
import io
import itertools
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

from qe_env import env_int, env_str

IMG_TOKEN = 1 << 30


def smart_resize(height: int, width: int, patch_size: int, max_tokens: int):
    """Exact MuseGlimmerImageProcessor smart_resize (patch_size = 14 * merge_size = 28)."""
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    cands = list(
        set(
            itertools.product(
                [math.floor(ideal_h), math.ceil(ideal_h)],
                [math.floor(ideal_w), math.ceil(ideal_w)],
            )
        )
    )
    cands = [(ph, pw) for ph, pw in cands if ph >= 1 and pw >= 1 and ph * pw <= max_tokens]
    if not cands:
        cands = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    ph, pw = min(cands, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * patch_size, pw * patch_size


def _dequant_int4_affine(packed: torch.Tensor, scale: torch.Tensor, wmin: torch.Tensor, dtype: torch.dtype):
    """Dequantize packed uint4 affine weights (group_size=32, low nibble = even col)."""
    n, half_k = packed.shape
    k = half_k * 2
    q_lo = (packed & 0x0F).to(torch.float32)
    q_hi = (packed >> 4).to(torch.float32)
    q = torch.stack((q_lo, q_hi), dim=-1).reshape(n, k // 32, 32)
    w = q * scale.float().unsqueeze(-1) + wmin.float().unsqueeze(-1)
    return w.reshape(n, k).to(dtype)


def _dequant_int8_sym(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype):
    """Dequantize int8 symmetric weights (group_size=32)."""
    n, k = weight.shape
    w = weight.float().reshape(n, k // 32, 32) * scale.float().unsqueeze(-1)
    return w.reshape(n, k).to(dtype)


def _interp_axis_bilinear_zeros(index: torch.Tensor, size: int, side: int):
    src = (index.to(torch.float32) + 0.5) * side / float(size) - 0.5
    fl = torch.floor(src)
    offs = torch.arange(0, 2, device=index.device)
    raw = fl.long()[:, None] + offs
    taps = raw.clamp(0, side - 1)
    dist = (src[:, None] - fl[:, None] - offs).abs()
    weights = (1.0 - dist).clamp(min=0.0) * ((raw >= 0) & (raw <= side - 1))
    return taps, weights


def _vision_window_index(gh: int, gw: int, vit_window: int, device):
    """Exact get_vision_window_index for a single frame (t=1, spatial_merge_size=1)."""
    idx = torch.arange(gh * gw, device=device).reshape(1, gh, gw)
    pad_h = vit_window - (gh % vit_window)
    pad_w = vit_window - (gw % vit_window)
    nh = (gh + pad_h) // vit_window
    nw = (gw + pad_w) // vit_window
    padded = F.pad(idx, (0, pad_w, 0, pad_h), "constant", -100)
    padded = padded.reshape(1, nh, vit_window, nw, vit_window)
    padded = padded.permute(0, 1, 3, 2, 4).reshape(1, nh * nw, vit_window, vit_window)
    seqlens = (padded != -100).sum(dim=(2, 3)).reshape(-1)
    flat = padded.reshape(-1)
    widx = flat[flat != -100]
    cu = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0), value=0)
    cu = torch.unique_consecutive(cu)
    return widx, cu


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class MuseGlimmerVisionEncoder:
    """Drop-in QEngine VisionEncoder implementation for Muse Glimmer 1.5."""

    ondemand = True
    reclaim = None
    reserve = None
    broken_at = None
    retry_s = 60.0
    act_bytes_per_patch = 28 * 1024

    def __init__(self, model_dir, device="cuda:0", max_pixels=4 * 1024 * 1024):
        from features.vision import VisionUnavailable  # noqa: F401 (shared exception class)

        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        v = cfg["vision_config"]
        tc = cfg["text_config"]
        self.cfg = cfg
        self.dev = torch.device(device)
        self.dt = torch.bfloat16

        self.patch = int(v["patch_size"])               # 14
        self.merge = int(v["merge_size"])               # 2
        self.tps = int(v["patch_temporal"])             # 2
        self.dim = int(v["hidden_size"])                # 1536
        self.heads = int(v["num_attention_heads"])      # 16
        self.hd = self.dim // self.heads                # 96
        self.depth = int(v["num_hidden_layers"])        # 50
        self.ln_eps = float(v.get("layer_norm_eps", 1e-5))
        self.rms_eps = float(tc.get("rms_norm_eps", 1e-5))
        self.side = int(v["pos_emb_height"])            # 32
        self.vit_window = self.side                     # (pos_emb_height * patch_size) // patch_size = 32
        self.layer_types = list(v["layer_types"])

        # Special tokens (from config.json + tokenizer.json)
        self.image_token = int(cfg["image_token_id"])   # 200092 (<|patch|>)
        tok_path = os.path.join(model_dir, "tokenizer.json")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
        self.vstart = tok.token_to_id("<|image_start|>")  # 200080
        self.vend = tok.token_to_id("<|image_end|>")      # 200081
        assert self.vstart is not None and self.vend is not None, "glimmer vision: missing <|image_start|>/<|image_end|>"

        pp = json.load(open(os.path.join(model_dir, "processor_config.json")))["image_processor"]
        self.mean = np.array(pp["image_mean"], np.float32)
        self.std = np.array(pp["image_std"], np.float32)
        self.rescale_factor = float(pp.get("rescale_factor", 1.0 / 255.0))
        cfg_max_toks = int(pp.get("max_image_tokens", 4096))
        pix_max_toks = max(1, int(max_pixels) // ((self.patch * self.merge) ** 2))
        self.max_image_tokens = min(cfg_max_toks, pix_max_toks)
        self.max_pixels = self.max_image_tokens * ((self.patch * self.merge) ** 2)

        rp = v.get("rope_parameters") or {}
        theta = float(rp.get("rope_theta", 10000.0))
        spatial_dim = self.hd // 2  # 48
        self.inv_freq_cpu = 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))

        # On-demand streaming mode (default True on CUDA -> 0 MB resident VRAM!)
        self.stream = self.dev.type == "cuda" and bool(env_int("QE_VISION_STREAM", 1))
        self.ondemand = self.stream and bool(env_int("QE_VISION_ONDEMAND", 1))
        self.retry_s = float(env_int("QE_VISION_RETRY_S", 60))

        # Load shard-4 vision weights into CPU/pinned host memory (keeping INT4/INT8 packed = ~1.65 GB)
        ip = os.path.join(model_dir, "model.safetensors.index.json")
        idx = json.load(open(ip))["weight_map"]
        vis_keys = [k for k in idx if k.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."))]

        small_host = {}
        layer_host = [{} for _ in range(self.depth)]

        for fname in sorted({idx[k] for k in vis_keys}):
            with safe_open(os.path.join(model_dir, fname), framework="pt") as st:
                for k in vis_keys:
                    if idx[k] != fname:
                        continue
                    t = st.get_tensor(k)
                    if k.startswith("model.vision_tower.layers."):
                        rest = k[len("model.vision_tower.layers."):]
                        dot = rest.index(".")
                        li = int(rest[:dot])
                        sub = rest[dot + 1:]
                        layer_host[li][sub] = t.pin_memory() if self.stream else t.to(self.dev)
                    else:
                        if t.dtype in (torch.float16, torch.float32, torch.bfloat16):
                            t = t.to(self.dt)
                        small_host[k] = t.pin_memory() if self.ondemand else t.to(self.dev)

        self.small_host = small_host
        self.layer_host = layer_host
        self.copy_stream = torch.cuda.Stream(self.dev) if self.stream else None
        self.cache = {}
        self.cache_bytes = 0
        self.cache_limit = env_int("QE_VISION_CACHE_MB", 2048) << 20
        self.gate = contextlib.nullcontext

        # Warm up torch CUDA kernels once before the engine plans its KV cache
        if self.dev.type == "cuda":
            self.encode(*self.preprocess(Image.new("RGB", (224, 224))))

    def need_bytes(self, n_patches: int) -> int:
        # 2 dequantized layer buffers (~144 MB) + small weights (~160 MB) + activations + margin
        wb = (320 << 20) if self.ondemand else (160 << 20)
        return int(wb + n_patches * self.act_bytes_per_patch + (128 << 20))

    # ------------------------------------------------------------------ preprocessing
    def preprocess(self, img: Image.Image):
        """PIL Image -> (patches [gh*gw, 1176] float32, grid (1, gh, gw))."""
        img = img.convert("RGB")
        target_h, target_w = smart_resize(
            img.height, img.width, self.patch * self.merge, self.max_image_tokens
        )
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        x = np.asarray(img, dtype=np.float32) * self.rescale_factor
        x = (x - self.mean) / self.std  # [H, W, 3]
        p = self.patch
        gh, gw = target_h // p, target_w // p
        # Layout matches HF MuseGlimmerImageProcessor.patchify: [gh, gw, t=2, c=3, p=14, p=14]
        x = x.reshape(gh, p, gw, p, 3).transpose(0, 2, 4, 1, 3)  # [gh, gw, 3, p, p]
        x = np.broadcast_to(x[:, :, None, :, :, :], (gh, gw, self.tps, 3, p, p))
        patches = np.ascontiguousarray(x.reshape(gh * gw, self.tps * 3 * p * p))
        return patches, (1, gh, gw)

    # ------------------------------------------------------------------ layer transfer & dequant
    def _copy_layer_to_dev(self, li: int):
        src = self.layer_host[li]
        if not self.stream:
            return src, None
        dst = {}
        with torch.cuda.stream(self.copy_stream):
            for k, t in src.items():
                dst[k] = t.to(self.dev, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(self.copy_stream)
        return dst, ev

    def _lin_q4(self, x: torch.Tensor, ld: dict, pfx: str) -> torch.Tensor:
        w = _dequant_int4_affine(
            ld[pfx + "weight_packed"], ld[pfx + "weight_scale"], ld[pfx + "weight_min"], self.dt
        )
        return F.linear(x, w, ld[pfx + "bias"])

    def _lin_q8(self, x: torch.Tensor, ld: dict, pfx: str) -> torch.Tensor:
        w = _dequant_int8_sym(ld[pfx + "weight"], ld[pfx + "weight_scale"], self.dt)
        return F.linear(x, w, ld[pfx + "bias"])

    # ------------------------------------------------------------------ forward
    def encode(self, patches: np.ndarray, grid):
        ctx = torch.cuda.device(self.dev) if self.dev.type == "cuda" else contextlib.nullcontext()
        if not self.ondemand:
            with ctx:
                return self._encode(patches, grid).cpu()
        if self.reserve is not None:
            self.reserve(self.need_bytes(patches.shape[0]))
        try:
            with ctx:
                out = self._encode(patches, grid).cpu()
            return out
        finally:
            self._dev_free()

    def _dev_free(self):
        if self.dev.type != "cuda":
            return
        with torch.cuda.device(self.dev):
            torch.cuda.current_stream(self.dev).synchronize()
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
            try:
                torch._C._cuda_clearCublasWorkspaces()
            except Exception:
                pass
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _encode(self, patches: np.ndarray, grid):
        _, gh, gw = grid
        n = gh * gw
        dev = self.dev
        dt = self.dt

        # Bring small weights to device (no-op if already on device)
        if self.ondemand:
            sm = {k: t.to(dev, non_blocking=True) for k, t in self.small_host.items()}
        else:
            sm = self.small_host

        # 1. Patch embedding + swapped-axis bilinear position embedding (align_corners=False, padding=zeros)
        pv = torch.from_numpy(patches).to(dev, dt)
        x = F.linear(pv, sm["model.vision_tower.patch_embedder.patch_embedding.weight"])
        del pv

        # Exact match to HF `get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]], ...)`:
        # heights = gw, widths = gh; within = 0..n-1 -> row = within // gh, col = within % gh
        within = torch.arange(n, device=dev)
        row = within // gh
        col = within % gh
        ht, hw_ = _interp_axis_bilinear_zeros(row, gw, self.side)
        wt, ww = _interp_axis_bilinear_zeros(col, gh, self.side)
        ind = (ht[:, :, None] * self.side + wt[:, None, :]).reshape(-1, 4)
        wgt = (hw_[:, :, None] * ww[:, None, :]).reshape(-1, 4)
        pos_tab = sm["model.vision_tower.patch_embedder.position_embedding_table.weight"]
        pe = pos_tab[ind[:, 0]].float() * wgt[:, 0, None]
        for j in range(1, 4):
            pe += pos_tab[ind[:, j]].float() * wgt[:, j, None]
        x = x + pe.to(dt)
        del pe, ind, wgt, row, col, within

        # 2. ln_pre + window permutation
        x = F.layer_norm(
            x, (self.dim,),
            sm["model.vision_tower.ln_pre.weight"],
            sm["model.vision_tower.ln_pre.bias"],
            self.ln_eps,
        )
        window_index, cu_window = _vision_window_index(gh, gw, self.vit_window, dev)
        x = x[window_index, :]

        # 3. Axial 2D RoPE (HF: position_ids = get_vision_position_ids(1, gh, gw).flip(-1) + 1)
        hpos, wpos = torch.meshgrid(
            torch.arange(gh, device=dev), torch.arange(gw, device=dev), indexing="ij"
        )
        pos_ids = torch.stack((wpos.reshape(-1), hpos.reshape(-1)), dim=-1) + 1  # flipped [w, h] + 1
        pos_ids = pos_ids[window_index, :]
        inv_freq = self.inv_freq_cpu.to(dev)
        freqs = pos_ids[..., None].float() * inv_freq  # [N, 2, 24]
        cos_f = torch.cat((freqs.cos().flatten(1), freqs.cos().flatten(1)), dim=-1).unsqueeze(1)  # [N, 1, 96]
        sin_f = torch.cat((freqs.sin().flatten(1), freqs.sin().flatten(1)), dim=-1).unsqueeze(1)  # [N, 1, 96]
        del hpos, wpos, pos_ids, freqs

        win_lens = (cu_window[1:] - cu_window[:-1]).tolist()
        cur_stream = torch.cuda.current_stream(dev) if self.stream else None

        # 4. 50 ViT blocks (streamed 1 layer ahead on copy_stream)
        nxt = self._copy_layer_to_dev(0)
        for i in range(self.depth):
            ld, ev = nxt
            if ev is not None:
                cur_stream.wait_event(ev)
                for t in ld.values():
                    t.record_stream(cur_stream)
            if i + 1 < self.depth:
                nxt = self._copy_layer_to_dev(i + 1)

            h = F.layer_norm(x, (self.dim,), ld["norm1.weight"], ld["norm1.bias"], self.ln_eps)
            q = self._lin_q4(h, ld, "attn.q_proj.").view(n, self.heads, self.hd)
            k = self._lin_q4(h, ld, "attn.k_proj.").view(n, self.heads, self.hd)
            v = self._lin_q8(h, ld, "attn.v_proj.").view(n, self.heads, self.hd)
            del h

            # RoPE in fp32 (matches apply_rotary_pos_emb_vision)
            qf, kf = q.float(), k.float()
            q = ((qf * cos_f) + (_rotate_half(qf) * sin_f)).to(dt)
            k = ((kf * cos_f) + (_rotate_half(kf) * sin_f)).to(dt)
            del qf, kf

            # [1, heads, N, hd]
            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)

            if self.layer_types[i] == "full_attention" or len(win_lens) == 1:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            else:
                qs = torch.split(q, win_lens, dim=2)
                ks = torch.split(k, win_lens, dim=2)
                vs = torch.split(v, win_lens, dim=2)
                a = torch.cat(
                    [F.scaled_dot_product_attention(qi, ki, vi, is_causal=False) for qi, ki, vi in zip(qs, ks, vs)],
                    dim=2,
                )
            a = a[0].transpose(0, 1).reshape(n, self.dim).contiguous()
            del q, k, v

            x = x + self._lin_q4(a, ld, "attn.proj.")
            del a

            h = F.layer_norm(x, (self.dim,), ld["norm2.weight"], ld["norm2.bias"], self.ln_eps)
            h = F.gelu(self._lin_q4(h, ld, "mlp.fc1."))
            x = x + self._lin_q8(h, ld, "mlp.fc2.")
            del h, ld

        # 5. Unwindow + ln_post + channel-major 2x2 pixel shuffle
        x = x[torch.argsort(window_index), :]
        x = F.layer_norm(
            x, (self.dim,),
            sm["model.vision_tower.ln_post.weight"],
            sm["model.vision_tower.ln_post.bias"],
            self.ln_eps,
        )
        m = self.merge
        perm = torch.arange(n, device=dev).view(gh // m, m, gw // m, m).permute(0, 2, 1, 3).reshape(-1)
        x = x[perm].view(-1, m * m, self.dim).permute(0, 2, 1).reshape(-1, self.dim * m * m)

        # 6. vision_adapter (2-layer GELU) + vision_projection + scaleless perception_emb_norm
        x = F.gelu(F.linear(x, sm["model.vision_adapter.fc1.weight"]))
        x = F.gelu(F.linear(x, sm["model.vision_adapter.fc2.weight"]))
        x = F.linear(x, sm["model.vision_projection.weight"])
        xf = x.float()
        x = (xf * torch.pow(xf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps, -0.5)).to(torch.bfloat16)
        return x.contiguous()

    # ------------------------------------------------------------------ caching & health (QEngine interface)
    def _health(self):
        h = self.__dict__.get("health")
        if h is None:
            h = self.__dict__["health"] = {
                "encodes": 0, "cuda_errors": 0, "recovered": 0, "unavailable": 0,
                "broken": False, "broken_since": None, "last_error": None,
            }
        return h

    def retry_due(self):
        return self.broken_at is not None and time.time() - self.broken_at >= self.retry_s

    def broken_msg(self):
        h = self._health()
        return (f"the vision encoder is unavailable on this server after a device error ({h['last_error']}); "
                f"retried at most every {self.retry_s:.0f} s")

    def encode_safe(self, patches, grid):
        from features.vision import VisionUnavailable, cuda_failure
        h = self._health()
        if self.broken_at is not None and not self.retry_due():
            h["unavailable"] += 1
            raise VisionUnavailable(self.broken_msg())
        try:
            with self.gate():
                e = self.encode(patches, grid)
            h["encodes"] += 1
            if self.broken_at is not None:
                self.broken_at = None
                h["broken"], h["broken_since"] = False, None
                h["recovered"] += 1
            return e
        except Exception as ex:
            if not cuda_failure(ex):
                raise
            self._dev_free()
            h["cuda_errors"] += 1
            h["last_error"] = str(ex).splitlines()[0][:300]
            if self.reclaim is not None:
                try:
                    with self.gate():
                        self.reclaim(self.need_bytes(patches.shape[0]))
                    with self.gate():
                        e = self.encode(patches, grid)
                    h["recovered"] += 1
                    h["encodes"] += 1
                    self.broken_at = None
                    h["broken"], h["broken_since"] = False, None
                    return e
                except Exception as ex2:
                    if not cuda_failure(ex2):
                        raise
                    self._dev_free()
                    ex = ex2
            self.broken_at = time.time()
            h["broken"] = True
            h["broken_since"] = h["broken_since"] or self.broken_at
            h["unavailable"] += 1
            h["last_error"] = str(ex).splitlines()[0][:300]
            print(f"vision: Muse Glimmer encoder error: {h['last_error']}\n"
                  + "".join(traceback.format_exception(ex, limit=-4)).rstrip(), flush=True)
            raise VisionUnavailable(self.broken_msg()) from ex

    def selftest(self):
        from features.vision import VisionUnavailable
        try:
            self.encode_safe(*self.preprocess(Image.new("RGB", (64, 64), (127, 0, 0))))
            return True
        except VisionUnavailable:
            return False

    def embed(self, data: bytes):
        """Raw image bytes -> (digest, embeddings [tokens, 6656] bf16 CPU, grid (1, gh, gw))."""
        dg = hashlib.sha256(data).digest()
        hit = self.cache.get(dg)
        if hit is not None:
            self.cache[dg] = self.cache.pop(dg)
            return (dg,) + hit
        patches, grid = self.preprocess(Image.open(io.BytesIO(data)))
        e = self.encode_safe(patches, grid)
        self.cache[dg] = (e, grid)
        self.cache_bytes += e.numel() * 2
        while self.cache_bytes > self.cache_limit and len(self.cache) > 1:
            old = next(iter(self.cache))
            self.cache_bytes -= self.cache.pop(old)[0].numel() * 2
        return dg, e, grid

    def expand(self, ids, images):
        """Replace each `<|patch|>` token with `<|image_start|>` + N content-derived image tokens + `<|image_end|>`.
        Returns (ids, embeddings [rows, 6656] bf16 CPU or None, rope3 zeros int32 [n, 3] or None, delta=0)."""
        pads = [i for i, t in enumerate(ids) if t == self.image_token]
        if len(pads) != len(images):
            raise ValueError(f"{len(images)} images but {len(pads)} image placeholders")
        if not images:
            return ids, None, None, 0
        out, embs = [], []
        prev = 0
        for p, data in zip(pads, images):
            out += ids[prev:p]
            dg, e, (t, gh, gw) = self.embed(data)
            n_tok = e.shape[0]
            base = int.from_bytes(dg[:4], "little") & (IMG_TOKEN - 1)
            out.append(self.vstart)
            out += [IMG_TOKEN | ((base + j) & (IMG_TOKEN - 1)) for j in range(n_tok)]
            out.append(self.vend)
            embs.append(e)
            prev = p + 1
        out += ids[prev:]
        emb = torch.cat(embs, dim=0).contiguous()
        rope3 = np.zeros((len(out), 3), dtype=np.int32)
        return out, emb, rope3, 0
