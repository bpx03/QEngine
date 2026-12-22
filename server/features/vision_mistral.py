"""[m5-vision] Mistral 5 Nano image input: the vendor's preprocessing, the image rows of the prompt and the Pixtral-form
encoder (30 blocks of 2048, 2D RoPE, 2x2 merger, adapter to 3072) in PyTorch. "Vision".

Built on features/vision.py (VisionEncoder): the same embed() cache by content, device-failure recovery (503), gate and
selftest. What differs: Pixtral's preprocessing and math, no M-RoPE, and memory.

Memory rule (user): nothing on a card unless a request carries an image. The constructor reads params.json only: no
weights, no CUDA. The first image loads the 3.34 GB of weights into pinned host RAM. Every encode on a card borrows
device memory first (self.borrow: free pages of the engine's pool, qe_vram_lend), streams the weights block by block, then
gives all of it back (empty_cache, self.release: the pages go back to the pool). If the engine has no room, borrow()
returns False and the encode waits for free pages, like any request without room, until QE_VISION_WAIT_S (then 503).
Borrow and release run outside the driver gate: the engine lends on its worker, whose steps wait for the gate.

On a CPU device (tests) the same math runs in fp32 with the weights in place."""
import json
import math
import os
import time

import numpy as np

# a small cuBLAS workspace (8 x 16 KiB, set before torch starts cuBLAS): the default keeps 8 MiB more on the encoder's card for the whole process;
# time per image unchanged (1024x768: 0.310 s against 0.313). What the first image leaves there for good: the cuBLAS handle (8 MiB) and the kernels
# that load on their first use (68 MiB; lazy loading, EAGER would take 230 MiB)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
import torch  # noqa: E402
import torch.nn.functional as F

from features.vision import IMG_TOKEN, VisionEncoder, VisionUnavailable, content_ids
from qe_env import env_int

PATCH, MERGE, MAX_SIDE = 14, 2, 1540
MEAN = np.asarray((0.48145466, 0.4578275, 0.40821073), np.float32)
STD = np.asarray((0.26862954, 0.26130258, 0.27577711), np.float32)
EPS = 1e-5
CH = 1024  # rows per chunk: everything but the fp32 residual and K / V goes through chunks of this many patches
PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")


def grid_of(w, h, max_side=MAX_SIDE, cell=PATCH * MERGE):
    """(cols, rows) of image rows for a w x h image: the long side down to max_side, each side up to cells of 28"""
    r = max(w / max_side, h / max_side)
    if r > 1:
        w, h = max(round(w / r), 1), max(round(h / r), 1)
    return (w - 1) // cell + 1, (h - 1) // cell + 1


def has_vision(model_dir):
    try:
        return bool(json.load(open(os.path.join(model_dir, "params.json"))).get("vision_encoder"))
    except (OSError, ValueError):
        return False


class MistralVision(VisionEncoder):
    ondemand = True  # (the server wires reserve = its lending hook)

    def __init__(self, model_dir, device="cuda:0", max_pixels=4 * 1024 * 1024, res32=None, tok_ids=None):
        cfg = json.load(open(os.path.join(model_dir, "params.json")))["vision_encoder"]
        self.model_dir, self.cfg = model_dir, cfg
        self.dim, self.heads, self.depth = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"]
        self.ffn, self.out_dim = cfg["intermediate_size"], None
        assert cfg["patch_size"] == PATCH and cfg["spatial_merge_size"] == MERGE, cfg
        self.patch, self.merge = PATCH, MERGE
        self.image_token = cfg["image_token_id"]
        self.img_break, self.img_end = cfg["image_break_token_id"], cfg["image_end_token_id"]
        # the vendor's limit is the long side (1540); --max-image-pixels lowers it to a square of that many pixels
        self.max_side = min(cfg["max_image_size"], int(math.isqrt(max(int(max_pixels), (PATCH * MERGE) ** 2))))
        self.theta = cfg["rope_theta"]
        self.gelu_tanh = bool(cfg.get("projector_gelu_tanh_approximate", False))
        self.dev = torch.device(device)
        self.cuda = self.dev.type == "cuda"
        # BF16 GEMMs on the card, the residual, norms and softmax in fp32 (measured 2026-12-20, mistral5.md "Vision, GPU step"): rows of this encoder
        # amplify any rounding over its 30 blocks, so BF16 rows differ from an fp32 run, and the vendor's own BF16 run differs as much (worst image
        # row 0.32 against 0.38 here); the answers are the same. 4.5x faster than fp32 at 1540x1540. QE_VISION_DTYPE=fp32: rows as the fp32 reference
        self.dt = torch.float32 if not self.cuda or os.environ.get("QE_VISION_DTYPE", "bf16") == "fp32" else torch.bfloat16
        self.res32 = True
        self.reserve = None   # callable(bytes): the shared lending hook (server); called once per encode
        self.borrow = None    # callable(bytes) -> bool: the engine lent the room (Mistral pool); False: no free pages yet
        self.release = None   # callable(): the encode is done, the engine may take its pages back
        self.room = None      # bytes: the most the card can ever give (most_room, small cards); a larger need is refused at once
        self.wait_s = float(env_int("QE_VISION_WAIT_S", 600))
        self.retry_s = float(env_int("QE_VISION_RETRY_S", 60))
        self.whost = None     # name -> tensor: pinned host BF16 (cuda) or fp32 in place (cpu); loaded on the first image
        self.w = None
        self.cache, self.cache_bytes = {}, 0
        self.cache_limit = env_int("QE_VISION_CACHE_MB", 2048) << 20
        self.copy_stream = None
        self.enc_stream = None  # the encoder's own stream (cuda)
        self.keep = None  # dict: the residual after block 0 (l0) and the encoder output (enc), fp32 (tests, GPU bring-up)
        import contextlib
        self.gate = contextlib.nullcontext

    # ------------------------------------------------------------------ weights (host, first image)
    def _load_host(self):
        if self.whost is not None:
            return
        from safetensors import safe_open
        t0 = time.time()
        idx = json.load(open(os.path.join(self.model_dir, "consolidated.safetensors.index.json")))["weight_map"]
        names = [k for k in idx if k.startswith(PREFIXES)]
        w = {}
        for f in sorted({idx[k] for k in names}):
            with safe_open(os.path.join(self.model_dir, f), "pt") as st:
                for k in names:
                    if idx[k] == f:
                        t = st.get_tensor(k).to(self.dt)
                        w[k] = t.pin_memory() if self.cuda else t
        w["vision_encoder.patch_conv.weight"] = w["vision_encoder.patch_conv.weight"].reshape(self.dim, -1)
        self.out_dim = w["vision_language_adapter.w_out.weight"].shape[0]
        self.whost = w
        print(f"vision: {len(w)} encoder tensors in {'pinned host' if self.cuda else 'host'} memory, "
              f"{sum(t.numel() * t.element_size() for t in w.values()) / 1e9:.2f} GB, {time.time() - t0:.1f} s", flush=True)

    def _block(self, i):
        p = f"vision_encoder.transformer.layers.{i}."
        return {k[len(p):]: t for k, t in self.whost.items() if k.startswith(p)}

    # ------------------------------------------------------------------ device memory (on demand)
    def need_bytes(self, n):
        """device bytes of an encode of n patches, fp32: the small weights and two block buffers, the residual and K / V of
        all patches (24 KiB each), row chunks, attention and cuBLAS workspaces (256 MiB). Measured peak of torch's pool:
        606 / 822 / 1,050 MiB at 256 / 4,144 / 12,100 patches; this gives 807 / 898 / 1,084"""
        if self.whost is None:
            rest, blk = 2 * 67_428_352, 2 * 109_060_096
        else:
            rest = sum(t.numel() * 4 for k, t in self.whost.items() if not k.startswith("vision_encoder.transformer."))
            blk = sum(t.numel() * 4 for t in self._block(0).values())
        if self.dt == torch.bfloat16:  # (half the weights and K / V; measured peak 612 MiB at 12,100 patches)
            return int(rest // 2 + blk + n * 16 * 1024 + (256 << 20))
        return int(rest + 2 * blk + n * 24 * 1024 + (256 << 20))

    def most_bytes(self):
        """need_bytes of the largest image that --max-image-pixels lets through"""
        return self.need_bytes((((self.max_side - 1) // (PATCH * MERGE) + 1) * MERGE) ** 2)

    # what the encoder's card loses after the pool was made, beside the 192 MiB that state.cuh adds: the first image leaves torch's and cuBLAS's modules
    # there (76 MiB), graphs of further step widths and chunk sizes. Too little of it refused the largest image on 4 x 16 GB (issue #190)
    LATER = 160 << 20

    def room_bytes(self):
        """M5_VISION_ROOM: what the card has to keep free when the pool is made, so that most_bytes() are still there later"""
        return self.most_bytes() + self.LATER

    def most_room(self):
        """after the warm-up, while the whole pool is free: how much of most_bytes() the engine can lend. None: all of it"""
        most = self.most_bytes()
        for k in range(20, 0, -1):
            ok = self.borrow(most * k // 20)
            self.release()
            if ok:
                return None if k == 20 else most * k // 20
        return 0

    def _borrow(self, nbytes):
        """room on the card before an encode: the engine's pool lends free pages; none free -> wait like a request
        without room (other requests go on), then VisionUnavailable (503)"""
        if self.borrow is None:
            if self.reserve is not None:
                self.reserve(nbytes)
            return
        if self.room is not None and nbytes > self.room:
            raise VisionUnavailable(f"this image needs {nbytes / 2**20:.0f} MiB on the encoder's card, at most {self.room / 2**20:.0f} MiB can be "
                                    "free there: a smaller image (--max-image-pixels), or free VRAM on that card")
        t0, delay = time.time(), 0.02
        while not self.borrow(nbytes):
            if time.time() - t0 > self.wait_s:
                raise VisionUnavailable(f"no free pages for the image encoder ({nbytes / 2**20:.0f} MiB) after "
                                        f"{self.wait_s:.0f} s")
            time.sleep(delay)
            delay = min(delay * 2, 0.5)

    def _dev_alloc(self):
        rest = {k: t for k, t in self.whost.items() if not k.startswith("vision_encoder.transformer.")}
        self.w = {k: t.to(self.dev, non_blocking=True) for k, t in rest.items()}
        b0 = self._block(0)
        self.wbuf = [{k: torch.empty_like(t, device=self.dev) for k, t in b0.items()} for _ in range(2)]
        self.wfree = [None, None]
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(self.dev)

    def _dev_drop(self):
        """the encode's device memory back to the driver (under the gate: empty_cache synchronizes the card)"""
        for st in (self.enc_stream, self.copy_stream):
            try:
                if st is not None:
                    st.synchronize()
            except Exception:
                pass
        self.w, self.wbuf, self.wfree = None, None, [None, None]
        try:
            torch._C._cuda_clearCublasWorkspaces()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def _give_back(self):
        """device memory to the driver, then the engine's pages back (release runs on the engine's worker: never under the
        gate, which the worker's steps wait for)"""
        with self.gate():
            self._dev_drop()
        if self.release is not None:
            self.release()

    def _release(self):
        """after a device failure (VisionEncoder.encode_safe): the encode's device memory back"""
        if self.cuda:
            self._give_back()

    def _encode_dev(self, patches, grid):
        """(VisionEncoder.encode_safe's call: no gate around it here, encode() takes it for the launches only)"""
        return self.encode(patches, grid)

    def encode(self, patches, grid):
        """one encode on the card. The room is borrowed first, outside the driver gate (the engine lends on its worker,
        between its steps). The gate covers the launches only (lazy module loads never meet an engine step); the wait for
        the result runs outside it, so the engine's steps go on beside the encoder. Own stream (non-blocking): no implicit
        order with the engine's streams. Afterwards all device memory goes back, and then the pages (_give_back)."""
        self._load_host()
        if not self.cuda:
            self.w = self.whost
            return self._encode(patches, grid)
        self._borrow(self.need_bytes(patches.shape[0]))
        err = e = None
        try:
            e = self._run_dev(patches, grid)
        except Exception as ex:
            err = ex
            import traceback
            traceback.clear_frames(ex.__traceback__)  # (its frames hold device tensors: freed before empty_cache)
        self._give_back()
        if err is not None:
            raise err
        return e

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
            return out.cpu()

    # ------------------------------------------------------------------ preprocessing
    def preprocess(self, img):
        """PIL image -> (patches float32 [n, 3*14*14] row-major over the patch grid, (rows, cols) of patches)"""
        from PIL import Image
        if img.mode != "RGB":
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, "WHITE")
            bg.paste(rgba, (0, 0), rgba)
            img = bg.convert("RGB")
        gw, gh = grid_of(*img.size, max_side=self.max_side)
        W, H = gw * PATCH * MERGE, gh * PATCH * MERGE
        a = np.asarray(img, dtype=np.float32)
        try:
            import cv2
            a = cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)
        except ImportError:  # (the vendor resizes with OpenCV; PIL filters when scaling down: close, not equal)
            a = np.stack([np.asarray(Image.fromarray(a[..., c], "F").resize((W, H), Image.BICUBIC)) for c in range(3)], -1)
        a = (a / np.float32(255.0) - MEAN) / STD  # [H, W, 3]
        ph, pw = H // PATCH, W // PATCH
        x = a.reshape(ph, PATCH, pw, PATCH, 3).transpose(0, 2, 4, 1, 3)  # [ph, pw, c, kh, kw]
        return np.ascontiguousarray(x.reshape(ph * pw, 3 * PATCH * PATCH)), (ph, pw)

    # ------------------------------------------------------------------ encoder

    @staticmethod
    def _rms(x, g):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + EPS) * g.float())

    @torch.no_grad()
    def _encode(self, patches, grid):
        ph, pw = grid
        D, nh, dt = self.dim, self.heads, self.dt
        hd = D // nh
        n = patches.shape[0]
        w = self.w
        x = torch.from_numpy(patches).to(self.dev, dt) @ w["vision_encoder.patch_conv.weight"].t()
        x = self._rms(x, w["vision_encoder.ln_pre.weight"])  # fp32 residual [n, D]
        k_ = torch.arange(n, device=self.dev)
        f = self.theta ** (-torch.arange(0, hd, 2, dtype=torch.float64, device=self.dev) / hd)
        ang = torch.cat([(k_ // pw)[:, None].double() * f[0::2], (k_ % pw)[:, None].double() * f[1::2]], -1)
        cos, sin = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]  # [n, 1, hd / 2]

        def rope(t, s):
            t = t.float().view(t.shape[0], nh, hd)
            a, b = t[..., 0::2], t[..., 1::2]
            c, si = cos[s:s + t.shape[0]], sin[s:s + t.shape[0]]
            return torch.stack([a * c - b * si, a * si + b * c], -1).reshape(t.shape[0], nh, hd).to(dt)

        cur = torch.cuda.current_stream(self.dev) if self.cuda else None

        def fetch(i):  # block i -> device buffer i % 2 on the copy stream
            if not self.cuda:
                return self._block(i), None
            buf = self.wbuf[i % 2]
            with torch.cuda.stream(self.copy_stream):
                if self.wfree[i % 2] is not None:
                    self.copy_stream.wait_event(self.wfree[i % 2])
                for k, t in self._block(i).items():
                    buf[k].copy_(t, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
            return buf, ev

        kk = torch.empty(n, nh, hd, device=self.dev, dtype=dt)
        vv = torch.empty(n, nh, hd, device=self.dev, dtype=dt)
        nxt = fetch(0)
        for i in range(self.depth):
            b, ev = nxt
            if ev is not None:
                cur.wait_event(ev)
            if i + 1 < self.depth:
                nxt = fetch(i + 1)
            for s in range(0, n, CH):  # K, V of all patches
                h = self._rms(x[s:s + CH], b["attention_norm.weight"]).to(dt)
                kk[s:s + CH] = rope(h @ b["attention.wk.weight"].t(), s)
                vv[s:s + CH] = (h @ b["attention.wv.weight"].t()).view(-1, nh, hd)
            kt, vt = kk.transpose(0, 1)[None], vv.transpose(0, 1)[None]
            for s in range(0, n, CH):  # queries in chunks: attention, output projection, FFN
                h = self._rms(x[s:s + CH], b["attention_norm.weight"]).to(dt)
                q = rope(h @ b["attention.wq.weight"].t(), s).transpose(0, 1)[None]
                a = F.scaled_dot_product_attention(q, kt, vt)[0].transpose(0, 1).reshape(-1, D)
                x[s:s + CH] += (a @ b["attention.wo.weight"].t()).float()
                h = self._rms(x[s:s + CH], b["ffn_norm.weight"]).to(dt)
                g = F.silu(h @ b["feed_forward.w1.weight"].t()) * (h @ b["feed_forward.w3.weight"].t())
                x[s:s + CH] += (g @ b["feed_forward.w2.weight"].t()).float()
            if self.keep is not None and i == 0:
                self.keep["l0"] = x.float().cpu().clone()
            if self.cuda:
                self.wfree[i % 2] = torch.cuda.Event()
                self.wfree[i % 2].record(cur)
        del kk, vv
        if self.keep is not None:
            self.keep["enc"] = x.float().cpu().clone()  # (the residual reaches ~7e4: fp32, never fp16)
        m = self.merge
        rows = (ph // m) * (pw // m)
        out = torch.empty(rows, w["vision_language_adapter.w_out.weight"].shape[0], device=self.dev, dtype=dt)
        g4 = x.view(ph // m, m, pw // m, m, D)
        for r0 in range(0, ph // m, max(1, CH // (pw // m * m * m))):  # merged rows in chunks
            r1 = min(ph // m, r0 + max(1, CH // (pw // m * m * m)))
            t = self._rms(g4[r0:r1], w["pre_mm_projector_norm.weight"])  # [r, m, c, m, D]
            t = t.permute(0, 2, 4, 1, 3).reshape(-1, D * m * m).to(dt)  # element d * 4 + a * 2 + b
            t = t @ w["patch_merger.merging_layer.weight"].t()
            t = F.gelu(t @ w["vision_language_adapter.w_in.weight"].t(), approximate="tanh" if self.gelu_tanh else "none")
            out[r0 * (pw // m):r1 * (pw // m)] = t @ w["vision_language_adapter.w_out.weight"].t()
        return out.to(torch.bfloat16) if self.cuda else out   # (the engine's image table is bf16)

    # ------------------------------------------------------------------ prompt assembly
    def layout(self, grid):
        """the prompt ids of one image's rows, before the content ids: (rows, cols) of image rows"""
        rh, rw = grid[0] // self.merge, grid[1] // self.merge
        t = ([self.image_token] * rw + [self.img_break]) * rh
        t[-1] = self.img_end
        return t

    def expand(self, ids, images):
        """each [IMG] placeholder (one per image, written by formats/mistral.py) -> the image's rows: content-derived ids
        (>= IMG_TOKEN) at the [IMG] positions, [IMG_BREAK] after each row, [IMG_END] last. No positions of their own
        (the model has no RoPE). Returns (ids, embeddings [image rows, 3072] or None, None, 0)."""
        pads = [i for i, t in enumerate(ids) if t == self.image_token]
        if len(pads) != len(images):
            raise ValueError(f"{len(images)} images but {len(pads)} image placeholders")
        if not images:
            return ids, None, None, 0
        out, embs, prev = [], [], 0
        for p, data in zip(pads, images):
            out += ids[prev:p]
            dg, e, grid = self.embed(data)
            lay = self.layout(grid)
            cid = content_ids(dg, lay.count(self.image_token))
            j = 0
            for t in lay:
                if t == self.image_token:
                    out.append(cid[j])
                    j += 1
                else:
                    out.append(t)
            if j != e.shape[0]:
                raise ValueError(f"image rows {e.shape[0]} but {j} [IMG] positions")
            embs.append(e)
            prev = p + 1
        out += ids[prev:]
        return out, torch.cat(embs).contiguous(), None, 0

