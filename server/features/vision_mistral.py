"""[m5-vision] Mistral 5 Nano image input: the vendor's preprocessing, the image rows of the prompt and the Pixtral-form
encoder (30 blocks of 2048, 2D RoPE, 2x2 merger, adapter to 3072) in PyTorch. "Vision".

Built on features/vision.py (VisionEncoder): the same device-failure recovery (503), gate and selftest. What differs: Pixtral's
preprocessing and math, no M-RoPE, and memory; the images of a conversation are kept by features/image_store.py.

Memory rule (user): nothing on a card unless a request carries an image; for some minutes after one, blocks of the weights may stay in memory that
nobody else wants (_keep). The constructor reads params.json only: no
weights, no CUDA. The 3.34 GB of weights are read into pinned host RAM once the server is up (preload), else with the first
image. Every encode takes device memory that lies free beside the engine's pool, else it borrows free pages of the pool first
(self.borrow, qe_vram_lend); it streams the weights block by block, then gives all of it back (empty_cache, self.release). If the engine
has no room, borrow() returns False and the encode waits for free pages, like any request without room, until QE_VISION_WAIT_S
(then 503). Borrow and release run outside the driver gate: the engine lends on its worker, whose steps wait for the gate.

One pass of the weights encodes all images that wait, those of other requests too (encode_pass): with small images the way of the
weights to the card is what takes the time. Every image is computed on its own, its rows do not depend on the others.

On a CPU device (tests) the same math runs in fp32 with the weights in place."""
import array
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import threading
import time

import numpy as np

# a small cuBLAS workspace (8 x 16 KiB, set before torch starts cuBLAS): the default keeps 8 MiB more on the encoder's card for the whole process;
# time per image unchanged (1024x768: 0.310 s against 0.313). What the first image leaves there for good: the cuBLAS handle (8 MiB) and the kernels
# that load on their first use (68 MiB; lazy loading, EAGER would take 230 MiB)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
import torch  # noqa: E402
from PIL import Image

from features import vision_mistral_pass as vpass
from features.image_files import as_seen, open_image
from features.image_names import Names, places, prompt_ids
from features.image_store import Image as Kept, ImageStore
from features.vision_mistral_load import Loader, NoPin
from features.vision import IMG_TOKEN, VisionEncoder, VisionUnavailable, cuda_failure, load_image_bytes
from qe_env import env_int

PATCH, MERGE, MAX_SIDE = 14, 2, 1540
MEAN = np.asarray((0.48145466, 0.4578275, 0.40821073), np.float32)
STD = np.asarray((0.26862954, 0.26130258, 0.27577711), np.float32)
PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
BLOCKS = "vision_encoder.transformer.layers."
READERS, DECODERS = 4, 4  # threads that read the weights, that decode images
DTYPE = "fp16"  # of the products on a card
HOST_SPARE = 8 << 30  # host memory that stays free when the weights are read before any image came
CARD_SPARE = 512 << 20  # of a card that stays free beside a pass that borrows nothing, for the time it takes (graphs of the engine, the desktop)
FULL = 4096  # patches from which a pass takes longer than the way of the weights: no reason to wait for more images
SPREAD = 2500, 5000, 9000  # patches of a pass from which two cards help, and three, and all of them with pages borrowed on each (0.25 s). Below, the way
# of the weights to a card takes longest: one image in ms on 1 / 2 / 3 cards: 1,104 patches 137 / 153 / 177, 4,144 292 / 208 / 225, 12,100 1,066 / 627 / 563
KEEP_FREE = 768 << 20  # bytes that lie free on a card beside weights that stay there: what the engine leaves beside its pool (state.cuh, pool_spare); keep_free() with the user's own margin
BIG = 16_000_000  # pixels: larger files are decoded one at a time (12 bytes a pixel while they are resized)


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


def free_host():
    """MemAvailable in bytes; None where the system does not say"""
    try:
        with open("/proc/meminfo") as f:
            return next(int(x.split()[1]) << 10 for x in f if x.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return None


class Work:
    """An image on its way to its rows. done is set with rows or with error"""
    __slots__ = ("dg", "patches", "grid", "error", "done", "image")

    def __init__(self, dg):
        self.dg, self.patches, self.grid, self.error, self.image, self.done = dg, None, None, None, None, threading.Event()


class NoRows:
    """In place of the rows of a prompt that is too long anyway: the route refuses it, nothing was encoded"""

    def __init__(self, n, width):
        self.shape = n, width


def keep_free(c):
    """Bytes that lie free on a card beside weights that stay there: more than KEEP_FREE if the user keeps more beside the pool (QE_RESERVE_GB: GB per card, the last value for
    the rest, as the engine reads it: a comma at the end adds no card)"""
    s = os.environ.get("QE_RESERVE_GB", "").removesuffix(",").split(",")
    try:
        return max(KEEP_FREE, int(float(s[min(c.dev.index or 0, len(s) - 1)]) * 1e9))
    except ValueError:
        return KEEP_FREE


class MistralVision(VisionEncoder):
    ondemand = True  # (the server wires reserve = its lending hook)
    parallel = True  # requests may prepare their images side by side: no lock around expand (Generator.prompt)
    too_long = staticmethod(lambda ids: None)  # the server sets Generator.too_long
    busy = staticmethod(lambda: 0)  # the engine has work: 1 prompts, 2 replies that are being written
    stand = staticmethod(lambda: False)  # somebody waits behind a start or a prompt that the scheduler works on
    tight = False  # the memory beside the pool was not enough once: every pass borrows from now on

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
        # fp16 products on the card, the residual, norms and softmax in fp32 [m5-img-fp16]: this encoder amplifies any rounding over its 30 blocks, and
        # fp16 has three bits more than the vendor's bf16 at the same rate: 4 / 3 / 15 rows of three test images below cosine 0.999 against fp32, bf16
        # 20 / 23 / 127. An image whose rows are not finite is computed again in bf16. QE_VISION_DTYPE: bf16 (bits as before), fp32 (4.5x slower)
        want = (os.environ.get("QE_VISION_DTYPE") or DTYPE).strip().lower()
        if want not in ("fp16", "bf16", "fp32"):
            print(f"[env] warning: QE_VISION_DTYPE={want!r} is not fp16, bf16 or fp32, using {DTYPE}", flush=True)
            want = DTYPE
        self.dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[want] if self.cuda else torch.float32
        self.res32 = True
        self.reserve = None   # callable(bytes): the shared lending hook (server); called once per encode
        self.borrow = None    # callable(bytes) -> bool: the engine lent the room (Mistral pool); False: no free pages yet
        self.release = None   # callable(): the encode is done, the engine may take its pages back
        self.room = None      # bytes: the most the card can ever give (most_room, small cards); a larger need is refused at once
        self.wait_s = float(env_int("QE_VISION_WAIT_S", 600))
        self.retry_s = float(env_int("QE_VISION_RETRY_S", 60))
        self.whost = None     # name -> tensor: pinned host BF16 (cuda) or fp32 in place (cpu)
        self.blob = None      # cuda: block -> [(values in front of it, pinned memory)], one behind the other; the tensors of whost lie in it; -1: the small rest
        self.loader = None    # the weights on their way (preload, _load_host)
        self.load_mu = threading.Lock()
        self.store = ImageStore(env_int("QE_VISION_CACHE_MB", 2048) << 20)
        self.names = Names(lambda s: load_image_bytes(s))
        self.mu, self.turn = threading.Lock(), threading.Lock()  # of coming / waiting; of the card: one pass at a time
        self.coming, self.waiting = {}, []  # digest -> Work of every image without rows yet; those that are decoded and wait for a pass
        self.pool, self.big = None, threading.Lock()
        self.lent = True  # the pass that runs, or the last one, borrowed pages of the pool
        self.last, self.line = {}, threading.local()  # seconds of the parts of the latest pass; for the log line of the request of this thread
        self.keep_s = 0  # seconds that weights stay on the cards after an image (serve)
        self.used, self.watcher = 0.0, None  # the end of the last pass; the thread that takes them away
        self.shown = {}  # card -> it drives a display
        self.alone = 0.0  # until then only the encoder's own card is used: a pass on several has failed
        self.cards = [vpass.Card(self.dev)]
        self.more = []  # the engine's other cards (serve)
        self.borrow_on = None  # callable(card, bytes) -> bytes free then: pages lent on another card, -1: on every one (an older library: 0)
        self.keep = None  # dict: the residual after block 0 (l0) and the encoder output (enc), fp32 (tests, GPU bring-up)
        self.gate = contextlib.nullcontext

    # ------------------------------------------------------------------ weights (host)
    def preload(self, quiet=lambda: True):
        """Reads the weights in the background, so that the first image does not wait for the disk: a step of some ms at a time, and only while nobody asks for anything
        (quiet; Generator.quiet). An image that comes meanwhile reads the rest itself, at full speed. Without room to spare: with the first image, as before"""
        def run():
            t0, busy = time.time(), 0.0
            try:
                while True:
                    if not quiet():
                        time.sleep(0.1)
                        continue
                    if not self.load_mu.acquire(blocking=False):
                        return  # (an image reads them)
                    try:
                        if self.whost is not None:
                            return
                        left = self._loader().left
                        if left:
                            free = free_host()
                            if free is not None and free < left + HOST_SPARE:
                                print(f"vision: {free / 1e9:.1f} GB of host memory free: the encoder's weights are read with the first image", flush=True)
                                self._drop()
                                return
                        t = time.time()
                        if not self.loader.step():
                            self._loaded()
                            print(f"vision: read behind the start in {busy:.1f} s of work, {time.time() - t0:.0f} s after it, while nobody asked for anything", flush=True)
                            return
                        busy += time.time() - t
                    finally:
                        self.load_mu.release()
            except Exception as ex:  # (the first image tries again and says why it cannot)
                with self.load_mu:  # (an image that waited may have the loader by now and go on with it)
                    self._drop()
                print(f"vision: the encoder's weights could not be read ahead ({ex!r}); the first image tries again", flush=True)
        if not self.cuda or self.dt == torch.float32:
            return
        try:  # (what takes long at once is done here, before the server says that it is ready)
            with self.load_mu:
                if not self._loader().fits:
                    return
        except Exception as ex:
            print(f"vision: the encoder's weights cannot be read ahead ({ex!r}); the first image tries again", flush=True)
            return
        threading.Thread(target=run, daemon=True, name="vision-weights").start()

    def _loader(self):  # (under load_mu)
        if self.loader is None:
            self.loader = Loader(self.model_dir, PREFIXES, lambda k: int(k[len(BLOCKS):].split(".")[0]) if k.startswith(BLOCKS) else -1, self.dt, self.gate)
        return self.loader

    def _drop(self):
        if self.loader is not None:
            self.loader.drop()
            self.loader = None

    def _loaded(self):
        """The loader is through: its tensors are the encoder's weights"""
        w, self.blob = self.loader.result()
        self.loader = None
        self.whost = self._ready(w)

    def _load_host(self):
        with self.load_mu:
            if self.whost is not None:
                return
            t0 = time.time()
            if self.cuda and self.dt != torch.float32 and self._loader().fits:
                try:
                    self.loader.finish(READERS)
                    self._loaded()
                except NoPin as ex:
                    print(f"vision: {ex}: the encoder's weights are read tensor by tensor", flush=True)
                finally:
                    self._drop()
            if self.whost is None:
                self.whost = self._read_host()
            print(f"vision: {len(self.whost)} encoder tensors in {'pinned host' if self.cuda else 'host'} memory, "
                  f"{sum(t.numel() * t.element_size() for t in self.whost.values()) / 1e9:.2f} GB, {time.time() - t0:.1f} s", flush=True)

    def _ready(self, w):
        w["vision_encoder.patch_conv.weight"] = w["vision_encoder.patch_conv.weight"].reshape(self.dim, -1)
        self.out_dim = w["vision_language_adapter.w_out.weight"].shape[0]
        return w

    def _read_host(self):
        """The general way: any type of the files, tensor by tensor"""
        from safetensors import safe_open
        idx = json.load(open(os.path.join(self.model_dir, "consolidated.safetensors.index.json")))["weight_map"]
        names, w = [k for k in idx if k.startswith(PREFIXES)], {}
        for f in sorted({idx[k] for k in names}):
            with safe_open(os.path.join(self.model_dir, f), "pt") as st:
                for k in names:
                    if idx[k] == f:
                        t = st.get_tensor(k).to(self.dt)
                        w[k] = t.pin_memory() if self.cuda else t
        return self._ready(w)

    def _block(self, i):
        p = f"{BLOCKS}{i}."
        return {k[len(p):]: t for k, t in self.whost.items() if k.startswith(p)}

    # ------------------------------------------------------------------ device memory (on demand)
    def need_bytes(self, n):
        """device bytes of an encode of n patches, fp32: the small weights and two block buffers, the residual and K / V of
        all patches (24 KiB each), row chunks, attention and cuBLAS workspaces (256 MiB). Measured peak of torch's pool:
        606 / 822 / 1,050 MiB at 256 / 4,144 / 12,100 patches; this gives 807 / 898 / 1,084"""
        if self.whost is None:
            rest, blk = 2 * 67_428_352, 2 * 109_060_096
        else:
            rest = sum(t.numel() * 4 for k, t in self.whost.items() if not k.startswith(BLOCKS))
            blk = sum(t.numel() * 4 for t in self._block(0).values())
        if self.dt != torch.float32:  # (half the weights and K / V; measured peak 612 MiB at 12,100 patches)
            return int(rest // 2 + blk + n * 16 * 1024 + (256 << 20))
        return int(rest + 2 * blk + n * 24 * 1024 + (256 << 20))

    def need_pass(self, ns):
        """need_bytes of one pass over images of ns patches: K and V take turns, the residual of every image stays (8 KiB a patch, and its
        angles)"""
        return self.need_bytes(max(ns)) + (sum(ns) - max(ns)) * 9 * 1024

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

    def small(self):
        """the weights outside the blocks"""
        return {k: t for k, t in self.whost.items() if not k.startswith(BLOCKS)}

    def _at(self, t, i):
        """where a host tensor lies among the values of block i"""
        a = (t.data_ptr() - self.blob[i][0][1].data_ptr()) // 2
        return slice(a, a + t.numel())

    def _dev_drop(self):
        """the encode's device memory back to the driver (under the gate: empty_cache synchronizes the card)"""
        for c in self.cards + self.more:
            c.drop()
        for f in (torch._C._cuda_clearCublasWorkspaces, torch.cuda.empty_cache):
            try:
                f()
            except Exception:
                pass

    def _give_back(self):
        """device memory to the driver, then the engine's pages back (release runs on the engine's worker: never under the
        gate, which the worker's steps wait for)"""
        with self.gate():
            self._dev_drop()
        if self.release is not None and self.lent:
            self.release()

    def _release(self):
        """after a device failure (VisionEncoder.encode_safe): the encode's device memory back"""
        if self.cuda:
            self._give_back()

    def _encode_dev(self, patches, grid):
        """(VisionEncoder.encode_safe's call: no gate around it here, encode() takes it for the launches only)"""
        return self.encode(patches, grid)

    def encode(self, patches, grid):
        return self.encode_pass([(patches, grid)])[0]

    @property
    def told(self):
        return getattr(self.line, "told", "")

    def serve(self, engine, cards, too_long, busy, quiet=lambda: True, stand=lambda: False):
        """The engine is up: much to encode is computed on all of its cards that have the room [m5-img-cards]; the weights are read ahead"""
        self.too_long, self.busy, self.stand = too_long, busy, stand
        if self.borrow is not None and cards > 1 and env_int("QE_VISION_CARDS", 0) != 1:
            self.more = [vpass.Card(f"cuda:{i}") for i in range(cards) if torch.device(f"cuda:{i}") != self.dev]
            self.borrow_on = lambda c, n: engine.vram_lend(c, n) or 0
            print(f"vision encoder: large images and many of them on all {cards} cards (QE_VISION_CARDS=1: on one)", flush=True)
        self.keep_s = env_int("QE_VISION_KEEP_S", 300) if self.cuda else 0
        for c in self.cards + self.more if self.keep_s > 0 else ():
            self._display(c)
        self.preload(quiet)

    # ---- weights that stay on the cards for a while
    def _display(self, c):
        """The card drives a display, or nobody can tell: nothing stays there"""
        if c not in self.shown:
            try:
                import pynvml as nv
                nv.nvmlInit()
                h = nv.nvmlDeviceGetHandleByUUID(f"GPU-{torch.cuda.get_device_properties(c.dev).uuid}")
                self.shown[c] = bool(nv.nvmlDeviceGetDisplayActive(h) or nv.nvmlDeviceGetDisplayMode(h))
            except Exception:
                self.shown[c] = True
        return self.shown[c]

    def _free(self, c):
        """Bytes free on a card, with those that weights hold which could leave"""
        return torch.cuda.mem_get_info(c.dev)[0] + self._held(c)

    @staticmethod
    def _held(c):
        return sum(x[0].numel() * x[0].element_size() for x in c.kept.values())

    def _keep(self, cards, need):
        """Which blocks stay on each card after the coming pass over `cards`, which takes `need` bytes there (no cards: the engine has to lend pages, all leave now). Only what is
        free beyond keep_free, and beyond the pass and its reserve; what is too much leaves before it. Under the gate"""
        left = False
        for c in self.cards + self.more:
            n = 0
            if cards and self.keep_s > 0 and self.blob is not None and not self._display(c):
                over = self._free(c) - max(keep_free(c), need + CARD_SPARE if c in cards else 0)
                n = max(0, min(self.depth, over // sum(x.numel() * x.element_size() for _, x in self.blob[0])))
            for i in sorted(c.kept)[::-1][:max(0, len(c.kept) - n)]:
                del c.kept[i]
                left = True
            more = [i for i in sorted(vpass.spread(n, self.depth)) + list(range(self.depth)) if i not in c.kept]
            c.keep = frozenset(c.kept) | frozenset(list(dict.fromkeys(more))[:n - len(c.kept)]) if c in cards else frozenset(c.kept)
        if left:
            torch.cuda.empty_cache()

    def _watch(self):
        """Takes the weights away after keep_s without an image, and at once from a card whose free memory falls below what has to lie free there"""
        told = False
        while True:
            time.sleep(1.0)
            with self.mu:
                if not any(c.kept for c in self.cards + self.more):
                    self.watcher = None
                    return
            late = time.time() - self.used > self.keep_s
            if not self.turn.acquire(blocking=False):  # (a pass: it looks itself)
                continue
            try:
                with self.gate():
                    gone = [c for c in self.cards + self.more if c.kept and (late or self._free(c) - self._held(c) < keep_free(c))]
                    for c in gone:
                        c.kept.clear()
                    if gone:
                        torch.cuda.empty_cache()
                if gone and not late:
                    print(f"vision encoder: its weights leave {', '.join(str(c.dev) for c in gone)}: something else takes memory there", flush=True)
            except Exception as ex:
                if not told:  # (once, not every second)
                    print(f"vision encoder: the weights on the cards: {ex!r}", flush=True)
                told = True
            finally:
                self.turn.release()

    def _others(self):
        return self.more if time.time() >= self.alone else []

    def _spare(self, need):
        """The cards that have `need` bytes to spare beside the pool: those with the most of the weights first, then the encoder's own, then those with the most memory"""
        free = {}
        for c in self.cards + self._others() if not self.tight else ():
            try:
                free[c] = self._free(c)
            except Exception:
                pass
        return sorted((c for c, b in free.items() if b >= need + CARD_SPARE), key=lambda c: (-len(c.kept), c is not self.cards[0], -free[c]))

    def _borrow_all(self, need):
        """Pages of the pool on every card. False: not enough on one of them; then none stays lent. An engine that has no page to lend says what lies
        free: that serves only where CARD_SPARE is left beside it, the card with the desktop would have nothing otherwise"""
        with self.gate():
            try:
                before = min(torch.cuda.mem_get_info(c.dev)[0] for c in self.cards + self.more)
            except Exception:
                before = math.inf  # (not known: with the reserve)
        free = self.borrow_on(-1, need)
        if free >= need + (0 if free - before >= need // 2 else CARD_SPARE):
            return True
        self.release()
        return False

    def _room(self, ns):
        """The cards of a pass over images of ns patches, their room made: (cards, the engine lent pages). Memory that lies free beside the
        pool serves without a loan: pages unmapped and mapped again take 75 ms a card"""
        need, n = self.need_pass(ns), sum(ns)
        with self.gate():
            spare = self._spare(need)
            lone = len(spare) < 2 and self._others() and n >= SPREAD[2]
            cards = spare[:1 if n < SPREAD[0] else 2 if n < SPREAD[1] else None]
            self._keep([] if lone else cards, need)
        if lone and self._borrow_all(need):
            return self.cards + self.more, True
        if cards:
            return cards, False
        self._borrow(need)
        return self.cards, True

    def encode_pass(self, items):
        """The rows of each image of items, [(patches, grid)], in one pass of the weights over the card, or over every card if there is much
        to compute and room on all of them. The room is borrowed first, outside the driver gate (the engine lends on its worker, between its
        steps). The launches run under the gate (lazy module loads never meet an engine step); while the engine has work, the waits for them too, turn by
        turn (vision_mistral_pass.py), else the waits run outside it. Own streams (non-blocking): no implicit order with the engine's. Afterwards all device
        memory goes back, and then the pages (_give_back)."""
        t = [time.time()]
        self._load_host()
        t.append(time.time())
        if not self.cuda:
            return vpass.Pass(self, items, self.cards).run()
        cards, self.lent = self._room([p.shape[0] for p, _ in items])
        t.append(time.time())
        err = e = None
        try:
            e = vpass.Pass(self, items, cards).run()
            bad = [i for i, x in enumerate(e) if self.dt == torch.float16 and not bool(torch.isfinite(x).all())]
            if bad:
                print(f"vision: {len(bad)} image(s) beyond the range of fp16, computed again in bf16", flush=True)
                for i, x in zip(bad, vpass.Pass(self, [items[i] for i in bad], cards, torch.bfloat16).run()):
                    e[i] = x
        except Exception as ex:
            err = ex
            for c in self.cards + self.more:
                c.kept.clear()
            self.tight = self.tight or (cuda_failure(ex) and not self.lent)
            if cuda_failure(ex) and len(cards) > 1:  # one of the others may be the reason: the next try, and those of the next minute, do without them
                self.alone = time.time() + self.retry_s
            import traceback
            traceback.clear_frames(ex.__traceback__)  # (its frames hold device tensors: freed before empty_cache)
        t.append(time.time())
        self._give_back()
        t.append(time.time())
        self.used = t[-1]
        if any(c.kept for c in self.cards + self.more):
            with self.mu:
                if self.watcher is None:
                    self.watcher = threading.Thread(target=self._watch, daemon=True, name="vision-kept")
                    self.watcher.start()
        self.last = dict(zip(("weights read", "room", f"encoder on {len(cards)} card{'s'[:len(cards) > 1]}", "room back"), (b - a for a, b in zip(t, t[1:]))))
        if err is not None:
            raise err
        return e

    # ------------------------------------------------------------------ preprocessing
    def preprocess(self, img):
        """PIL image -> (patches float32 [n, 3*14*14] row-major over the patch grid, (rows, cols) of patches)"""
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

    # ------------------------------------------------------------------ images of all requests
    def _prepare(self, work, data):
        """Decodes and resizes one image: it waits for a pass, or has its error"""
        try:
            img, (w, h) = open_image(data)
            with self.big if w * h > BIG else contextlib.nullcontext():
                work.patches, work.grid = self.preprocess(as_seen(img))
            with self.mu:
                self.waiting.append(work)
        except Exception as ex:
            self._end([work], ex)

    def _end(self, works, error=None):
        with self.mu:
            for w in works:
                w.error, w.patches = error, None
                self.coming.pop(w.dg, None)
        for w in works:
            w.done.set()

    def _next_pass(self):
        """The images that wait, in their order, as many as fit into the room of the largest image (at least one)"""
        with self.mu:
            n, most = 0, self.most_bytes()
            if self.room is not None:
                most = min(most, self.room)
            while n < len(self.waiting) and (not n or self.need_pass([w.patches.shape[0] for w in self.waiting[:n + 1]]) <= most):
                n += 1
            go, self.waiting = self.waiting[:n], self.waiting[n:]
        return go

    def _pass(self, works):
        items = [(w.patches, w.grid) for w in works]
        try:
            rows = self._safe(lambda: self.encode_pass(items), lambda: self.need_pass([p.shape[0] for p, _ in items]), len(items))
            for w, e in zip(works, rows):  # rows under a picture's digest answer for it as long as they are kept: none of another picture
                if e.shape[0] != (w.grid[0] // self.merge) * (w.grid[1] // self.merge):
                    raise RuntimeError(f"the image encoder gave {e.shape[0]} rows for an image of {w.grid[0]} x {w.grid[1]} patches")
            for w, e in zip(works, rows):
                w.image = Kept(e.to(torch.bfloat16), w.grid, self.run(w.dg, w.grid))
                self.store.put(w.dg, w.image)
        except Exception as ex:
            self._end(works, ex)
            return
        self._end(works)

    def rows_of(self, todo):
        """{digest: Work, done} for {digest: the file's bytes}. An image that another request brings at the same time is computed once"""
        own, all_ = [], {}
        with self.mu:
            for dg, data in todo.items():
                w = self.coming.get(dg)
                if w is None:
                    w = self.coming[dg] = Work(dg)
                    own.append((w, data))
                all_[dg] = w
            if self.pool is None and len(own) > 1:
                self.pool = concurrent.futures.ThreadPoolExecutor(DECODERS, thread_name_prefix="images")
        if len(own) == 1:
            self._prepare(*own[0])
        else:
            for _ in concurrent.futures.as_completed([self.pool.submit(self._prepare, *x) for x in own]):
                with self.mu:
                    full = sum(w.patches.shape[0] for w in self.waiting) >= FULL
                if full:  # enough for the card while the others are decoded
                    self._one_pass()
        for w in all_.values():
            while not w.done.is_set():
                if not self._one_pass(w.done):
                    w.done.wait(0.05)  # (another request still decodes it)
        return all_

    def _one_pass(self, unless=None):
        """Whoever has the card takes the images of all who wait. False: there were none (or `unless` was set meanwhile)"""
        with self.turn:
            go = [] if unless is not None and unless.is_set() else self._next_pass()
            if go:
                self._pass(go)
            return bool(go)

    def selftest(self):
        """/health's probe of a broken encoder. It uses the same cards as the passes of the requests (Card), so it takes its turn; False while a pass runs: that
        one shows whether the encoder works"""
        if not self.turn.acquire(blocking=False):
            return False
        try:
            return super().selftest()
        finally:
            self.turn.release()

    def embed(self, data):
        """Raw image bytes -> (digest, embeddings [rows, 3072] bf16 on the host, grid)"""
        dg = hashlib.sha256(data).digest()
        v = self.store.get(dg)
        if v is None:
            w = self.rows_of({dg: data})[dg]
            if w.error is not None:
                raise w.error
            v = w.image
        return dg, v.rows, v.grid

    # ------------------------------------------------------------------ prompt assembly
    def layout(self, grid):
        """the prompt ids of one image's rows, before the content ids: (rows, cols) of image rows"""
        rh, rw = grid[0] // self.merge, grid[1] // self.merge
        t = ([self.image_token] * rw + [self.img_break]) * rh
        t[-1] = self.img_end
        return t

    def run(self, dg, grid):
        """The prompt ids of an image as an array('i'): layout() with content_ids() in place of the image tokens"""
        rh, rw = grid[0] // self.merge, grid[1] // self.merge
        c = np.frombuffer(hashlib.shake_256(dg).digest(4 * rh * rw), "<u4") & (IMG_TOKEN - 1) | IMG_TOKEN
        t = np.full((rh, rw + 1), self.img_break, np.int32)
        t[:, :rw] = c.reshape(rh, rw)
        t[-1, -1] = self.img_end
        return array.array("i", t.tobytes())

    def expand(self, ids, images):
        """expand_sources for files in memory; the ids as a list"""
        names = [hashlib.sha256(x).digest() for x in images]
        out, rows, pos, delta = self._expand(array.array("i", ids), names, lambda i: (names[i], images[i]))
        return out.tolist() if images else ids, rows, pos, delta

    def expand_sources(self, ids, sources, again=()):
        """each [IMG] placeholder (one per image, written by formats/mistral.py) -> the image's rows: content-derived ids
        (>= IMG_TOKEN) at the [IMG] positions, [IMG_BREAK] after each row, [IMG_END] last. No positions of their own
        (the model has no RoPE). sources: urls, data urls or base64, known ones are not read again, but for the urls `again` (Names.of).
        Returns (ids as an array('i'), embeddings [image rows, 3072] or None, None, 0)."""
        with self.names.request() as read:
            names, files = [], {}
            for i, s in enumerate(sources):
                try:
                    dg, data = read.of(s, i in again)
                except Exception as ex:
                    raise ValueError(f"image {i + 1} of {len(sources)}: {ex}") from ex
                names.append(dg)
                if data is not None:
                    files[dg] = data

            def file(i):  # a known source whose rows are gone is read again. Behind a url may be another picture by now: it has its own digest
                if names[i] in files:
                    return names[i], files[names[i]]
                data = load_image_bytes(sources[i])
                dg = hashlib.sha256(data).digest()
                self.names.renew(sources[i], dg)
                return dg, data
            r = self._expand(ids, names, file)
            if self.too_long(r[0]):   # (the route refuses it)
                read.drop()
            return r

    def _expand(self, ids, names, file):
        """names: the digest of each image, changed here where file(i), (digest, bytes) of image i now, brings another one"""
        self.line.told = ""
        at = places(ids, self.image_token)
        if len(at) != len(names):
            raise ValueError(f"{len(names)} images but {len(at)} image placeholders")
        if not names:
            return ids, None, None, 0
        t0 = time.time()
        have, todo = {}, {}
        for i, dg in enumerate(names):
            if dg not in have:
                v, data = self.store.get(dg), None
                if v is None:
                    try:
                        new, data = file(i)
                    except Exception as ex:
                        raise ValueError(f"image {i + 1} of {len(names)}: {ex}") from ex
                    if new != dg:
                        names[i] = dg = new
                        v = have.get(dg) or self.store.get(dg)
                have[dg] = v
                if v is None:
                    todo[dg] = data
        grids = {}
        for dg, data in todo.items():  # by the files' headers: a prompt that is too long never reaches the encoder
            try:
                gw, gh = grid_of(*open_image(data)[1], max_side=self.max_side)
            except Exception as ex:
                raise ValueError(f"image {names.index(dg) + 1} of {len(names)}: {ex}") from ex
            grids[dg] = gh * MERGE, gw * MERGE
        if todo:
            runs = [have[dg].run if have[dg] is not None else self.run(dg, grids[dg]) for dg in names]
            out = prompt_ids(ids, at, runs)
            if self.too_long(out):  # (the route refuses it)
                return out, NoRows(sum((g[0] // MERGE) * (g[1] // MERGE) for g in (have[dg].grid if have[dg] is not None else grids[dg] for dg in names)), 3072), None, 0
            for dg, w in self.rows_of(todo).items():
                if isinstance(w.error, VisionUnavailable):  # (a new one: the same error goes to every request that waited for this pass)
                    raise VisionUnavailable(str(w.error)) from w.error
                if w.error is not None:
                    raise ValueError(f"image {names.index(dg) + 1} of {len(names)}: {w.error}") from w.error
                have[dg] = w.image
        images = [have[dg] for dg in names]
        out = prompt_ids(ids, at, [v.run for v in images])
        rows = self.store.rows(names, images)
        self.line.told = f"{len(todo)} new" + (", " + ", ".join(f"{k} {v:.2f}" for k, v in self.last.items()) if todo else "") + f", all {time.time() - t0:.3f} s"
        return out, rows, None, 0


