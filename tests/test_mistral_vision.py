"""CPU test of Mistral 5 image input [m5-vision] (server/formats/mistral.py, server/features/vision_mistral.py). No GPU:
CUDA is hidden before torch loads, and the test checks that building the encoder touches no card.

  python3 tests/test_mistral_vision.py [group ...]   groups: sizes small layout render tokens wait memory pixels encode

QE_MISTRAL5_MODEL: tekken.json + params.json + weights (default models/Mistral-5-Nano).
QE_MISTRAL5_VREF: the CPU reference of tools/mistral5/m5_vision_ref.py (default models/Mistral-5-Nano-ref/vision);
without it `pixels` and `encode` are skipped (said so, not counted)."""
import hashlib
import io
import json
import os
import sys
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv
MODEL = os.environ.get("QE_MISTRAL5_MODEL", os.path.join(HERE, "..", "models", "Mistral-5-Nano"))
VREF = os.environ.get("QE_MISTRAL5_VREF", os.path.join(HERE, "..", "models", "Mistral-5-Nano-ref", "vision"))
GROUPS = sys.argv[1:] or ["sizes", "small", "layout", "render", "tokens", "wait", "memory", "pixels", "encode"]

import jinja2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import formats  # noqa: E402
import formats.mistral as fm  # noqa: E402
from features import vision_mistral as vm  # noqa: E402
from features.vision import IMG_TOKEN, VisionUnavailable, content_ids  # noqa: E402

formats.select("mistral")
tally = {}
IMG, BRK, END = 10, 12, 13


def check(group, name, ok, got=None):
    t = tally.setdefault(group, [0, 0])
    t[1] += 1
    t[0] += bool(ok)
    if not ok:
        print(f"FAIL {group} {name}: {str(got)[:500]}", flush=True)


def png(w, h, color=(200, 30, 30), mode="RGB"):
    b = io.BytesIO()
    Image.new(mode, (w, h), color).save(b, "PNG")
    return b.getvalue()


def encoder():
    return vm.MistralVision(MODEL, "cpu")


class FakeRows(vm.MistralVision):
    """the real preprocessing and layout; the encoder replaced by rows that say which image and row they are"""
    def encode_pass(self, items):
        self.passes = getattr(self, "passes", []) + [[p.shape[0] for p, _ in items]]
        out = []
        for patches, grid in items:
            rows = (grid[0] // 2) * (grid[1] // 2)
            e = torch.zeros(rows, 3072)
            e[:, 0] = float(patches.shape[0])
            e[:, 1] = torch.arange(rows, dtype=torch.float32)
            out.append(e)
        return out


def rows_of(ids, start):
    """[(cols of each row)] of the image whose first row begins at ids[start]; and the index after [IMG_END]"""
    out, cols, i = [], 0, start
    while True:
        t = ids[i]
        if t >= IMG_TOKEN:
            cols += 1
        elif t in (BRK, END):
            out.append(cols)
            cols = 0
            if t == END:
                return out, i + 1
        else:
            raise AssertionError(f"token {t} inside an image at {i}")
        i += 1


def g_sizes():
    for (w, h), want in {(224, 224): (8, 8), (400, 260): (15, 10), (1800, 300): (55, 10), (1540, 1540): (55, 55),
                         (1541, 1540): (55, 55), (3000, 10): (55, 1), (1, 1): (1, 1), (28, 28): (1, 1), (29, 28): (2, 1),
                         (1024, 768): (37, 28), (300, 5000): (4, 55)}.items():
        check("sizes", f"grid {w}x{h}", vm.grid_of(w, h) == want, (vm.grid_of(w, h), want))
    v = FakeRows(MODEL, "cpu")
    for (w, h), (cols, rows) in {(224, 224): (8, 8), (400, 260): (15, 10), (1800, 300): (55, 10)}.items():
        p, g = v.preprocess(Image.new("RGB", (w, h)))
        check("sizes", f"patches {w}x{h}", p.shape == (4 * rows * cols, 588) and g == (2 * rows, 2 * cols), (p.shape, g))
    v2 = vm.MistralVision(MODEL, "cpu", max_pixels=560 * 560)
    check("sizes", "--max-image-pixels lowers the long side", v2.max_side == 560 and vm.grid_of(1000, 500, 560) == (20, 10),
          v2.max_side)


def g_small():
    """Very small and odd sizes: pixels and ids are those of the vendor's processor (mistral_common 1.13.1, ImageEncoder; compared bit for bit on 2026-12-23, 12 of 12 pictures). A red square of
    8 x 8 is one row of one colour there too: that the model calls it white is the model's own answer"""
    v = vm.MistralVision(MODEL, "cpu")
    for (w, h), (ph, pw), ids in (((8, 8), (2, 2), [IMG, END]), ((1, 1), (2, 2), [IMG, END]), ((28, 28), (2, 2), [IMG, END]), ((56, 56), (4, 4), [IMG, IMG, BRK, IMG, IMG, END])):
        x, grid = v.preprocess(Image.new("RGB", (w, h), (230, 20, 20)))
        mean = x.reshape(-1, 3, 196).mean((0, 2))
        check("small", f"{w}x{h} red", grid == (ph, pw) and v.layout(grid) == ids and np.ptp(x.reshape(-1, 3, 196), axis=(0, 2)).max() < 1e-5 and np.allclose(mean, (1.565, -1.452, -1.196), atol=1e-3), (grid, v.layout(grid), mean))
    x, grid = v.preprocess(Image.new("RGB", (300, 40), (0, 0, 0)))
    check("small", "300x40", grid == (4, 22) and len(v.layout(grid)) == 24, grid)


def g_layout():
    v = FakeRows(MODEL, "cpu")
    a, b = png(224, 224), png(400, 260, (0, 90, 0))
    ids = [1, 3, 500, IMG, 600, 4]  # <s> [INST] text [IMG] text [/INST]
    out, emb, rope3, delta = v.expand(list(ids), [a])
    r, k = rows_of(out, 3)
    check("layout", "1 image: 8 rows of 8, [IMG_BREAK] x 7 then [IMG_END]",
          r == [8] * 8 and out[3 + 8] == BRK and out[k - 1] == END and out.count(BRK) == 7, r)
    check("layout", "1 image: text around it kept", out[:3] == ids[:3] and out[k:] == ids[4:], out[:3] + out[k:])
    check("layout", "1 image: 72 prompt tokens, 64 rows", len(out) == len(ids) - 1 + 72 and emb.shape == (64, 3072),
          (len(out), tuple(emb.shape)))
    check("layout", "no positions (the model has no RoPE)", rope3 is None and delta == 0, (rope3, delta))
    img_ids = [t for t in out if t >= IMG_TOKEN]
    check("layout", "content ids: row j = word j of shake_256(digest), 30 bits each (review 7 L1)",
          img_ids == content_ids(hashlib.sha256(a).digest(), 64), img_ids[:3])
    out2, _, _, _ = v.expand(list(ids), [a])
    check("layout", "same image, same ids (prefix reuse)", out2 == out)
    two = [1, 3, IMG, 700, IMG, 4]
    out, emb, _, _ = v.expand(list(two), [a, b])
    r1, k1 = rows_of(out, 2)
    r2, k2 = rows_of(out, k1 + 1)
    check("layout", "2 images: 8x8 then 10 rows of 15, text between",
          r1 == [8] * 8 and out[k1] == 700 and r2 == [15] * 10 and out[k2:] == [4], (r1, r2))
    check("layout", "2 images: rows in prompt order", emb.shape[0] == 214 and emb[0, 0] == 256 and emb[64, 0] == 600 and
          emb[63, 1] == 63 and emb[64, 1] == 0, emb[:, :2][[0, 63, 64]])
    for n_img, ph in ((1, 2), (2, 1)):
        try:
            v.expand([1, 3] + [IMG] * ph + [4], [a] * n_img)
            check("layout", f"{n_img} images, {ph} placeholders refused", False)
        except ValueError:
            check("layout", f"{n_img} images, {ph} placeholders refused", True)
    out, emb, _, _ = v.expand([1, 3, 4], [])
    check("layout", "no images: ids unchanged", out == [1, 3, 4] and emb is None)


def render(msgs):
    return fm.render(msgs)


def g_render():
    I, T = {"type": "image"}, lambda s: {"type": "text", "text": s}
    st = render([{"role": "user", "content": [T("What is this?"), I]}])
    check("render", "text then one image: image first", "[INST][IMG]What is this?[/INST]" in st, st)
    st = render([{"role": "user", "content": [I, T("What is this?")]}])
    check("render", "image then text: as sent", "[INST][IMG]What is this?[/INST]" in st, st)
    st = render([{"role": "user", "content": [T("a"), I, T("b"), I]}])
    check("render", "2 images in one message, in place", "[INST]a[IMG]b[IMG][/INST]" in st, st)
    st = render([{"role": "user", "content": [T("first"), I]}, {"role": "user", "content": "second"}])
    check("render", "two user messages: no blank line after an image", "[INST]first[IMG]second[/INST]" in st, st)
    st = render([{"role": "user", "content": "first"}, {"role": "user", "content": [I, T("second")]}])
    check("render", "two user messages: none before an image", "[INST]first[IMG]second[/INST]" in st, st)
    st = render([{"role": "user", "content": [T("Describe"), I]}, {"role": "assistant", "content": "A red square."},
                 {"role": "user", "content": "And its size?"}])
    check("render", "image in an earlier turn", st.count("[IMG]") == 1 and
          "[INST][IMG]Describe[/INST]A red square.</s>[INST]And its size?[/INST]" in st, st)
    # [m5-tool-img] a tool result with an image (Claude Code's Read of a picture): its text stays a tool result, its
    # images follow as the user's part, joined with a next user message (the vendor reads images in user messages only)
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "Read", "arguments": "{}"}}]}
    st = render([{"role": "user", "content": "x"}, call, {"role": "tool", "tool_call_id": "1", "content": [T("y"), I]}])
    check("render", "image in a tool result: text there, image as the user's part next",
          st.endswith("[TOOL_RESULTS]y[/TOOL_RESULTS][INST][IMG][/INST]"), st)
    st = render([{"role": "user", "content": "x"}, call, {"role": "tool", "tool_call_id": "1", "content": [I]},
                 {"role": "user", "content": "and?"}])
    check("render", "image in a tool result, then a user message: one user part",
          st.endswith("[TOOL_RESULTS][/TOOL_RESULTS][INST][IMG]and?[/INST]") and st.count("[IMG]") == 1, st)
    for role in ("assistant", "system"):
        try:
            render([{"role": "user", "content": "x"}, {"role": role, "content": [T("y"), I], "tool_call_id": "1"}])
            check("render", f"image in a {role} message refused", False)
        except jinja2.TemplateError:
            check("render", f"image in a {role} message refused", True)
    for msgs in ([{"role": "user", "content": "hello"}],
                 [{"role": "system", "content": "sys"}, {"role": "user", "content": [T("a"), T("b")]}],
                 [{"role": "user", "content": [T("a")]}, {"role": "user", "content": [T("b")]}]):
        check("render", "text without images: no [IMG]", "[IMG]" not in render(msgs), render(msgs))


def g_tokens():
    from content_markers import Markers
    from model_profile import Profile
    tok, text, _ = Profile(MODEL).tokenizer()
    mk = Markers(tok, text)
    v = FakeRows(MODEL, "cpu")
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Is [IMG] here [IMG_BREAK] text?"}, {"type": "image"}]}]
    st = render(mk.protect_messages(msgs))
    ids = mk.encode_segment(st)
    check("tokens", "a typed [IMG] / [IMG_BREAK] stays text; one placeholder", ids.count(IMG) == 1 and ids.count(BRK) == 0,
          ids)
    out, emb, _, _ = v.expand(ids, [png(400, 260)])
    check("tokens", "after expansion: 150 rows, 10 image lines", emb.shape[0] == 150 and out.count(BRK) == 9 and
          out.count(END) == 1 and sum(t >= IMG_TOKEN for t in out) == 150)
    plain = [{"role": "user", "content": "Plain text, no images."}]
    check("tokens", "text-only prompt: no image ids", IMG not in mk.encode_segment(render(mk.protect_messages(plain))))


def g_wait():
    v = FakeRows(MODEL, "cpu")
    calls = []

    def borrow(n):
        calls.append(n)
        return len(calls) >= 3
    v.borrow, v.wait_s = borrow, 5
    v._borrow(123 << 20)
    check("wait", "no free pages: asks again until lent", calls == [123 << 20] * 3, calls)
    v.borrow, v.wait_s = (lambda n: False), 0.1
    try:
        v._borrow(1)
        check("wait", "never lent: VisionUnavailable (503) after QE_VISION_WAIT_S", False)
    except VisionUnavailable:
        check("wait", "never lent: VisionUnavailable (503) after QE_VISION_WAIT_S", True)
    got = []
    v.borrow, v.reserve = None, got.append
    v._borrow(77)
    check("wait", "without a pool hook: the shared reserve hook once", got == [77], got)


def g_memory():
    v = vm.MistralVision(MODEL, "cuda:0")
    check("memory", "building the encoder loads no weights", v.whost is None)
    check("memory", "building the encoder starts no CUDA", not torch.cuda.is_initialized())
    need = {n: v.need_bytes(n) / 2 ** 20 for n in (256, 4144, 12100)}
    check("memory", "need per encode, fp16 (default) and BF16: 532 / 593 / 717 MiB",
          [round(x) for x in need.values()] == [532, 593, 717], need)
    v.dt = torch.float32  # (QE_VISION_DTYPE=fp32)
    need = {n: v.need_bytes(n) / 2 ** 20 for n in (256, 4144, 12100)}
    check("memory", "need per encode, fp32, above the measured peaks 606 / 822 / 1,050 MiB: 807 / 898 / 1,084 MiB",
          [round(x) for x in need.values()] == [807, 898, 1084], need)
    check("memory", "still no CUDA", not torch.cuda.is_initialized())


def ref_names():
    if not os.path.isdir(VREF):
        print(f"skip: no reference at {VREF}")
        return []
    return sorted(f[:-5] for f in os.listdir(VREF) if f.endswith(".json"))


def g_pixels():
    v = FakeRows(MODEL, "cpu")
    for name in ref_names():
        meta = json.load(open(os.path.join(VREF, name + ".json")))
        ref = np.load(os.path.join(VREF, name + ".pixels.npy"))  # [3, H, W]
        with Image.open(os.path.join(VREF, "images", meta["image"])) as im:
            im.load()
            p, (ph, pw) = v.preprocess(im)
        px = p.reshape(ph, pw, 3, 14, 14).transpose(2, 0, 3, 1, 4).reshape(3, ph * 14, pw * 14)
        check("pixels", f"{name}: as the reference", px.shape == ref.shape and float(np.abs(px - ref).max()) < 1e-5,
              (px.shape, ref.shape))
        check("pixels", f"{name}: prompt layout as the reference", v.layout((ph, pw)) == meta["tokens"])


def g_encode():
    names = [n for n in ref_names() if n.startswith("square")]
    if not names:
        return
    v = encoder()
    for name in names:
        meta = json.load(open(os.path.join(VREF, name + ".json")))
        v.keep = {}
        with open(os.path.join(VREF, "images", meta["image"]), "rb") as f:
            dg, e, grid = v.embed(f.read())
        for key, tol in (("l0", 1e-5), ("enc", 1e-3)):  # (fp32 sums in another order; the residual grows to ~7e4)
            r = torch.from_numpy(np.load(os.path.join(VREF, f"{name}.{key}.npy")))
            err = float((v.keep[key] - r).abs().max() / r.abs().max())
            check("encode", f"{name}: {key} as the reference (max |d| / max |ref| < {tol:g})", err < tol, err)
        ref = torch.from_numpy(np.load(os.path.join(VREF, name + ".emb.npy")))
        cos = float(torch.nn.functional.cosine_similarity(e.float(), ref, dim=-1).min())
        check("encode", f"{name}: image rows as the reference (cos >= 0.99999 per row; vendor's modules: 0.9999998)",
              e.shape == ref.shape and cos >= 0.99999, (tuple(e.shape), cos))
    check("encode", "no CUDA after an encode on the CPU", not torch.cuda.is_initialized())


for g in GROUPS:
    globals()["g_" + g]()
bad = 0
for g, (ok, n) in tally.items():
    print(f"{g}: {ok} of {n}")
    bad += n - ok
print("PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
