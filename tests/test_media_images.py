"""CPU test of what images cost and how files are read (Mistral 5): features/image_store.py, vision_mistral.py, vision_mistral_pass.py. No card, no weights but
for `cards` (a tiny encoder of its own).

  python3 tests/test_media_images.py [TREE]     TREE: another worktree, whose server is tested instead (70b24ac91: files, old, bad and long fail)"""
import base64
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import time
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
TREE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(TREE, "server"))
_nv = types.ModuleType("pynvml")
_nv.nvmlInit = lambda: (_ for _ in ()).throw(RuntimeError("NVML disabled in the test"))
sys.modules["pynvml"] = _nv
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from features import vision, vision_mistral as vm  # noqa: E402

NEW = hasattr(vm.MistralVision, "encode_pass")
tally, IMG = {}, 10
tmp = tempfile.mkdtemp()


def check(group, name, ok, got=""):
    t = tally.setdefault(group, [0, 0])
    t[1] += 1
    t[0] += bool(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {group}: {name}{'' if ok else ': ' + str(got)[:300]}", flush=True)


def tiny(d, D=32, F=64, O=3072, blocks=3):
    """params.json and safetensors of a tiny encoder"""
    from safetensors.torch import save_file
    json.dump({"vision_encoder": {"hidden_size": D, "num_attention_heads": 2, "num_hidden_layers": blocks, "intermediate_size": F, "patch_size": 14, "spatial_merge_size": 2,
                                  "image_token_id": IMG, "image_break_token_id": 12, "image_end_token_id": 13, "max_image_size": 1540, "rope_theta": 10000.0}}, open(d + "/params.json", "w"))
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2  # noqa: E731
    w = {"vision_encoder.patch_conv.weight": r(D, 3, 14, 14), "vision_encoder.ln_pre.weight": torch.ones(D), "pre_mm_projector_norm.weight": torch.ones(D),
         "patch_merger.merging_layer.weight": r(D, 4 * D), "vision_language_adapter.w_in.weight": r(O, D), "vision_language_adapter.w_out.weight": r(O, O) * 0.1}
    for i in range(blocks):
        p = f"vision_encoder.transformer.layers.{i}."
        w.update({p + "attention_norm.weight": torch.ones(D), p + "ffn_norm.weight": torch.ones(D), p + "feed_forward.w1.weight": r(F, D), p + "feed_forward.w3.weight": r(F, D),
                  p + "feed_forward.w2.weight": r(D, F), **{p + f"attention.w{c}.weight": r(D, D) for c in "qkvo"}})
    save_file({k: x.to(torch.bfloat16).contiguous() for k, x in w.items()}, d + "/consolidated.safetensors")
    json.dump({"weight_map": {k: "consolidated.safetensors" for k in w}}, open(d + "/consolidated.safetensors.index.json", "w"))


tiny(tmp)


class Fake(vm.MistralVision):
    """The rows say which patches they came from"""
    delay = 0

    def __init__(self):
        super().__init__(tmp, "cpu")
        self.seen, self.passes = [], []

    def encode_pass(self, items):
        time.sleep(self.delay)
        self.passes.append(len(items))
        self.seen += [(p.reshape(g[0], g[1], 3, 14, 14), g) for p, g in items]
        return [torch.full(((g[0] // 2) * (g[1] // 2), 3072), float(p[0, 0]), dtype=torch.bfloat16) for p, g in items]

    if not NEW:
        def encode(self, patches, grid):
            return self.encode_pass([(patches, grid)])[0]


def data(im, fmt="PNG", **k):
    b = io.BytesIO()
    im.save(b, fmt, **k)
    return b.getvalue()


def url(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def expand(v, ids, srcs):
    """as core/generator.py does it"""
    if NEW:
        from core.scheduler import id_array
        return v.expand_sources(id_array(ids), srcs)
    return v.expand(list(ids), [vision.load_image_bytes(s) for s in srcs])


def colour(px, y, x):
    return [round(float(c)) for c in (px[y, x, :, 7, 7] * vm.STD + vm.MEAN) * 255]


# ---- files
half = np.zeros((60, 100, 3), np.uint8)
half[:, :50], half[:, 50:] = (200, 40, 20), (20, 60, 220)
half = Image.fromarray(half)
v = Fake()
grey = np.asarray(half.convert("L")).astype(np.uint16) * 257
expand(v, [1, IMG, 2], [url(data(Image.fromarray(grey)))])
px, g = v.seen[-1]
want = [int(half.convert("L").getpixel((x, 30))) for x in (10, 90)]
got = [colour(px, 2, 0)[0], colour(px, 2, g[1] - 1)[0]]
check("files", "a grey PNG of 16 bits keeps its greys (it was white)", all(abs(a - b) <= 1 for a, b in zip(want, got)), (want, got))
ex = Image.Exif()
ex[0x0112] = 6
expand(v, [1, IMG, 2], [url(data(half, "JPEG", exif=ex, quality=95))])
px, g = v.seen[-1]
top, low = colour(px, 0, 2), colour(px, g[0] - 1, 2)
check("files", "a photo stored turned stands upright", g[0] > g[1] and top[0] > 150 and low[2] > 150, (g, top, low))
expand(v, [1, IMG, 2], [url(data(half, "JPEG", quality=95))])
check("files", "one without the note stays", v.seen[-1][1][1] > v.seen[-1][1][0], v.seen[-1][1])

if NEW:
    from features import image_files
    from PIL import PngImagePlugin
    loads, load = [], PngImagePlugin.PngImageFile.load
    PngImagePlugin.PngImageFile.load = lambda self: loads.append(1) or load(self)
    b = io.BytesIO()
    half.save(b, "PNG", exif=ex)
    size = image_files.open_image(data(half))[1], image_files.open_image(b.getvalue())[1]
    check("files", "the size of a PNG is read without its pixels, also of one stored turned", size == ((100, 60), (60, 100)) and not loads, (size, len(loads)))
    PngImagePlugin.PngImageFile.load = load
    os.environ["QE_VISION_DTYPE"] = "BF16 "
    v = vm.MistralVision(tmp, "cuda:0")
    os.environ["QE_VISION_DTYPE"] = "fp61"
    w = vm.MistralVision(tmp, "cuda:0")
    del os.environ["QE_VISION_DTYPE"]
    check("files", "QE_VISION_DTYPE: capitals count, a wrong word leaves the default", (v.dt, w.dt) == (torch.bfloat16, torch.float16), (v.dt, w.dt))

# ---- old images
v, n = Fake(), [0]
real = vision.load_image_bytes


def count(s):
    n[0] += 1
    return real(s)


vision.load_image_bytes = vm.load_image_bytes = count
srcs = [url(data(Image.new("RGB", (56 + 28 * (i % 3), 56), (i, 9, 9)))) for i in range(40)]
ids = [1] + [t for _ in srcs for t in (IMG, 7)] + [2]
a = expand(v, ids, srcs)
n0, p0 = n[0], len(v.seen)
b = expand(v, ids + [5, 6], srcs)
check("old", "a turn without a new image reads no file (it read all 40)", n0 == 40 and n[0] == n0, (n0, n[0] - n0))
check("old", "and encodes nothing", len(v.seen) == p0 == 40, len(v.seen))
check("old", "the ids go on, the rows are the same memory", list(b[0])[:-2] == list(a[0]) and b[0][-2:].__len__() == 2 and torch.equal(a[1], b[1]) and a[1].data_ptr() == b[1].data_ptr(), (a[1].data_ptr(), b[1].data_ptr()))
new = url(data(Image.new("RGB", (84, 84), (1, 2, 250))))
c = expand(v, ids + [IMG], srcs + [new])
check("old", "one new image behind them: one file, its rows behind theirs", n[0] == n0 + 1 and torch.equal(c[1][:len(a[1])], a[1]) and c[1].shape[0] == len(a[1]) + 9 and c[1].is_contiguous(), (n[0] - n0, c[1].shape))
d = expand(v, ids[:-3] + [IMG], srcs[:-1] + [new])
check("old", "another image in place of the last: right rows, and the longer conversation keeps its own", torch.equal(d[1][-9:], c[1][-9:]) and torch.equal(expand(v, ids + [IMG], srcs + [new])[1], c[1]))
if NEW:
    from features.vision import content_ids
    import hashlib
    e = v.expand([1, IMG, 2], [data(half)])
    dg, lay = hashlib.sha256(data(half)).digest(), v.layout(v.seen[-1][1])
    cid = iter(content_ids(dg, lay.count(IMG)))
    check("old", "the prompt ids of an image are those of before (the archive knows it by them)", e[0] == [1] + [next(cid) if t == IMG else t for t in lay] + [2])
    check("old", "memory: an image is kept once", all(any(j.buf.data_ptr() <= x.rows.data_ptr() < j.buf.data_ptr() + j.buf.numel() * 2 for j in v.store.joined) for x in list(v.store.images.values())[1:20]))
    v.store.limit = 1 << 20
    expand(v, [1, IMG], [url(data(Image.new("RGB", (280, 280), (5, 5, 5))))])
    check("old", "the limit: the longest unused leave, and come back by their source", v.store.size <= v.store.limit + (600 << 10) and torch.equal(expand(v, ids, srcs)[1], a[1]), v.store.size)
vision.load_image_bytes = vm.load_image_bytes = real

# ---- the store's memory: what it counts is what it holds, and that stays inside its limit
if NEW:
    import random
    from features import image_store as st

    def held(s):
        """bytes alive because of the store: every buffer once, a joined one as far as it was written"""
        mem = {j.buf.data_ptr(): j.used() * j.buf.shape[1] * 2 for j in s.joined}
        for x in s.images.values():
            mem.setdefault(x.rows.untyped_storage().data_ptr(), x.rows.untyped_storage().nbytes())
        return sum(mem.values())

    def picture(i, rows, width=64):
        return st.Image(torch.full((rows, width), float(i), dtype=torch.bfloat16), (2, 2 * rows), None)

    def turn(s, ids, rows, width=64):
        """a prompt with the pictures `ids`; those the store does not have are made. (how many, the rows are right, the bytes of the buffer they lie in)"""
        have, made = [], 0
        for i in ids:
            x = s.get(i)
            if x is None:
                x, made = picture(i, rows(i), width), made + 1
                s.put(i, x)
            have.append(x)
        r = s.rows(list(ids), have)
        buf = next((j.used() * width * 2 for j in s.joined if j.buf.data_ptr() == r.untyped_storage().data_ptr()), r.numel() * 2)
        return made, torch.equal(r[:, 0], torch.cat([torch.full((rows(i),), float(i), dtype=torch.bfloat16) for i in ids])), buf
    M = 1 << 20
    s, most = st.ImageStore(8 * M), 0
    for k in range(60):  # a client that sends its last 20 pictures: at every turn the oldest is gone
        turn(s, range(k, k + 20), lambda i: 800)
        most = max(most, held(s))
    check("memory", f"60 turns with a window of 20 pictures: {most / M:.1f} MiB held at most (limit 8), {s.size / M:.1f} counted of {held(s) / M:.1f} at the end",
          most <= 8 * M and getattr(s, "size", 0) == held(s), (most / M, s.size / M, held(s) / M))
    s = st.ImageStore(8 * M)
    for k in range(1, 60):  # one conversation that grows
        made, right, _ = turn(s, range(k), lambda i: 300)
    check("memory", "a conversation that grows: only the new picture is made, one buffer is kept", made == 1 and right and len(s.joined) == 1 and held(s) == s.size, (made, len(s.joined), held(s), s.size))
    s, again = st.ImageStore(32 * M), 0
    for k in range(40):  # eight conversations in turn, more than are kept joined, with four pictures in common
        c = k % 8
        made, right, _ = turn(s, [0, 1, 2, 3] + [100 * (c + 1) + i for i in range(3 + k // 8)], lambda i: 500)
        again += made - (7 if k == 0 else 3 if k < 8 else 1) + (not right)
    check("memory", "eight conversations in turn: no picture is made twice", again == 0 and held(s) == s.size <= s.limit, (again, held(s), s.size))
    rnd, bad_at = random.Random(7), None
    for limit in (M // 2, 2 * M, 16 * M):
        s, talks = st.ImageStore(limit), [[] for _ in range(7)]
        for k in range(1500):
            t = rnd.choice(talks)
            what = rnd.random()
            if what < .5:
                t.append(rnd.randrange(60))
            elif what < .6 and t:
                t.pop(0)
            elif what < .7 and t:
                t[rnd.randrange(len(t))] = rnd.randrange(60)
            elif what < .75:
                t[:] = rnd.choice(talks)[:rnd.randrange(12)]
            del t[:-25]
            if not t:
                continue
            made, right, work = turn(s, t, lambda i: 1 + i * 7 % 40, 256)
            if not right or held(s) != s.size or s.size > max(limit, work):  # (work: the buffer that serves this prompt, perhaps a longer conversation's)
                bad_at = bad_at or (limit, k, right, held(s), s.size, work)
    check("memory", "4,500 random turns of seven conversations, three limits: right rows, what is counted is held, never over the limit but for the buffer in work", bad_at is None, bad_at)

# ---- /health's probe of a broken encoder beside a request
if NEW:
    v = vm.MistralVision(tmp, "cpu")
    v._load_host()
    import features.vision_mistral_pass as vp
    inside, go, block = threading.Event(), threading.Event(), vp.Pass.block

    def slow(self, i):
        inside.set()
        go.wait(5)
        block(self, i)
    vp.Pass.block = slow
    pic, res = data(Image.fromarray(np.random.default_rng(4).integers(0, 255, (560, 560, 3), dtype=np.uint8))), {}

    def request():
        try:
            res["rows"] = v.embed(pic)[1]
        except Exception as ex:
            res["error"] = ex
    a = threading.Thread(target=request)
    a.start()
    inside.wait(5)
    probe = []
    b = threading.Thread(target=lambda: probe.append(v.selftest()))
    b.start()
    b.join(0.5)
    go.set()
    a.join(20), b.join(20)
    vp.Pass.block = block
    want = vm.MistralVision(tmp, "cpu").embed(pic)[1]
    check("probe", "beside a request's pass the probe does not touch the cards: the request has its own rows, whole", "rows" in res and res["rows"].shape == want.shape and torch.equal(res["rows"], want),
          res.get("error") or res["rows"].shape)
    check("probe", "it says no then, and encodes when the cards are free", probe == [False] and v.selftest() is True, probe)
    v = Fake()
    real_pass = v.encode_pass
    v.encode_pass = lambda items: [r[:9] for r in real_pass(items)]
    try:
        v.embed(pic)
        got = "no error"
    except Exception as ex:
        got = str(ex)
    check("probe", "rows that are not the picture's are refused and not kept", "rows" in got and not v.store.images, (got, len(v.store.images)))

# ---- urls: the picture behind one may change
state = {"n": 0}


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        state["n"] += 1
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data(Image.new("RGB", (56, 56), (state["n"], 0, 0))))

    def log_message(self, *a):
        pass


s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=s.serve_forever, daemon=True).start()
u = f"http://127.0.0.1:{s.server_port}/now.png"
v = Fake()
x, y = expand(v, [1, IMG], [u]), None
y = expand(v, [1, IMG, 4], [u])
z = expand(v, [1, IMG], ["".join(list(u))])
if NEW:
    check("urls", "a conversation keeps the picture it began with, another request gets the one of now", list(x[0]) == list(y[0])[:-1] and list(z[0]) != list(x[0]) and state["n"] == 2, state)

if NEW:  # the rows behind a url have left the store: what is read then may be another picture
    from features.vision import content_ids
    import hashlib
    v = Fake()
    first = expand(v, [1, IMG], [u])
    old = data(Image.new("RGB", (56, 56), (state["n"], 0, 0)))
    v.store.images.clear(), v.store.joined.clear()
    again = expand(v, [1, IMG, 4], [u])
    now = data(Image.new("RGB", (56, 56), (state["n"], 0, 0)))
    ids_of = lambda d: list(content_ids(hashlib.sha256(d).digest(), 4))  # noqa: E731
    seen = lambda e: [t for t in e[0] if t >= 1 << 30]  # noqa: E731
    check("urls", "its rows left the store and the url shows another picture: the prompt has that one's ids and rows", seen(first) == ids_of(old) and seen(again) == ids_of(now) and not torch.equal(first[1], again[1]),
          (seen(again) == ids_of(old), seen(again) == ids_of(now)))
    as_file = expand(v, [1, IMG], [url(old)])
    check("urls", "the first picture sent as a file has its own rows", torch.equal(as_file[1], first[1]) and seen(as_file) == seen(first))
    k = state["n"]
    expand(v, [1, IMG, 4, 5], [u])
    check("urls", "the conversation goes on with the new one, nothing is read again", state["n"] == k)

# ---- several at once
v = Fake()
v.delay = 0.15
out = {}


def one(i):
    out[i] = expand(v, [1, IMG, 2], [url(data(Image.new("RGB", (112, 112), (i, 0, 77))))])


th = [threading.Thread(target=one, args=(i,)) for i in range(8)]
[t.start() for t in th]
[t.join() for t in th]
if NEW:
    check("passes", "eight requests at once share passes", sum(v.passes) == 8 and len(v.passes) <= 4, v.passes)
    check("passes", "each has its own rows", len({float(o[1][0, 0]) for o in out.values()}) == 8)
    v = Fake()
    expand(v, [1] + [IMG] * 6, [url(data(Image.new("RGB", (112, 112), (i, 0, 78)))) for i in range(6)])
    check("passes", "six small images of a request: one pass", v.passes == [6], v.passes)
    v = Fake()
    v.delay = 0.2
    same = url(data(Image.new("RGB", (112, 112), (200, 0, 79))))
    th = [threading.Thread(target=lambda: expand(v, [1, IMG], [same])) for _ in range(3)]
    [t.start() for t in th]
    [t.join() for t in th]
    check("passes", "the same new image in three requests at once: encoded once", sum(v.passes) == 1, v.passes)

# ---- bad files
v = Fake()
good = [url(data(Image.new("RGB", (56, 56), (i, 1, 1)))) for i in range(3)]
for name, bad in (("no picture", b"hello"), ("cut in half", data(Image.fromarray(np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8)))[:9000])):
    try:
        expand(v, [1] + [IMG] * 4, good[:2] + [url(bad)] + good[2:])
        check("bad", f"{name}: refused", False)
    except Exception as e:
        check("bad", f"{name}: the message says which image, and no address of an object", "image 3 of 4" in str(e) and "0x" not in str(e), str(e))
ok = expand(v, [1] + [IMG] * 3, good)
check("bad", "the good ones are read after it", ok[1].shape[0] == 12)

# ---- too long
v = Fake()
v.too_long = lambda ids: len(ids) > 50
r = expand(v, [1, IMG], [url(data(Image.new("RGB", (560, 560), (3, 3, 3))))])
check("long", "a prompt that is too long never reaches the encoder", not v.seen and len(r[0]) == 1 + 20 * 21 and r[1].shape[0] == 400, (len(v.seen), len(r[0])))

# ---- cards
if NEW:
    from features import vision_mistral_pass as vp
    P = vp.plan
    for grids, n in (([(110, 110)], 3), ([(56, 74)], 3), ([(56, 74)], 2), ([(26, 46)] * 10, 3), ([(110, 110), (4, 4)], 3), ([(2, 110)], 3), ([(40, 40), (90, 20), (8, 8), (30, 110)], 4)):
        parts = P(grids, n)
        whole = [sorted((a, b) for p in parts for i, a, b in p if i == k) for k in range(len(grids))]
        covers = all(w[0][0] == 0 and w[-1][1] == g[0] * g[1] and all(x[1] == y[0] for x, y in zip(w, w[1:])) for w, g in zip(whole, grids))
        rows = all(a % (2 * grids[i][1]) == 0 and b % (2 * grids[i][1]) == 0 for p in parts for i, a, b in p)
        most = max(sum(b - a for _, a, b in p) for p in parts) * n / sum(r * c for r, c in grids)
        check("cards", f"{len(grids)} image(s) of {grids[0]} on {n} cards: every patch once, cut behind two rows, fullest card {most:.2f} of its share", covers and rows and (most < 1.25 or grids == [(2, 110)]), parts)
    v = vm.MistralVision(tmp, "cpu")
    rng = np.random.default_rng(2)
    its = [v.preprocess(Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))) for h, w in ((700, 460), (300, 1100), (90, 60))]
    v._load_host()
    one = vp.Pass(v, its, [vp.Card("cpu")]).run()
    alone = [vp.Pass(v, [i], [vp.Card("cpu")]).run()[0] for i in its]
    check("cards", "images beside each other: the rows of each alone, bit for bit", all(torch.equal(a, b) for a, b in zip(one, alone)))
    whole = vp.Pass.block

    def deaf(self, i):  # (a pass whose cards do not hear of each other: the check below must see it)
        busy = self.cards
        self.cards = busy[:1]
        whole(self, i)
        for c in busy[1:]:
            self.cards = [c]
            whole(self, i)
        self.cards = busy
    vp.Pass.block = deaf
    r = vp.Pass(v, its[:1], [vp.Card("cpu") for _ in range(3)]).run()
    vp.Pass.block = whole
    far = float((r[0] - one[0]).abs().max() / one[0].abs().max())
    check("cards", f"without the exchange of K and V the rows are wrong (largest difference {far:.1e})", not far <= 1e-3, far)  # (what nobody wrote may also be no number)
    for n in (2, 3, 4):
        for what in (its, its[:1], [its[0]] * 5):
            r = vp.Pass(v, what, [vp.Card("cpu") for _ in range(n)]).run()
            ref = one if what is its else [one[0]] * len(what)
            far = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(r, ref))
            check("cards", f"{len(what)} image(s) on {n} devices: the rows of one device (largest difference {far:.1e})", far < 1e-5 and [x.shape for x in r] == [x.shape for x in ref], far)

# ---- turns with the engine: a card whose blocks take 25 ms behind launches that return at once
if NEW:
    import contextlib

    class Slow(vp.Pass):
        free = 0.0
        start = lambda self, c, parts: c.pieces.append(vp.Piece(0, 0, 256, 256, 16))  # noqa: E731
        leave = lambda self, c, p: torch.zeros(64, 8)  # noqa: E731
        wait = staticmethod(lambda events: [time.sleep(max(0, e - time.time())) for e in events])

        def block(self, i):
            Slow.free = max(time.time(), Slow.free) + 0.025

        @staticmethod
        def mark(c, stream=None):
            return Slow.free
    v = vm.MistralVision(tmp, "cpu")
    v.depth, held, card = 30, [], vp.Card("cpu")
    card.cuda, card.enc, card.copy = True, object(), object()

    @contextlib.contextmanager
    def gate():
        t = time.time()
        yield
        held.append(time.time() - t)
    v.gate, real_stream, torch.cuda.stream = gate, torch.cuda.stream, lambda s: contextlib.nullcontext()
    for busy in (True, False):
        v.busy = lambda busy=busy: busy
        held.clear()
        Slow(v, [(np.zeros((256, 588), np.float32), (16, 16))], [card]).run()
        card.clear()
        if busy:
            check("turns", f"the engine has work: it waits for one block of 25 ms at a time, not for all that are launched (longest {max(held) * 1e3:.0f} ms)", max(held) < 0.04 and len(held) == 32, held)
        else:
            check("turns", "it has none: the pass goes through in one turn", len(held) == 3, held)
    torch.cuda.stream = real_stream

# ---- the weights, read behind the start
real_make = torch.empty
torch.empty = lambda *a, pin_memory=False, **k: real_make(*a, **k)  # (no card here to pin memory for)
if NEW:
    from safetensors import safe_open
    truth = {}
    with safe_open(tmp + "/consolidated.safetensors", "pt") as f:
        for k in f.keys():
            truth[k] = f.get_tensor(k)

    def reader(open_):
        """an encoder whose weights are read ahead; open_[0]: a request is open"""
        v = vm.MistralVision(tmp, "cpu")
        v.cuda, v.dt, asked = True, torch.float16, []
        quiet = lambda: asked.append(1) or not open_[0]  # noqa: E731
        try:
            v.preload(quiet)
        except TypeError:  # (before: it asks nobody)
            v.preload()
        return v, asked

    def right(v):
        return v.whost is not None and all(torch.equal(v.whost[k].float().reshape(truth[k].shape), truth[k].to(torch.float16).float()) for k in truth)
    open_ = [True]
    v, _ = reader(open_)
    time.sleep(0.6)
    check("ahead", "a request is open: nothing is read", v.whost is None and (getattr(v, "loader", None) is None or v.loader.left == sum(x.numel() * 2 for x, _ in v.loader.blocks.values())), v.whost is not None)
    v.dt = torch.float16
    t = threading.Thread(target=v._load_host)
    t.start()
    t.join(10)
    check("ahead", "an image waits: all of it is read, the request still open", right(v))
    open_[0] = False
    v, _ = reader(open_)
    end = time.time() + 10
    while v.whost is None and time.time() < end:
        time.sleep(0.01)
    check("ahead", "nobody asks for anything: all of it is read, the same values", right(v))
    if hasattr(v, "loader"):
        from features import vision_mistral_load as vl
        steps, real_step, open_ = [], vl.Loader.step, [False]

        def step(self):
            steps.append(open_[0])
            if len(steps) == 5:
                open_[0] = True  # a request comes while the fifth step runs
            return real_step(self)
        vl.PIECE, vl.Loader.step = 4096, step
        v, _ = reader(open_)
        time.sleep(0.5)
        n = len(steps)
        open_[0] = False
        end = time.time() + 20
        while v.whost is None and time.time() < end:
            time.sleep(0.01)
        check("ahead", "a request comes in the middle: no step begins after the one in work; it goes on when it is quiet again", n == 5 and not any(steps) and right(v), (n, sum(steps), v.whost is None))
        vl.Loader.step = real_step
        l, m = (vl.Loader(tmp, vm.PREFIXES, lambda k: 0, torch.float16, vm.contextlib.nullcontext) for _ in range(2))
        while l.step():
            pass
        m.finish(3)
        (a, _), (b, blob) = l.result(), m.result()
        check("ahead", "step by step or at once: the same tensors", a.keys() == b.keys() == truth.keys() and all(torch.equal(a[k], b[k]) for k in a) and l.left == m.left == 0)
        n = sum(x.numel() for x in truth.values())
        check("ahead", "a block crosses in slices of at most what is pinned at once, one behind the other", [x[0] for x in blob[0]] == list(range(0, n, 2048)) and sum(x[1].numel() for x in blob[0]) == n and max(x[1].numel() for x in blob[0]) <= 2048)

        # host memory runs short in the middle: what was read goes back at once, without the garbage collector (the server freezes its start-up objects)
        import gc
        import weakref
        steps, mems, real_free, real_step = [], [], vm.free_host, vl.Loader.step

        def count(self):
            if not steps:
                mems.extend(weakref.ref(m) for m in {id(a[1]): a[1] for a in self.todo if a[0] == self.pin}.values())
            steps.append(1)
            return real_step(self)
        vm.free_host, vl.Loader.step = (lambda: 1 << 50 if len(steps) < 4 else 1), count
        gc.collect()
        gc.disable()
        try:
            v, _ = reader([False])
            end = time.time() + 5
            while (v.loader is not None or not steps) and time.time() < end:
                time.sleep(0.01)
            time.sleep(0.05)
            check("ahead", "host memory runs short in the middle: the part that was read is given back", len(steps) == 4 and v.loader is None and mems and not any(m() is not None for m in mems),
                  (len(steps), v.loader, len(mems), sum(m() is not None for m in mems)))
        finally:
            gc.enable()
            vm.free_host, vl.Loader.step = real_free, real_step
        # a step behind the start fails while an image waits for the weights: the image takes the loader over as it is, nobody empties it in its hands
        steps, ims, real_finish, open_ = [], [], vl.Loader.finish, [False]

        def failing(self):
            steps.append(1)
            if len(steps) == 4:
                ims.append(threading.Thread(target=lambda: ims.append(attempt(v))))
                ims[0].start()
                time.sleep(0.1)
                raise OSError("a step fails")
            return real_step(self)

        def attempt(v):
            try:
                v._load_host()
                return right(v)
            except Exception as ex:  # noqa: BLE001
                return repr(ex)

        def late(self, readers):
            time.sleep(0.1)  # (time for whoever would empty it now)
            return real_finish(self, readers)
        vl.Loader.step, vl.Loader.finish = failing, late
        v = vm.MistralVision(tmp, "cpu")
        v.cuda, v.dt = True, torch.float16
        v.preload(lambda: True)
        end = time.time() + 10
        while len(ims) < 2 and time.time() < end:
            time.sleep(0.01)
        vl.Loader.step, vl.Loader.finish = real_step, real_finish
        check("ahead", "a step fails behind the start while an image waits: the image has the right weights", ims[1:] == [True], ims[1:])
        turns = []

        @vm.contextlib.contextmanager
        def turn():
            turns.append(1)
            yield
        l = vl.Loader(tmp, vm.PREFIXES, lambda k: 0, torch.float16, turn)
        l.cuda, pins, real_register = True, sum(a[0] == l.pin for a in l.todo), getattr(vl, "register", None)
        vl.register = lambda p, n: None
        try:
            l.finish(3)
        except Exception as ex:  # noqa: BLE001  (before: every slice asks CUDA itself)
            turns = [ex]
        for x, _ in l.blocks.values():
            pass
        check("ahead", f"an image waits: {pins} slices are pinned in turns of four", pins > 8 and len(turns) == (pins + 3) // 4, (pins, len(turns), turns[:1]))
        l.drop() if hasattr(l, "drop") else None
        vl.register = real_register

        def refuse(self, *a):
            raise vl.NoPin("cudaHostRegister: error 801")
        vl.Loader.pin, real_pin, general = refuse, vl.Loader.pin, []
        real_pins, vl.Loader.pins = getattr(vl.Loader, "pins", None), refuse
        real_general, vm.MistralVision._read_host = vm.MistralVision._read_host, lambda self: general.append(1) or real_general_cpu(self)

        def real_general_cpu(self):
            self.cuda = False
            return real_general(self)
        v = vm.MistralVision(tmp, "cpu")
        v.cuda, v.dt = True, torch.float16
        v._load_host()
        check("ahead", "a system that does not register memory: the general way reads them", general == [1] and right(v) and v.loader is None and v.blob is None)
        vl.Loader.pin, vm.MistralVision._read_host, vl.Loader.pins = real_pin, real_general, real_pins
        from core.generator import Generator
        g = types.SimpleNamespace(asked_at=float("-inf"), queue=[], retry_q=[], jobs_ref=([], []), starting=None, ctrl=[], heads=None)
        q, seen = lambda: Generator.quiet(g), []  # noqa: E731
        seen.append(q())
        g.heads = types.SimpleNamespace(todo=["a system part"])
        seen.append(q())
        g.heads.todo = []
        g.jobs_ref = (["a reply"], [])
        seen.append(q())
        g.jobs_ref = ([], [])
        seen.append(q())  # (it has just ended)
        g.asked_at -= 11
        seen.append(q())
        g.asked_at = time.monotonic()  # Generator.prompt: a request came, it is in no list yet
        seen.append(q())
        del g.jobs_ref
        seen.append(q())
        check("ahead", "quiet: never asked; not while system parts wait, a reply is written, 10 s behind it or while a prompt is made, nor before the start is through", seen == [True, False, False, False, True, False, False], seen)
        ns = types.SimpleNamespace
        g = ns(engine=ns(resume=lambda s: None, step=lambda: [5]), cur_slot=0, in_start=True, beat=lambda *a: None, metrics=ns(step=lambda *a: None), count_refills=lambda: None, faults=lambda a: None)
        Generator.step_logprobs(g, ns(slot=0, finished=True), [], lambda *a: None)
        check("turns", "a step of a reply with log probabilities ends a start as well", g.in_start is False)
torch.empty = real_make

# ---- a pass beside a long prompt, and one that is computed again in bf16
if NEW:
    until, p = [0.0], vp.Pass(types.SimpleNamespace(dt=torch.float16, dim=32, heads=2, stand=lambda: time.time() < until[0]), [], [])
    t0 = time.time()
    for _ in range(8):  # eight pieces of another conversation's prompt, a step of a reply behind each
        until[0] = time.time() + 0.2
        p.after_them()
    waited = time.time() - t0
    check("turns", f"beside a long prompt a pass waits {vp.STAND} s for the others in all, not before every turn ({waited:.2f} s)", waited < vp.STAND + 0.15, waited)
    real = torch.cuda.stream, torch.cuda.Event
    torch.cuda.stream, torch.cuda.Event = lambda s: vm.contextlib.nullcontext(), lambda: types.SimpleNamespace(record=lambda s=None: None)
    mem = torch.arange(64, dtype=torch.float32).to(torch.float16)
    v = types.SimpleNamespace(dt=torch.float16, dim=32, heads=2, blob={0: [(0, mem)], 1: [(0, mem)]}, _block=lambda i: {"w": mem}, _at=lambda t, i: slice(0, 64))
    got = {}
    for dt in (torch.float16, torch.bfloat16):
        c = vp.Card("cpu")
        c.cuda, c.enc, c.copy = True, None, types.SimpleNamespace(wait_event=lambda e: None)
        c.kept, c.keep = {0: (mem, {"w": mem})}, frozenset((0, 1))
        c.flat = [torch.empty(64, dtype=dt) for _ in range(2)]
        c.buf = [{"w": f} for f in c.flat]
        p = vp.Pass(v, [], [c], dt)
        for i in (0, 1):
            p.fetch(c, i)
            got[dt, i] = c.next[0]["w"].dtype == dt and torch.equal(c.next[0]["w"].float(), mem.float())
        got[dt, "kept"] = {i: x[0].dtype for i, x in c.kept.items()} == ({0: torch.float16, 1: torch.float16} if dt == torch.float16 else {0: torch.float16})
    check("kept", "a pass in bf16 takes no block that stays in fp16, and leaves none", all(got.values()), got)
    torch.cuda.stream, torch.cuda.Event = real

# ---- the room of a pass: which cards, and whether the engine lends pages
if NEW:
    v = vm.MistralVision(tmp, "cpu")
    v.cards, v.more = [vp.Card("cuda:0")], [vp.Card("cuda:1"), vp.Card("cuda:2")]
    real_info, GB, asked, back = torch.cuda.mem_get_info, 1 << 30, [], []
    v._borrow = lambda need: asked.append("one")
    v.release = lambda: back.append(1)
    info = lambda free: lambda d: (int(free[torch.device(d).index] * GB), 24 * GB)  # noqa: E731
    for name, free, n, lends, want, loan in (
            ("a small image, room everywhere: one card", (3, 3, 3), 1104, True, [0], None),
            ("a medium one: two, the freest beside the encoder's own", (3, 2, 4), 4144, True, [0, 2], None),
            ("a large one: three", (3, 2, 4), 12100, True, [0, 2, 1], None),
            ("a large one, one card is full: the other two, no loan", (3, 0.1, 4), 12100, True, [0, 2], None),
            ("a small image, the encoder's card is full: another card, no loan", (0.1, 3, 2), 1104, True, [1], None),
            ("a medium one, all full: a loan on one card", (0.1, 0.1, 0.1), 4144, True, [0], "one"),
            ("a large one, all full: a loan on each", (0.1, 0.1, 0.1), 12100, True, [0, 1, 2], "all"),
            ("the same, the pool is in use on some card: a loan on one", (0.1, 0.1, 0.1), 12100, False, [0], "one")):
        torch.cuda.mem_get_info = info(free)
        v.borrow_on = lambda c, need, lends=lends, free=free: asked.append("all") or int(min(free) * GB) + (need if lends else 0)
        asked.clear()
        cards, lent = v._room([n])
        check("room", name, [c.dev.index for c in cards] == want and lent == (loan is not None) and asked[-1:] == ([loan] if loan else []), ([c.dev.index for c in cards], lent, asked))
    for name, free, gives, want in (
            ("pages went out, but one card shows less than was asked: they come back", (0.1, 0.1, 0.05), lambda need: need - (1 << 20), False),
            ("no page to lend, what lies free is enough only without the reserve of the card with the desktop: no", (0.9, 0.8, 0.9), lambda need: int(0.8 * GB), False),
            ("pages went out on every card: yes", (0.1, 0.1, 0.05), lambda need: need + int(0.05 * GB), True)):
        torch.cuda.mem_get_info, v.borrow_on = info(free), lambda c, need, gives=gives: gives(need)
        asked.clear(), back.clear()
        cards, lent = v._room([12100])
        check("room", name, len(cards) == (3 if want else 1) and len(back) == (not want) and lent, ([c.dev.index for c in cards], lent, back))
    torch.cuda.mem_get_info = info((3, 3, 3))
    v.tight, _ = True, asked.clear()
    cards, lent = v._room([1104])
    check("room", "after a card ran out of memory without a loan: always a loan", lent and asked == ["one"], (lent, asked))
    # a card that fails: the next try does without the others
    v = vm.MistralVision(tmp, "cpu")
    v.cuda, v.dt, v.cards, v.more = True, torch.bfloat16, [vp.Card("cuda:0")], [vp.Card("cuda:1"), vp.Card("cuda:2")]
    v.release, v._dev_drop, v._load_host, v._borrow = lambda: None, lambda: None, lambda: None, lambda need: None
    v.borrow_on = lambda c, need: 3 * GB
    tries, run = [], vp.Pass.run

    def broken_card(self):
        tries.append([c.dev.index for c in self.cards])
        if 1 in tries[-1]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return [torch.zeros((g[0] // 2) * (g[1] // 2), 3072) for _, g in self.items]
    vp.Pass.run = broken_card
    for name, free in (("with pages lent on all of them", (0.1, 0.1, 0.1)), ("beside the pool", (3, 3, 3))):
        torch.cuda.mem_get_info, v.alone, v.tight = info(free), 0.0, False
        tries.clear()
        try:
            r = v._safe(lambda: v.encode_pass([(np.zeros((12100, 588), np.float32), (110, 110))]), lambda: 1)
        except Exception as ex:
            r = ex
        check("room", f"another card fails, {name}: the retry takes the encoder's own card, the image is served", isinstance(r, list) and tries[0][:1] == [0] and len(tries[0]) == 3 and tries[1] == [0] and v.broken_at is None, (tries, r))
        v.encode_pass([(np.zeros((12100, 588), np.float32), (110, 110))])
        check("room", "and so do the images of the next minute", tries[2] == [0], tries)
    vp.Pass.run = run
    # weights that stay on the cards for a while
    v = vm.MistralVision(tmp, "cpu")
    v.cuda, v.dt, v.depth, v.keep_s = True, torch.float16, 30, 300
    v.cards, v.more = [vp.Card("cuda:2")], [vp.Card("cuda:0"), vp.Card("cuda:1")]
    two, zero, one = v.cards[0], *v.more
    MiB, BLOCK = 1 << 20, 104 << 20
    piece = torch.empty(BLOCK // 2, dtype=torch.float16, device="meta")  # (a block's size; nothing is allocated)
    v.blob = {i: [(0, piece)] for i in range(30)}
    v.shown = {two: False, zero: False, one: True}
    v._borrow, v.release = lambda need: None, lambda: None
    there = {two: 2273, zero: 1874, one: 973}  # MiB free after the start with the owner's profile
    held = lambda c: len(c.kept) * 104  # noqa: E731
    torch.cuda.mem_get_info = lambda d: ((there[next(c for c in (two, zero, one) if c.dev == torch.device(d))] - held(next(c for c in (two, zero, one) if c.dev == torch.device(d)))) * MiB, 24 * GB)
    emptied, real_empty, torch.cuda.empty_cache = [], torch.cuda.empty_cache, lambda: emptied.append(1)

    def image_of(n):
        """a pass as far as the memory goes: (its cards, what stays on 0, 1, 2)"""
        cards, lent = v._room([n])
        for c in cards:
            for i in c.keep:
                c.kept.setdefault(i, (piece, {}))
        return cards, (held(zero) // 104, held(one) // 104, held(two) // 104)
    free = lambda c: there[c] - held(c)  # noqa: E731
    need = lambda n: v.need_pass([n]) / MiB  # noqa: E731
    cards, kept = image_of(1104)
    check("kept", "a small image: blocks stay on its card only, beside the pass, its reserve and the engine's margin", cards == [two] and kept[:2] == (0, 0) and kept[2] >= 10 and free(two) >= max(768, need(1104) + 512) > free(two) - 104,
          (kept, free(two), need(1104)))
    check("kept", "which ones: spread over the pass", len(two.kept) == kept[2] and max(b - a for a, b in zip(sorted(two.kept), sorted(two.kept)[1:])) <= 4, sorted(two.kept))
    first = set(two.kept)
    cards, kept = image_of(4144)
    check("kept", "a medium one: on both of its cards, none on the card with the display", set(cards) == {two, zero} and kept[0] >= 5 and kept[1] == 0 and free(zero) >= max(768, need(4144) + 512) and set(two.kept) <= first, (kept, free(zero)))
    cards, kept = image_of(12100)
    check("kept", "a large one: what is too much leaves before the pass", all(free(c) >= need(12100) + 512 for c in cards) and emptied, (kept, [free(c) for c in cards], need(12100)))
    before = kept
    there[zero] -= 700
    cards, kept = image_of(1104)
    check("kept", "less memory on a card that is not used now: its blocks leave as far as they are too much", free(zero) >= 768 and 0 < kept[0] < before[0], (before, kept, free(zero)))
    there.update({two: 560, zero: 560, one: 560})
    cards, kept = image_of(4144)
    check("kept", "no room beside the pool: nothing stays, the engine lends", kept == (0, 0, 0), kept)
    there.update({two: 2273, zero: 1874, one: 973})
    real_sleep, time_now, v.used = vm.time.sleep, time.time, time.time()
    vm.time.sleep = lambda s: real_sleep(0.01)

    def watched(act):
        image_of(4144)
        v.used, had = time_now(), held(two) + held(zero)
        w = threading.Thread(target=v._watch, daemon=True)
        w.start()
        real_sleep(0.1)
        still = held(two) + held(zero) == had > 0
        act()
        real_sleep(0.3)
        return still, held(zero) // 104, held(two) // 104, w

    def later():
        v.used -= 301
    still, a0, a2, w = watched(later)
    check("kept", "five minutes without an image: all of it leaves, and the thread that looked ends", still and (a0, a2) == (0, 0) and not w.is_alive(), (still, a0, a2, w.is_alive()))
    still, a0, a2, w = watched(lambda: there.update({zero: there[zero] - 700}))
    check("kept", "another program takes memory on a card: the blocks leave that card at once, the other keeps its own", still and a0 == 0 and a2 > 0, (still, a0, a2))
    later()
    w.join(2)
    there.update({zero: 1874})
    v.turn.acquire()
    still, a0, a2, w = watched(later)
    check("kept", "never during a pass", still and a0 > 0 and a2 > 0 and w.is_alive(), (still, a0, a2))
    v.turn.release()
    w.join(2)
    for c in (two, zero):
        c.kept.clear()
    os.environ["QE_RESERVE_GB"] = "0.8,0.8,3"  # (cards 0, 1, 2; `two` is card 2)
    there.update({two: 5000, zero: 1874})
    v.used = time_now()
    cards, kept = image_of(1104)
    check("kept", "the user keeps 3 GB free on a card (QE_RESERVE_GB): the weights leave them", kept[2] > 0 and free(two) * MiB >= 3e9 > (free(two) - 104) * MiB, (kept, free(two)))
    still, a0, a2, w = watched(lambda: there.update({two: there[two] - 300}))
    check("kept", "and they leave when something else takes from these 3 GB", still and a2 == 0, (still, a0, a2))
    later()
    w.join(2)
    lists = {"3,": [3e9] * 3, "3": [3e9] * 3, "0.8,,3": [8e8, 0, 3e9], "0.8,2": [8e8, 2e9, 2e9]}  # what the engine keeps (common/vram_reserve.h), cards 0, 1, 2
    got = {}
    for s in lists:
        os.environ["QE_RESERVE_GB"] = s
        got[s] = [vm.keep_free(c) for c in (zero, one, two)]
    check("kept", "a comma at the end of QE_RESERVE_GB adds no card, an empty place in it is 0", got == {s: [max(vm.KEEP_FREE, x) for x in v] for s, v in lists.items()}, got)
    del os.environ["QE_RESERVE_GB"]
    there.update({two: 2273})
    v.keep_s = 0
    check("kept", "QE_VISION_KEEP_S=0: nothing stays", image_of(4144)[1] == (0, 0, 0))
    vm.time.sleep, torch.cuda.empty_cache = real_sleep, real_empty
    torch.cuda.mem_get_info = real_info

bad = 0
for g, (a, b) in tally.items():
    print(f"{g}: {a} of {b}")
    bad += b - a
print("PASS" if not bad else f"FAIL ({bad})")
sys.stdout.flush()
os._exit(1 if bad else 0)
