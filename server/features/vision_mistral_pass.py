"""One pass of Mistral 5's image encoder: every image of a list through its 30 blocks, on one card or on several.

The weights stay in host memory; block after block crosses to each card, one ahead of its use, into two buffers. Small images wait for that
way, so all images that are there share a pass. Large ones wait for the computing, which several cards divide: whole images where that comes
out even, else the list of all patches is cut, and the cards exchange K and V of an image that a cut crosses. Every image is computed on
its own, whatever is beside it.

While the engine has work, pass and engine take turns (v.gate, the driver gate): blocks for a slice of time until the cards have finished them,
then a step of the engine. A request that starts makes several calls of the engine in a row; a turn between any two of them stretched a prompt of 95 ms
to 340, and every running reply stood still for it: so there is none from a start's first call to the next step of a reply (Pass.after_them). Side by side on a card both crawl: the engine's kernels are short and wait for each other across the cards, those here
are long (a prompt of 1,303 tokens took 1.04 s instead of 0.08, two replies stood still for it). Where the room comes from: vision_mistral.py."""
import contextlib
import time

import torch
import torch.nn.functional as F

EPS = 1e-5
CH = 1024  # patches at once at the start and the end of a pass: fp32 copies of them all would take more room than any block
ROWS = 1024  # rows of a product, about (chunks). 2,048 are 10 % faster (113 for 101 TFLOPS), but cuBLAS then rounds otherwise: the image's rows lie 12 % farther from fp32's
CALL = 4  # chunks of an attention call: 1,024 queries are 256 blocks for the 82 SMs of a card, so the last round of blocks runs nearly empty
LEAD = 3  # blocks that are launched ahead of the one that runs
SLICE = 0.012, 0.03, 0.1  # seconds of a turn beside the engine: as long as its last step took, at least the first; at most the second while replies are being written, else the third
STAND = 0.4  # seconds that a pass waits for such steps in all: a reply may wait itself, for the pages the pass has borrowed; a long prompt alone has none, and one that is read in
# pieces beside a reply has one behind every piece: a pass that waited before every turn took 5 s there instead of 0.9
EVEN = 1.2  # whole images on every card, if the fullest has at most this many times its share
SCALE = 32.0  # of the last block's FFN gate product in fp16: the last block's output reaches 267,000 (65,504 is fp16's limit), every other product stays below 500; a power of two, so nothing is rounded


class Card:
    """A device of the encoder: its streams stay, what a pass allocates goes with clear()"""

    def __init__(self, dev):
        self.dev = torch.device(dev)
        self.cuda = self.dev.type == "cuda"
        self.enc = self.copy = None
        self.kept = {}  # block -> (its weights here, the same by name): they stay between passes, only in memory that nobody else wants (vision_mistral.py, _keep)
        self.keep = frozenset()  # the blocks that this pass leaves here
        self.links = {}  # another card -> (a stream there, one here) for what comes from it
        self.clear()

    def clear(self):
        self.w, self.flat, self.buf, self.free, self.pieces, self.next, self.whole = None, None, None, [None, None], [], None, None
        self.sent = []  # events: others have copied this card's K and V of the block

    def drop(self):
        """The pass's memory back to the driver (under the gate: empty_cache synchronizes the card)"""
        for st in (self.enc, self.copy, *(x for l in self.links.values() for x in l)):
            try:
                if st is not None:
                    st.synchronize()
            except Exception:
                pass
        self.clear()


class Piece:
    """Patches [a, b) of image i on one card. x: their residual; k, v: of the whole image, None: the card's own buffer serves; norm: 1 / rms of its rows in this block, by chunk"""
    __slots__ = ("i", "a", "b", "n", "pw", "x", "turn", "k", "v", "norm")

    def __init__(self, i, a, b, n, pw):
        self.i, self.a, self.b, self.n, self.pw, self.x, self.turn, self.k, self.v = i, a, b, n, pw, None, None, None, None


def chunks(m):
    """[(first row, end)] of m rows, about ROWS each, none much shorter than the others"""
    n = -(-m // max(1, round(m / ROWS)))
    return [(a, min(m, a + n)) for a in range(0, m, n)]


def spread(n, depth):
    """n of the blocks, evenly: while a kept one is computed the next one that is not crosses"""
    return frozenset(depth * k // n for k in range(n)) if n else frozenset()


def plan(grids, cards):
    """[[(image, first patch, end)] per card] for images of grids [(rows, cols)]"""
    ns = [r * c for r, c in grids]
    if cards == 1:
        return [[(i, 0, n) for i, n in enumerate(ns)]]
    out, load = [[] for _ in range(cards)], [0] * cards
    for i in sorted(range(len(ns)), key=lambda i: -ns[i]):
        c = load.index(min(load))
        out[c].append((i, 0, ns[i]))
        load[c] += ns[i]
    if max(load) * cards <= EVEN * sum(ns):
        return [sorted(p) for p in out]
    out, at, total = [[] for _ in range(cards)], 0, sum(ns)
    for i, (r, c) in enumerate(grids):  # in order; a cut lies behind an even number of patch rows: the merger takes two
        done = 0
        for k in range(cards):
            end = min(ns[i], max(done, round((total * (k + 1) / cards - at) / (2 * c)) * 2 * c)) if k + 1 < cards else ns[i]
            if end > done:
                out[k].append((i, done, end))
                done = end
        at += ns[i]
    return out


class Pass:
    def __init__(self, v, items, cards, dt=None):
        """v: MistralVision (weights, sizes, gate). dt: of the products, if not the weights' own"""
        self.v, self.items, self.cards = v, items, cards
        self.dt, self.D, self.nh = dt or v.dt, v.dim, v.heads
        self.hd = self.D // self.nh
        self.half = self.dt == torch.float16
        self.patience = STAND

    def after_them(self):
        """Before a turn: nobody waits behind a start or a prompt in work (v.stand)"""
        t0 = time.time()
        while self.v.stand() and time.time() - t0 < self.patience:
            time.sleep(0.0005)
        self.patience = max(0.0, self.patience - (time.time() - t0))

    @contextlib.contextmanager
    def turn(self):
        self.after_them()
        with self.v.gate():
            yield

    @torch.no_grad()
    def run(self):
        """[rows of each image, on the host]"""
        cards, v = self.cards, self.v
        new = [c for c in cards if c.cuda and c.enc is None]
        if new:
            with v.gate():  # [m5-1c-first-image-stop] never beside a step: PyTorch makes 32 streams at once, the driver may wait for an idle card and hold its lock meanwhile
                for c in new:
                    c.enc, c.copy = torch.cuda.Stream(c.dev), torch.cuda.Stream(c.dev)
        with contextlib.ExitStack() as st:
            for c in cards:
                if c.cuda:
                    st.enter_context(torch.cuda.stream(c.enc))
            with self.turn():
                for c, parts in zip(cards, plan([g for _, g in self.items], len(cards))):
                    self.start(c, parts)
            done, i, each = [], 0, SLICE[2]  # each: seconds of a block beside the engine; a launch returns at once, so the clock alone sees a turn's length too late
            while i < v.depth:
                self.after_them()
                asked = time.time()
                with self.turn():
                    begun, first = time.time(), i
                    turn = min(SLICE[1 if v.busy() > 1 else 2], max(SLICE[0], begun - asked))
                    while i < v.depth:
                        self.block(i)
                        done.append([self.mark(c) for c in cards if c.cuda and c.pieces])
                        if v.keep is not None and i in (0, v.depth - 1):
                            v.keep["enc" if i else "l0"] = cards[0].pieces[0].x.float().cpu().clone()  # (the residual reaches ~7e4: fp32, never fp16)
                        i += 1
                        if len(done) >= LEAD:
                            self.wait(done[-LEAD])
                        if v.busy() and max(time.time() - begun, (i - first) * each) >= turn:
                            self.wait(done[-1])
                            each = (time.time() - begun) / (i - first)
                            break
            with self.turn():
                out = sorted(((p.i, p.a, self.leave(c, p)) for c in cards for p in c.pieces), key=lambda x: x[:2])
                last = [self.mark(c) for c in cards if c.cuda and c.pieces]
            self.wait(last)
            rows = [[] for _ in self.items]
            for i, _, x in out:
                rows[i].append(x.cpu())
            return [r[0] if len(r) == 1 else torch.cat(r) for r in rows]

    @staticmethod
    def wait(events):
        for e in events:
            e.synchronize()

    @staticmethod
    def mark(c, stream=None):
        e = torch.cuda.Event()
        e.record(stream or c.enc)
        return e

    # ---- weights
    def start(self, c, parts):
        """Memory of the pass on card c, the first block on its way, the patches of its pieces embedded"""
        v = self.v
        c.pieces = [Piece(i, a, b, self.items[i][0].shape[0], self.items[i][1][1]) for i, a, b in parts]
        if not c.pieces:
            return
        if not c.cuda:
            c.w = v.whost
        elif v.blob is None:
            c.w = {k: t.to(c.dev, non_blocking=True) for k, t in v.small().items()}
            c.buf = [{k: torch.empty_like(t, device=c.dev) for k, t in v._block(0).items()} for _ in range(2)]
        else:  # each block is one piece here, a few on the host
            size = lambda i: sum(m.numel() for _, m in v.blob[i])  # noqa: E731
            small = self.cross(torch.empty(size(-1), dtype=self.dt, device=c.dev), -1)
            c.w = {k: small[v._at(t, -1)].view(t.shape) for k, t in v.small().items()}
            c.flat = [torch.empty(size(0), dtype=self.dt, device=c.dev) for _ in range(2)]
            c.buf = [{k: f[v._at(t, 0)].view(t.shape) for k, t in v._block(0).items()} for f in c.flat]
        self.fetch(c, 0)
        f = v.theta ** (-torch.arange(0, self.hd, 2, dtype=torch.float64, device=c.dev) / self.hd)
        for p in c.pieces:
            x = torch.from_numpy(self.items[p.i][0][p.a:p.b]).to(c.dev, self.dt) @ c.w["vision_encoder.patch_conv.weight"].t()
            p.x = torch.empty(p.b - p.a, self.D, device=c.dev, dtype=torch.float32)  # the residual
            for s in range(0, p.b - p.a, CH):  # (at once it takes four times the residual, more than any block does)
                p.x[s:s + CH] = rms(x[s:s + CH], c.w["vision_encoder.ln_pre.weight"])
            k = torch.arange(p.a, p.b, device=c.dev)
            ang = torch.cat([(k // p.pw)[:, None].double() * f[0::2], (k % p.pw)[:, None].double() * f[1::2]], -1)
            p.turn = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]  # [b - a, 1, hd / 2]
            if self.half:
                p.turn = torch.complex(*p.turn)
        new = lambda n: torch.empty(n, self.nh, self.hd, device=c.dev, dtype=self.dt)  # noqa: E731
        most = max((p.n for p in c.pieces if p.b - p.a == p.n), default=0)
        c.whole = (new(most), new(most)) if most else None
        for p in c.pieces:
            if p.b - p.a < p.n:
                p.k, p.v = new(p.n), new(p.n)

    def cross(self, to, i):
        """Block i from the host into `to`, on the current stream"""
        for at, mem in self.v.blob[i]:
            to[at:at + mem.numel()].copy_(mem, non_blocking=True)
        return to

    def fetch(self, c, i):
        """Block i into the card's buffer i % 2, on the copy stream, or into memory of its own if it stays here; nothing, if it is here"""
        if not c.cuda:
            c.next = self.v._block(i), None
            return
        same = self.dt == self.v.dt  # (computed again in another type: the blocks that stay are of the weights' own)
        if i in c.kept and same:
            c.next = c.kept[i][1], None
            return
        if i in c.keep and same and c.flat is not None:
            with torch.cuda.stream(c.copy):
                own = torch.empty_like(c.flat[0])
                self.cross(own, i)
            c.kept[i] = own, {k: own[self.v._at(t, i)].view(t.shape) for k, t in self.v._block(i).items()}
            c.next = c.kept[i][1], self.mark(c, c.copy)
            return
        with torch.cuda.stream(c.copy):
            if c.free[i % 2] is not None:
                c.copy.wait_event(c.free[i % 2])
            if c.flat is not None:
                self.cross(c.flat[i % 2], i)
            else:
                for k, t in self.v._block(i).items():
                    c.buf[i % 2][k].copy_(t, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(c.copy)
        c.next = c.buf[i % 2], ev

    # ---- a block
    def block(self, i):
        self.last = i == self.v.depth - 1
        busy, w = [c for c in self.cards if c.pieces], {}
        for c in busy:
            w[c], ev = c.next
            if ev is not None:
                c.enc.wait_event(ev)
            if i + 1 < self.v.depth:
                self.fetch(c, i + 1)
            while c.sent:
                c.enc.wait_event(c.sent.pop())
            for p in c.pieces:
                if p.k is not None:
                    self.keys(p, w[c], p.k[p.a:p.b], p.v[p.a:p.b])
        self.exchange(busy)
        for c in busy:
            for p in c.pieces:
                if p.k is not None:
                    self.rest(p, w[c], p.k, p.v)
                else:
                    k, v = c.whole[0][:p.n], c.whole[1][:p.n]
                    self.keys(p, w[c], k, v)
                    self.rest(p, w[c], k, v)
            if c.cuda:
                c.free[i % 2] = self.mark(c)

    def exchange(self, busy):
        """The other cards' part of K and V of the images that a cut crosses. PyTorch orders a copy between two cards behind the current streams
        of both: on the encoder's own ones they would run one after the other, so every pair of cards has two for itself"""
        cross = [(c, p, o, q) for c in busy for p in c.pieces if p.k is not None for o in busy if o is not c for q in o.pieces if q.i == p.i]
        ready = {c: self.mark(c) for c in {x[0] for x in cross} if c.cuda}  # its own part is there, and nobody reads the last block's any more
        for c, p, o, q in cross:
            with contextlib.ExitStack() as st:
                if c.cuda:
                    if o not in c.links:
                        c.links[o] = torch.cuda.Stream(o.dev), torch.cuda.Stream(c.dev)
                    there, here = c.links[o]
                    there.wait_event(ready[o])
                    here.wait_event(ready[c])
                    st.enter_context(torch.cuda.stream(there))
                    st.enter_context(torch.cuda.stream(here))
                p.k[q.a:q.b].copy_(q.k[q.a:q.b], non_blocking=True)
                p.v[q.a:q.b].copy_(q.v[q.a:q.b], non_blocking=True)
            if c.cuda:
                c.enc.wait_event(self.mark(c, here))
                o.sent.append(self.mark(o, there))

    def rope(self, t, turn, s):
        t = t.float().view(t.shape[0], self.nh, self.hd)
        if self.half:
            return torch.view_as_real(torch.view_as_complex(t.view(t.shape[0], self.nh, -1, 2)) * turn[s:s + t.shape[0]]).view_as(t).to(self.dt)
        a, b = t[..., 0::2], t[..., 1::2]
        c, d = turn[0][s:s + t.shape[0]], turn[1][s:s + t.shape[0]]
        return torch.stack([a * c - b * d, a * d + b * c], -1).reshape(t.shape[0], self.nh, self.hd).to(self.dt)

    def scale(self, x):
        """1 / rms of each row"""
        n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)  # (one kernel that only reads; the square and its mean are two and write as much as they read)
        return torch.rsqrt(n * n / self.D + EPS)

    def normed(self, x, s, g):
        """x * s * g in the products' type, without a copy in fp32 of the result"""
        return torch.mul(x * s, g, out=torch.empty(x.shape, device=x.device, dtype=self.dt))

    def keys(self, p, b, k, v):
        """K and V of the piece's patches; their norms are kept for Q"""
        p.norm = {}
        for s, e in chunks(p.b - p.a):
            p.norm[s] = self.scale(p.x[s:e])
            h = self.normed(p.x[s:e], p.norm[s], b["attention_norm.weight"])
            k[s:e] = self.rope(h @ b["attention.wk.weight"].t(), p.turn, s)
            v[s:e] = (h @ b["attention.wv.weight"].t()).view(-1, self.nh, self.hd)

    def rest(self, p, b, k, v):
        """The attention of the piece's patches over the whole image, their output projection and FFN, in place. What is added to the residual is converted, scaled and
        added by one kernel (add_)"""
        x, D, all_ = p.x, self.D, chunks(p.b - p.a)
        kt, vt = k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        for call in (all_[i:i + CALL] for i in range(0, len(all_), CALL)):
            s0 = call[0][0]
            q = torch.empty(call[-1][1] - s0, self.nh, self.hd, device=x.device, dtype=self.dt)
            for s, e in call:
                h = self.normed(x[s:e], p.norm[s], b["attention_norm.weight"])
                q[s - s0:e - s0] = self.rope(h @ b["attention.wq.weight"].t(), p.turn, s)
            att = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kt, vt)[0].transpose(0, 1)
            for s, e in call:
                y = x[s:e]
                y.add_(att[s - s0:e - s0].reshape(-1, D) @ b["attention.wo.weight"].t())
                h = self.normed(y, self.scale(y), b["ffn_norm.weight"])
                g, r = F.silu(h @ b["feed_forward.w1.weight"].t(), inplace=True), h @ b["feed_forward.w3.weight"].t()
                if self.half and self.last:
                    y.add_(g.mul_(r.div_(SCALE)) @ b["feed_forward.w2.weight"].t(), alpha=SCALE)
                else:
                    y.add_(g.mul_(r) @ b["feed_forward.w2.weight"].t())

    def leave(self, c, p):
        """The merger and the adapter: the rows for the language model, bf16 on a card (the engine's image table is bf16)"""
        v, w, D, m = self.v, c.w, self.D, self.v.merge
        ph, pw = (p.b - p.a) // p.pw, p.pw
        out = torch.empty((ph // m) * (pw // m), w["vision_language_adapter.w_out.weight"].shape[0], device=c.dev, dtype=self.dt)
        g4 = p.x.view(ph // m, m, pw // m, m, D)
        step = max(1, CH // (pw // m * m * m))
        for r0 in range(0, ph // m, step):  # merged rows in chunks
            r1 = min(ph // m, r0 + step)
            t = rms(g4[r0:r1], w["pre_mm_projector_norm.weight"])  # [r, m, c, m, D]
            t = t.permute(0, 2, 4, 1, 3).reshape(-1, D * m * m).to(self.dt)  # element d * 4 + a * 2 + b
            t = t @ w["patch_merger.merging_layer.weight"].t()
            t = F.gelu(t @ w["vision_language_adapter.w_in.weight"].t(), approximate="tanh" if v.gelu_tanh else "none")
            out[r0 * (pw // m):r1 * (pw // m)] = t @ w["vision_language_adapter.w_out.weight"].t()
        return out.to(torch.bfloat16) if c.cuda else out


def rms(x, g):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * g.float()
