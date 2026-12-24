"""The images of a conversation come back with every turn, up to a hundred of them. This store makes the old ones free, with
features/image_names.py, which knows an image by its source: its prompt ids and rows are kept by its digest, and the rows of a conversation
lie one behind the other in one buffer that only grows at its end. So a turn without a new image decodes, hashes, joins and copies nothing.

No model here: features/vision_mistral.py makes the rows. Any thread."""
import collections
import threading

import torch

JOINED = 4  # conversations whose rows are kept joined


class Image:
    """rows: bf16 [n, width] on the host; grid: of its patches; run: its prompt ids as an array('i'). The store's own: home, the Joined whose buffer
    the rows lie in (None: memory of their own); tick, of its last use"""
    __slots__ = ("rows", "grid", "run", "home", "tick")

    def __init__(self, rows, grid, run):
        self.rows, self.grid, self.run, self.home, self.tick = rows, grid, run, None, 0

    def bytes(self):
        return self.rows.numel() * self.rows.element_size()


class Joined:
    """The rows of `names` (digests), one image behind the other in buf; ends[i]: the row behind image i"""
    __slots__ = ("names", "ends", "buf", "tick")

    def __init__(self, buf):
        self.names, self.ends, self.buf, self.tick = [], [], buf, 0

    def used(self):
        return self.ends[-1] if self.ends else 0

    def bytes(self):  # (what lies behind the used rows was never written: no memory)
        return self.used() * self.buf.shape[1] * self.buf.element_size()

    def at(self, i):
        return self.buf[self.ends[i - 1] if i else 0:self.ends[i]]

    def add(self, name, rows):
        a = self.used()
        self.buf[a:a + rows.shape[0]].copy_(rows)
        self.names.append(name)
        self.ends.append(a + rows.shape[0])


class ImageStore:
    """size: the bytes that are really held, the joined buffers and the images with memory of their own. A slice of a buffer keeps all of it alive, so
    a buffer that is given up takes no image with it: those that lie only there get memory of their own, or leave too. The limit gives way only
    to the conversation in work, and to rows that a running request still has."""

    def __init__(self, limit):
        self.limit, self.size, self.tick = limit, 0, 0
        self.images = collections.OrderedDict()  # digest -> Image, the latest used last
        self.joined = []  # Joined, in no order
        self.mu = threading.Lock()

    # ---- its rows
    def get(self, dg):
        with self.mu:
            v = self.images.get(dg)
            if v is not None:
                self._used(dg, v)
            return v

    def put(self, dg, image):
        with self.mu:
            self._used(dg, image)
            self._fit()

    # ---- under mu
    def _used(self, dg, v):
        """v is the latest used image, and its buffer the latest used one; an image that has left meanwhile is back"""
        self.tick += 1
        v.tick = self.tick
        old = self.images.get(dg)
        if old is not v:
            if old is not None and old.home is None:
                self.size -= old.bytes()
            if v.home is not None and v.home not in self.joined:
                v.rows, v.home = v.rows.clone(), None  # (of a buffer that was given up)
            if v.home is None:
                self.size += v.bytes()
            self.images[dg] = v
        self.images.move_to_end(dg)
        if v.home is not None:
            v.home.tick = self.tick

    def _leave(self, j, keep):
        """The buffer j is given up. Its images that lie in another one too stay there; the rest get memory of their own (keep) or leave"""
        self.joined.remove(j)
        self.size -= j.bytes()
        for dg in j.names:
            v = self.images.get(dg)
            if v is None or v.home is not j:
                continue
            o = next((o for o in self.joined if dg in o.names), None)
            if o is not None:
                v.rows, v.home = o.at(o.names.index(dg)), o
            elif keep:
                v.rows, v.home = v.rows.clone(), None
                self.size += v.bytes()
            else:
                del self.images[dg]

    def _fit(self):
        """Down to the limit: what was not used for the longest time leaves, an image with memory of its own or a buffer; never the last used"""
        while self.size > self.limit:
            dg, v = next(((d, v) for d, v in self.images.items() if v.home is None and v.tick != self.tick), (None, None))
            j = min((j for j in self.joined if j.tick != self.tick), key=lambda j: j.tick, default=None)
            if v is not None and (j is None or v.tick < j.tick):
                del self.images[dg]
                self.size -= v.bytes()
            elif j is not None:
                self._leave(j, False)
            else:
                return

    # ---- the rows of a prompt
    def rows(self, names, images):
        """The rows of all images of a prompt, in its order, contiguous. Nobody writes into them: what a longer prompt adds lies behind"""
        with self.mu:
            for dg, v in zip(names, images):
                self._used(dg, v)
            if len(names) == 1:
                return images[0].rows
            best, n, full = None, 0, None
            for j in self.joined:
                k = next((i for i, (a, b) in enumerate(zip(j.names, names)) if a != b), min(len(j.names), len(names)))
                if k > n:
                    best, n = j, k
            total = sum(v.rows.shape[0] for v in images)
            if best is not None and n < len(names) and (n < len(best.names) or total > best.buf.shape[0]):
                full = best if n == len(best.names) else None
                best = None  # it goes on with another image, or is full
            if best is None:
                w = images[0].rows
                best, n = Joined(torch.empty((2 * total, w.shape[1]), dtype=w.dtype)), 0  # (host memory that nobody has written takes no room)
                self.joined.append(best)
            for dg, v in zip(names[n:], images[n:]):
                best.add(dg, v.rows)
                self.size += v.bytes()
                if self.images.get(dg) is v:  # the image itself is kept there from now on, not twice
                    if v.home is None:
                        self.size -= v.bytes()
                    v.rows, v.home = best.at(len(best.names) - 1), best
            self.tick += 1  # (a buffer that a picture has just left is not the latest used one)
            best.tick = self.tick
            if full is not None:  # all of it lies in the new one
                self._leave(full, True)
            while len(self.joined) > JOINED:
                self._leave(min(self.joined, key=lambda j: j.tick), True)
            self._fit()
            return best.buf[:total]
