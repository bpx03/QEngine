"""The weights of Mistral 5's image encoder on their way from the files into pinned host memory (3.34 GB), in steps of some milliseconds that anybody may take.

Read in one go behind the server's start they disturbed what a user does first: a 110K prompt right after "ready" took 6.2 s instead of 5.1, and the turn behind
it 287 ms instead of 100. So the background takes one step at a time, with one thread, and only while nobody asks for anything (vision_mistral.py, preload); an
image that comes takes all that is left at once (finish). What cannot be cut, the files' headers and PyTorch's look for CUDA (40 and 50 ms), belongs to the start:
the constructor does it.

Pinning takes the driver's lock: a block's memory is ordinary memory, registered in slices under the driver gate. PyTorch's own pinned memory takes 15 to 22 ms
for one large tensor, a slice 4 to 8; both cross to a card equally fast."""
import concurrent.futures
import json
import mmap
import os

import torch

PIECE = 8 << 20  # bytes pinned at once; read and converted at once (about 5 ms each)
TURN = 4  # slices pinned in one turn of the driver gate when an image waits (one a turn: up to 400 turns, each behind a round of the running replies)
SLICE = 32768  # values converted at once by the background: from there on PyTorch would take all cores for it


class NoPin(RuntimeError):
    """This system does not register ordinary memory"""


def register(p, n):
    """Pins ordinary memory for every card"""
    e = torch.cuda.cudart().cudaHostRegister(p, n, 1)
    if int(e):
        raise NoPin(f"cudaHostRegister: error {int(e)}")


class Memory(mmap.mmap):
    """A block's memory. The tensors in it hold it; what was registered is given back before it goes"""
    pinned = ()

    def __del__(self):
        for p in self.pinned:
            torch.cuda.cudart().cudaHostUnregister(p)


class Loader:
    def __init__(self, model_dir, prefixes, block_of, dt, gate):
        """block_of(name) -> the number of a tensor's block. fits: every tensor is BF16 (else the general way reads them)"""
        self.dir, self.dt, self.gate, self.cuda = model_dir, dt, gate, torch.cuda.is_available()
        idx = json.load(open(os.path.join(model_dir, "consolidated.safetensors.index.json")))["weight_map"]
        names, head, plan = [k for k in idx if k.startswith(prefixes)], {}, {}
        for f in {idx[k] for k in names}:
            with open(os.path.join(model_dir, f), "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                head[f] = json.loads(fh.read(n)), 8 + n
        self.fits = all(head[idx[k]][0][k]["dtype"] == "BF16" for k in names)
        for k in sorted(names):
            h, base = head[idx[k]]
            a, b = h[k]["data_offsets"]
            plan.setdefault(block_of(k), []).append((k, h[k]["shape"], idx[k], base + a, b - a))
        self.blocks, self.todo, self.left = {}, [], 0  # block -> (its values bf16, its tensors); steps, the next one last; bytes that are not pinned yet
        for i, tensors in sorted(plan.items() if self.fits else ()):
            size, at = sum(t[4] for t in tensors), 0
            mem = Memory(-1, size)  # (no memory yet: a page comes with its first use)
            mem.pinned = []
            x = torch.frombuffer(mem, dtype=torch.bfloat16)
            self.blocks[i] = x, tensors
            self.left += size
            self.todo += [(self.pin, mem, x[a // 2:min(a + PIECE, size) // 2]) for a in range(0, size, PIECE)]
            for _, _, f, off, n in tensors:
                self.todo += [(self.read, x[(at + a) // 2:(at + min(a + PIECE, n)) // 2], f, off + a) for a in range(0, n, PIECE)]
                at += n
        self.todo.reverse()

    # ---- steps
    def pin(self, mem, x):
        self.pins([(mem, x)])

    def pins(self, some):
        """In one turn of the driver gate"""
        if self.cuda:
            with self.gate():
                for mem, x in some:
                    register(x.data_ptr(), x.numel() * 2)
                    mem.pinned.append(x.data_ptr())
        self.left -= sum(x.numel() * 2 for _, x in some)

    def read(self, x, f, off, alone=True):
        """alone: with this thread only"""
        part = memoryview(x.view(torch.uint8).numpy())
        with open(os.path.join(self.dir, f), "rb", buffering=0) as fh:
            fh.seek(off)
            while part:
                got = fh.readinto(part)
                if not got:
                    raise OSError(f"{f} ends before its tensors do")
                part = part[got:]
        if self.dt != torch.bfloat16:  # the same memory, the other type (what lies below 6e-5 keeps fewer bits)
            for y in x.split(SLICE) if alone else (x,):
                y.view(self.dt).copy_(y.clone())

    # ---- who takes them
    def step(self):
        """One step. False: there is none left"""
        if self.todo:
            f, *a = self.todo[-1]
            f(*a)
            self.todo.pop()
        return bool(self.todo)

    def finish(self, readers):
        """All that is left, at once"""
        with concurrent.futures.ThreadPoolExecutor(readers) as ex:
            jobs, pins = [], []
            while self.todo:
                f, *a = self.todo.pop()
                pins.append(a) if f == self.pin else jobs.append(ex.submit(f, *a, False))
            for i in range(0, len(pins), TURN):
                self.pins(pins[i:i + TURN])
            for j in jobs:
                j.result()

    def drop(self):
        """Not wanted any more: the memory goes back now. The steps hold it and this object itself, and the server freezes its start-up objects (gc.freeze): nobody else would let go of it"""
        self.todo, self.blocks = [], {}

    def result(self):
        """({name: tensor}, {block: [(values in front of it, pinned memory)]}): what crosses in one copy lies in one slice"""
        w, blob = {}, {}
        for i, (x, tensors) in self.blocks.items():
            x, at = x.view(self.dt), 0
            for k, shape, _, _, n in tensors:
                w[k] = x[at:at + n // 2].view(shape)
                at += n // 2
            blob[i] = [(a, x[a:a + PIECE // 2]) for a in range(0, x.numel(), PIECE // 2)]
        return w, blob
