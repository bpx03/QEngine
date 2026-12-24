"""The system parts (system prompt and tools) of the last conversations are read again after a server start, while nobody asks for
anything, so that the first prompt of a session goes on behind them ([srv-read-ahead]).

- Kept on disk: the token ids of the last KEEP system parts of MIN tokens and more, in ~/.cache/qengine/heads, readable by the
  owner only. Never a message of a conversation, no K/V. QE_READ_AHEAD=0: nothing is written, nothing is read.
- A request goes first: the reading stops after the piece in work (PIECE rows) and goes on when nobody has asked for IDLE_S. What was
  read until then is kept, a prompt that starts the same way goes on from there.
- The engine sees the start of a prompt whose system part it has to keep, given up behind that part: it leaves the entry that the
  first conversation with it leaves, so later prompts start at the same place, in the same groups of rows, as without this.
"""
import array
import base64
import collections
import hashlib
import json
import os
import threading
import time

from core.runtime import diag
from features.steering import DEFAULT as STEER_DEFAULT

KEEP, MIN, PIECE = 3, 4096, 4096
START_S, IDLE_S = 0.5, 10.0
WRITE_S = 60.0          # a new order alone is written at most once in so many seconds
BEHIND = 2              # tokens behind the system part that go along: the engine keeps a state only in front of a prompt's end


def path_of(model, name):
    """The file of this model with this chat format"""
    key = hashlib.sha256(f"{os.path.realpath(model)}\n{name}".encode()).hexdigest()[:12]
    return os.path.join(os.path.expanduser("~/.cache/qengine/heads"), key + ".json")


def load(path):
    """[array of ids], the last used first; anything unreadable: none"""
    try:
        with open(path) as f:
            d = json.load(f)
        out = [array.array("i", base64.b64decode(x)) for x in d["heads"]] if d.get("v") == 1 else []
        return [a for a in out if len(a) >= MIN][:KEEP]
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return []


def save(path, heads):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = f"{path}.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"v": 1, "heads": [base64.b64encode(a.tobytes()).decode() for a in heads]}, f)
    os.replace(tmp, path)


class ReadAhead:
    def __init__(self, gen, path, vocab=0):
        self.gen, self.path, self.lock = gen, path, threading.Lock()
        self.heads = collections.OrderedDict()   # sample -> ids; the last used one is last
        for a in reversed(load(path)):
            if not vocab or max(a) < vocab:
                self.heads[self.sample(a, len(a) - BEHIND)] = a
        self.todo = list(reversed(self.heads))   # samples still to read
        self.asked, self.written, self.timer = None, 0.0, None

    @staticmethod
    def sample(ids, n):
        """What tells one system part from another without going over all of it"""
        return (n, *ids[:n:max(1, n // 61)], *ids[n - 3:n])

    def seen(self, ids):
        """A request's prompt (Generator.prompt): its system part is the last used one"""
        n = getattr(ids, "hint", 0) or 0
        if n < MIN or len(ids) < n + BEHIND:
            return
        k = self.sample(ids, n)
        with self.lock:
            if k in self.todo:                   # this request reads it
                self.todo.remove(k)
            new = k not in self.heads
            if not new and next(reversed(self.heads)) == k:
                return
            self.heads[k] = self.heads.pop(k) if not new else array.array("i", ids[:n + BEHIND])
            while len(self.heads) > KEEP:
                self.heads.popitem(last=False)
            if self.timer is None:
                wait = 1.0 if new else max(1.0, self.written + WRITE_S - time.monotonic())
                self.timer = threading.Timer(wait, self.write)
                self.timer.daemon = True
                self.timer.start()

    def write(self):
        with self.lock:
            self.timer, self.written, heads = None, time.monotonic(), list(reversed(self.heads.values()))
        try:
            save(self.path, heads)
        except OSError as ex:                    # (a read-only home: the next start reads nothing ahead)
            print(f"[read-ahead] the system parts are not kept: {ex}", flush=True)

    def request(self):
        """A request came in; its prompt is made next (the reading stops already here)"""
        self.asked = time.monotonic()

    # ---- after the start
    def start(self):
        if self.todo:
            threading.Thread(target=self.run, name="read-ahead", daemon=True).start()

    def quiet(self):
        g = self.gen
        now, active, prefills = time.monotonic(), *g.jobs_ref
        return not (g.queue or g.retry_q or active or prefills or g.ctrl) and (self.asked is None or now - self.asked >= IDLE_S)

    def run(self):
        time.sleep(START_S)
        t0, rows, n, busy = time.monotonic(), 0, 0, 0.0
        while self.todo and not self.gen.stopping:
            if not self.quiet():
                time.sleep(0.25)
                continue
            with self.lock:
                k = self.todo[0] if self.todo else None
                ids = self.heads.get(k)
                if ids is None:                  # (pushed out by newer ones)
                    self.todo = [x for x in self.todo if x != k]
                    continue
            out = {}
            self.gen.run_on_engine(lambda: self.read(ids, out))
            rows, busy, n = rows + out.get("rows", 0), busy + out.get("s", 0.0), n + (out.get("end") == "done")
            if out.get("end") == "asked" and out.get("rows"):
                print(f"[read-ahead] given up for a request after {out['rows']} tokens in {out['s']:.2f} s (they stay known)", flush=True)
            if out.get("end") != "asked":        # done, or refused: not again
                with self.lock:
                    self.todo = [x for x in self.todo if x != k]
        if n:
            print(f"[read-ahead] the system parts of the last conversations, {n} of them, {rows} tokens, read in {busy:.1f} s of the {time.monotonic() - t0:.0f} s since the start", flush=True)

    def read(self, ids, out):
        """On the scheduler's thread, nothing else runs. out: rows, s, end = done / asked (a request came) / refused"""
        g, e, slot, t, asked = self.gen, self.gen.engine, None, time.monotonic(), self.asked
        n = len(ids) - BEHIND
        to = n // 32 * 32                        # where the engine keeps the state
        out["end"], pos, at = "refused", 0, 0
        try:
            if g.queue:
                out["end"] = "asked"
                return
            if not e.can_admit(len(ids) + g.args.mtp_k + 2):
                return
            e.set_steering(*STEER_DEFAULT)
            slot = e.start_begin(ids, g.args.mtp_k, 0, n, None)
            at = pos = max(0, e.prefill_pos(slot))
            while pos < to and not g.queue and not g.stopping and self.asked == asked:
                g.beat("prefill", g.call_limit("prefill"))
                if e.prefill_more(PIECE, slot):
                    pos = len(ids) - 1
                    break
                pos = e.prefill_pos(slot)
            out["end"] = "done" if pos >= to else "asked"
        except Exception as ex:                  # (a start without this is as good: never the server's problem)
            diag("READ_AHEAD", f"{type(ex).__name__} after {pos} of {to} tokens")
        finally:
            if slot is not None:
                e.release(slot)
                g.cur_slot = -1
                if out["end"] == "done" and not e.num_archives():   # (QE_KV_ARCHIVE_GB=0: nothing stays)
                    self.todo = []
            out["rows"], out["s"] = pos - at, time.monotonic() - t
