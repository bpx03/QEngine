"""The lookup corpus on disk (QE_CORPUS_FILE): finished replies survive a restart.

One reply per line, token ids separated by commas, appended to the file. A torn last line (a kill during a write) or any
line that does not parse is skipped when the file is read; a write that fails is cut back, so no torn line is left behind
for the next one to join. At start the newest QE_CORPUS_LOAD replies go back into the engine, no more of them than fill
70 % of the FLASH_CORPUS ring, so the ring does not wrap over its own load before new replies arrive; a file that has
grown past four times QE_CORPUS_LOAD lines is rewritten with its newest replies through a temporary file and an atomic
rename, so a crash at any point leaves either the old file or the new one. A flush waits at most FLUSH_WAIT_S for another
one in progress, so a stuck disk does not hold up the shutdown.
"""
import collections
import os
import threading

from qe_env import env_int, env_str

LOAD_SHARE = 0.7
FLUSH_WAIT_S = 10.0


def parse_line(line):
    if not line.endswith("\n"):
        return None
    try:
        ids = [int(x) for x in line.split(",") if x.strip()]
    except ValueError:
        return None
    return ids or None


class CorpusFile:
    def __init__(self, path, keep=8192, flush_s=60, ring_tokens=0):
        self.path = path
        self.keep = max(1, keep)
        self.flush_s = max(1, flush_s)
        self.load_tokens = int(LOAD_SHARE * ring_tokens) if ring_tokens > 0 else 0
        self.buf = []
        self.lock = threading.RLock()
        self.write_lock = threading.RLock()
        self.started = False

    @classmethod
    def from_env(cls):
        path = env_str("QE_CORPUS_FILE")
        if not path:
            return None
        return cls(os.path.expanduser(path), env_int("QE_CORPUS_LOAD", 8192), env_int("QE_CORPUS_FLUSH_S", 60),
                   env_int("FLASH_CORPUS", 0))

    def load(self, add):
        """Calls add(ids) for the newest replies in the file, oldest first. Returns (replies, skipped lines)."""
        tail = collections.deque(maxlen=self.keep)
        lines = 0
        try:
            with open(self.path, "r") as fh:
                for line in fh:
                    lines += 1
                    tail.append(line)
        except FileNotFoundError:
            return 0, 0
        except OSError as e:
            print("[corpus-file] read failed: %r" % (e,), flush=True)
            return 0, 0
        good, bad = [], 0
        for line in tail:
            ids = parse_line(line)
            if ids is None:
                bad += 1
            else:
                good.append(ids)
        fed = good
        if self.load_tokens > 0:
            used, first = 0, len(good)
            while first > 0 and used + len(good[first - 1]) + 1 <= self.load_tokens:
                first -= 1
                used += len(good[first]) + 1
            fed = good[first:]
        for ids in fed:
            add(ids)
        self.drop_torn_tail()
        if lines > 4 * self.keep:
            self.rewrite(good)
        return len(fed), bad

    def drop_torn_tail(self):
        try:
            with open(self.path, "rb+") as fh:
                size = fh.seek(0, os.SEEK_END)
                pos = size
                while pos > 0:
                    step = min(65536, pos)
                    fh.seek(pos - step)
                    chunk = fh.read(step)
                    k = chunk.rfind(b"\n")
                    if k >= 0:
                        pos = pos - step + k + 1
                        break
                    pos -= step
                if pos != size:
                    fh.truncate(pos)
        except OSError:
            pass

    def rewrite(self, replies):
        tmp = self.path + ".new"
        try:
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as fh:
                for ids in replies:
                    fh.write(",".join(str(t) for t in ids) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except OSError as e:
            print("[corpus-file] compaction failed: %r" % (e,), flush=True)

    def append(self, ids):
        if not len(ids):
            return
        with self.lock:
            self.buf.append([int(t) for t in ids])

    def flush(self):
        if not self.write_lock.acquire(timeout=FLUSH_WAIT_S):
            print("[corpus-file] flush skipped: another write is still in progress", flush=True)
            return
        try:
            with self.lock:
                if not self.buf:
                    return
                held = self.buf
                self.buf = []
            data = "".join(",".join(str(t) for t in ids) + "\n" for ids in held)
            size = None
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a") as fh:
                    size = os.fstat(fd).st_size
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError as e:
                print("[corpus-file] write failed: %r" % (e,), flush=True)
                if size is not None:
                    try:
                        os.truncate(self.path, size)
                    except OSError:
                        pass
                with self.lock:
                    self.buf[:0] = held
                    if len(self.buf) > self.keep:
                        del self.buf[:-self.keep]
        finally:
            self.write_lock.release()

    def start(self):
        if self.started:
            return
        self.started = True

        def run():
            stop = threading.Event()
            while not stop.wait(self.flush_s):
                self.flush()

        threading.Thread(target=run, daemon=True, name="corpus-file").start()
