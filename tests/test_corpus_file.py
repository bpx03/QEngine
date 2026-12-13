import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from corpus_file import CorpusFile, parse_line  # noqa: E402

fails = 0


def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL", what)


check(parse_line("1,2,3\n") == [1, 2, 3], "whole line")
check(parse_line("1,2,3") is None, "torn last line")
check(parse_line("1,x,3\n") is None, "bad token")
check(parse_line("\n") is None, "empty line")

with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "corpus.txt")
    c = CorpusFile(p, keep=3)
    got = []
    check(c.load(got.append) == (0, 0) and not got, "no file")
    for ids in ([1, 2], [3], [4, 5, 6], [7]):
        c.append(ids)
    c.flush()
    c.flush()
    check(open(p).read() == "1,2\n3\n4,5,6\n7\n", "appended once")
    got.clear()
    check(c.load(got.append) == (3, 0) and got == [[3], [4, 5, 6], [7]], "newest replies, oldest first")
    with open(p, "a") as fh:
        fh.write("8,9\n10,1")
    got.clear()
    check(c.load(got.append) == (2, 1) and got == [[7], [8, 9]], "torn tail skipped")
    c2 = CorpusFile(p, keep=1)
    with open(p, "w") as fh:
        for i in range(10):
            fh.write("%d,%d\n" % (i, i + 1))
    got.clear()
    check(c2.load(got.append) == (1, 0) and got == [[9, 10]], "keep one")
    check(open(p).read() == "9,10\n", "compacted by atomic rename")
    check(not os.path.exists(p + ".new"), "no temporary file left")

with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "corpus.txt")
    with open(p, "w") as fh:
        fh.write("1,2\n3,4\n10,1")
    c = CorpusFile(p, keep=8)
    got = []
    check(c.load(got.append) == (2, 1), "torn tail at load")
    c.append([5, 6])
    c.flush()
    c = CorpusFile(p, keep=8)
    got.clear()
    check(c.load(got.append) == (3, 0) and got[-1] == [5, 6] and [10, 1] not in got, "append after a torn tail does not merge lines")

with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "corpus.txt")
    with open(p, "w") as fh:
        for i in range(10):
            fh.write("%d,%d,%d\n" % (i, i, i))
    c = CorpusFile(p, keep=8, ring_tokens=12)
    got = []
    check(c.load(got.append) == (2, 0) and got == [[8, 8, 8], [9, 9, 9]], "load fits 70 %% of the ring, newest kept: %r" % (got,))
    check(open(p).read().count("\n") == 10, "the file keeps the replies the ring did not take")
    c = CorpusFile(p, keep=8)
    got.clear()
    check(c.load(got.append) == (8, 0), "no ring size: QE_CORPUS_LOAD only")

with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "corpus.txt")
    with open(p, "w") as fh:
        fh.write("1,2\n")
    c = CorpusFile(p, keep=3)
    real_fsync = os.fsync

    def bad_fsync(fd):
        raise OSError(28, "No space left on device")

    os.fsync = bad_fsync
    try:
        c.append([3, 4])
        c.flush()
    finally:
        os.fsync = real_fsync
    check(open(p).read() == "1,2\n", "a failed write is cut back")
    check(c.buf == [[3, 4]], "a failed write keeps its replies for the next flush")
    for i in range(5):
        c.append([i])
    os.fsync = bad_fsync
    try:
        c.flush()
    finally:
        os.fsync = real_fsync
    check(len(c.buf) == 3 and c.buf[-1] == [4], "replies kept after failed writes stay within QE_CORPUS_LOAD")
    c.flush()
    check(open(p).read() == "1,2\n2\n3\n4\n", "the next flush writes them")

with tempfile.TemporaryDirectory() as d:
    import corpus_file
    import threading
    import time
    p = os.path.join(d, "corpus.txt")
    c = CorpusFile(p, keep=3)
    corpus_file.FLUSH_WAIT_S = 0.2
    held = threading.Event()
    done = threading.Event()

    def holder():
        with c.write_lock:
            held.set()
            done.wait(5)

    th = threading.Thread(target=holder)
    th.start()
    held.wait(5)
    c.append([1])
    t0 = time.time()
    c.flush()
    check(time.time() - t0 < 2 and c.buf == [[1]], "a flush does not wait forever for a stuck one")
    done.set()
    th.join()
    with c.lock:
        c.append([2])
    check(c.buf == [[1], [2]], "append under the held lock (a signal handler on the same thread) does not deadlock")

if fails:
    sys.exit(1)
print("ok")
