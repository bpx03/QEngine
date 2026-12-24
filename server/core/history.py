"""The messages of the latest requests, kept, so that a turn works only on what is new in it.

A client sends the whole conversation with every turn. History.known() puts the kept objects in place of the messages that came
before, found by comparing them with the kept conversations (equal strings: a memory compare, no hashing, no parsing). A kept
message (Msg) carries what was worked out from it (once()): its hash, its prepared and its marked form, its turn for the loop
guard; the text of a prompt knows its messages by identity (formats/settled.py).
Rules: a kept message is never changed in place, a changed one is a new dict. same() is strict to the last byte a template could
write (1, 1.0 and True differ, the order of keys counts). A plain dict works everywhere, only nothing is kept with it."""
import marshal
import sys
import threading
from operator import is_

from qe_env import env_int

KEEP = env_int("QE_PROMPT_KEEP", 1) != 0  # 0: every request is prepared from nothing, on the event loop
THREAD = env_int("QE_PROMPT_THREAD", 1) != 0  # 0: also much new text is prepared on the event loop (Generator.prompt_async, read_ahead)
KEEP_BYTES = 128 << 20  # of messages (History.size); ten conversations of 300K tokens count as 36 MB; with their texts they take 29 MB (measured)
KEEP_CONVS = 64
MIN_BYTES = 16384  # new text of a request below this is not kept as a conversation of its own: it would take the place of a long one
TOOLS_KEPT = 16
MUCH_NEW = 32 << 10  # bytes of new text from which a request is prepared in a thread: about 10K tokens, 10 ms
OBJECTS = 2500  # bytes of a kept message without its text, with what is made of it (measured)

OPEN, LATER, ACCEPTED = 0, 1, 2  # a kept message: its request is being prepared; it was only counted, failed for now or its client left; it was accepted


class Msg(dict):
    """A kept message. made: {what: (what else it depends on, the result)}, see once(); size: bytes, about; ok: OPEN, LATER or ACCEPTED"""
    __slots__ = ("made", "size", "ok")

    def __init__(self, m):
        super().__init__(m)
        self.made, self.size, self.ok = {}, 0, OPEN


def once(m, what, make, of=()):
    """make(), worked out once for a kept message. of: the other messages and strings the result depends on. A message that comes out
    (or a list of them) is a kept one too"""
    if m.__class__ is not Msg:
        return make()
    v = m.made.get(what)
    if v is not None and (v[0] is of or len(v[0]) == len(of) and all(a is b or a.__class__ is str and a == b for a, b in zip(v[0], of))):
        return v[1]
    x = make()
    if x.__class__ is dict:
        x = Msg(x)
        x.size = m.size
    elif x.__class__ is list:
        x = [Msg(i) if i.__class__ is dict else i for i in x]
    m.made[what] = of, x
    return x


def exact(a, b):
    """Equal in every byte that can be written from it: == takes 1, 1.0 and True for the same and does not look at the order of keys"""
    t = a.__class__
    if t is not b.__class__:
        return False
    if t is dict:
        return [*a] == [*b] and all(map(exact, a.values(), b.values()))
    if t is list:
        return len(a) == len(b) and all(map(exact, a, b))
    return repr(a) == repr(b) if t is float else a == b


def same(kept, m):
    """Whether m, a message of a request, is this kept one"""
    if [*kept] != [*m]:
        return False
    for v in m.values():
        if v.__class__ is not str and v is not None:
            return all(map(exact, kept.values(), m.values()))
    return kept == m


def shared(a, b):
    """How many objects at the beginning of two lists are the same ones"""
    hits = [*map(is_, a, b)]
    return hits.index(False) if False in hits else len(hits)


def new_text(messages):
    """Bytes of text in the messages that come for the first time"""
    return sum((m.size - OBJECTS) // 2 for m in messages if m.__class__ is Msg and "ready" not in m.made)


def strings(x):
    """Bytes of the values that are kept a second time (text with its markers replaced); an image is kept once and counts half"""
    if isinstance(x, str):
        return sys.getsizeof(x)
    if isinstance(x, dict):
        return 64 + sum(strings(v) // 2 if k in ("_src", "url") else strings(v) for k, v in x.items())
    return 64 + sum(map(strings, x)) if isinstance(x, (list, tuple)) else 32


class History:
    def __init__(self, cap=KEEP_BYTES, most=KEEP_CONVS):
        self.convs, self.size, self.cap, self.most = [], 0, cap, most  # lists of Msg, the latest used last; size: at least what they take, without those of open requests
        self.toolsets = {}  # marshal of a request's tools -> what was made of them
        self.lock = threading.Lock()

    def known(self, messages, wait=False):
        """The messages, with the kept objects for those that came before; all of them are kept for the next turn. wait: nobody knows yet whether the request is
        accepted, so nothing goes to make room for it; accept() or forget() follows"""
        new = list(messages)
        try:
            with self.lock:
                new = self._known(new)
        except RecursionError:  # (arguments nested hundreds of levels deep)
            return list(messages)
        if not wait:
            self.accept(new)
        return new

    def _known(self, new):
        best, n = None, 0
        for c in reversed(self.convs):
            k, end = shared(c, new), min(len(c), len(new))
            while k < end and same(c[k], new[k]):
                k += 1
            if k > n:  # (kept objects in place of equal ones: another conversation that begins alike is then compared by identity)
                new[n:k] = c[n:k]
                best, n = c, k
            if n == len(new):
                break
        add = [m if m.__class__ is Msg else Msg(m) for m in new[n:]]
        new[n:] = add
        for m in add:
            m.size = OBJECTS + 2 * strings(m)  # (the text a second time: where markers are replaced in it)
        if best is None or n < len(best) - 4:  # not that conversation going on (or from a few messages back: a side request was the last)
            if sum(m.size for m in add) < 2 * MIN_BYTES:
                return new
            best = None
        self.convs = [c for c in self.convs if c is not best] + [new[:]]
        return new

    def accept(self, messages, ok=ACCEPTED):
        """The request with these messages (of known()) is answered: they stay for the next turn. LATER: it was not, but may come again; they stay, too"""
        if not messages or messages[-1].__class__ is not Msg:
            return
        with self.lock:
            back = not self._has(messages)  # (a request with the same turn was refused meanwhile, or it had to go for others)
            if back:
                messages = self._known(list(messages))
                if not self._has(messages):  # (too short to be kept)
                    return
            for m in messages:
                self.size += m.size if m.ok == OPEN else 0
                m.ok = max(m.ok, ok)
            if back:  # (what comes back was counted once and taken off)
                self.size = self._sum()
            self._drop()

    def forget(self, messages):
        """The request with these messages (of known()) is refused: what it brought is not kept, it may be a file of any size that no later turn uses. What accepted
        requests brought before stays"""
        with self.lock:
            for i, c in enumerate(self.convs):
                if len(c) == len(messages) and shared(c, messages) == len(c):
                    c = c[:next((k for k, m in enumerate(c) if m.ok != ACCEPTED), len(c))]
                    others = self.convs[:i] + self.convs[i + 1:]
                    self.convs[i:i + 1] = [c] if c and not any(shared(o, c) == len(c) for o in others) else []
                    self.size = self._sum()
                    break
            self._drop()

    def _has(self, messages):
        return any(shared(c, messages) == len(messages) for c in reversed(self.convs))

    def _sum(self):
        return sum(m.size for m in {id(m): m for c in self.convs for m in c}.values() if m.ok != OPEN)

    def _drop(self):
        """The longest unused conversations go while there are too many. A message counts once, and goes with the last conversation that has it"""
        if self.size <= self.cap and len(self.convs) <= self.most:
            return
        while True:
            self.size = self._sum()
            if len(self.convs) < 2 or self.size <= self.cap and len(self.convs) <= self.most:
                return
            del self.convs[:max(1, len(self.convs) // 8)]

    def of_tools(self, tools, make):
        """make() for the tools of a request, kept for the requests that bring the very same ones"""
        try:
            k = marshal.dumps(tools, 2)  # (version 2: the bytes depend on the value alone)
        except ValueError:
            return make()
        with self.lock:
            v = self.toolsets.pop(k, None)
        if v is None:
            v = make()
        with self.lock:
            self.toolsets[k] = v
            while len(self.toolsets) > TOOLS_KEPT:
                del self.toolsets[next(iter(self.toolsets))]
        return v
