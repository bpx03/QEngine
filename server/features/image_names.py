"""What a picture or a video of a request is (its digest), kept by its source string: a conversation sends every one of them again with every
turn, and nothing of it is decoded or hashed twice. No torch here. Any thread."""
import array
import collections
import contextlib
import hashlib
import threading

import numpy as np

NAMES, NAME_BYTES = 4096, 256 << 20  # sources that are remembered; mostly the strings core/history.py keeps anyway. A conversation with more than
# that is read again at every turn: its sources come in the same order, so the one that has just left is always the next


class Names:
    def __init__(self, load):
        """load: source -> the file's bytes"""
        self.load, self.mu = load, threading.Lock()
        self.names, self.size = collections.OrderedDict(), 0  # source, or id(url) -> (source, digest)

    @staticmethod
    def key(src):
        return id(src) if src.startswith(("http://", "https://")) else src

    def renew(self, src, dg):
        """The source was read again and shows another picture now (a url)"""
        with self.mu:
            if self.key(src) in self.names:
                self.names[self.key(src)] = src, dg

    def of(self, src, again=False):
        """(digest, the file's bytes or None when the source is known). A url is known only as the very same string object, that is, as
        the message of a conversation that goes on: another request that names it gets what is there now. again: no reply stands behind
        its message yet, so the request may be the same one sent once more (core/history.py hands out the kept strings then, too): a url is read. (A
        request that ends with the beginning of a reply counts as answered: its url stays as it was)"""
        key = self.key(src)
        with self.mu:
            v = None if again and key is not src else self.names.get(key)
            if v is not None:
                self.names.move_to_end(key)
                return v[1], None
        data = self.load(src)
        dg = hashlib.sha256(data).digest()
        with self.mu:
            self.size += len(src) if key not in self.names else 0
            self.names[key] = src, dg   # (from now on this conversation shows what was there now)
            self.names.move_to_end(key)
            while len(self.names) > NAMES or (self.size > NAME_BYTES and len(self.names) > 1):
                self.size -= len(self.names.popitem(last=False)[1][0])
        return dg, data

    @contextlib.contextmanager
    def request(self):
        """The sources of one request (Reading). Is it refused (a file that is no picture), those that it brought are not remembered: they may be of any size"""
        r = Reading(self)
        try:
            yield r
        except Exception:
            r.drop()
            raise


class Reading:
    def __init__(self, names):
        self.names, self.new = names, []

    def of(self, src, again=False):
        with self.names.mu:
            had = self.names.key(src) in self.names.names
        dg, data = self.names.of(src, again)
        if not had and self.names.key(src) is src:   # (a url is short, and the conversation that goes on may no longer read it)
            self.new.append(src)
        return dg, data

    def drop(self, but=()):
        """What this request brought is forgotten, except for the sources `but`"""
        n = self.names
        with n.mu:
            for src in self.new:
                if not any(src is x for x in but):
                    v = n.names.pop(n.key(src), None)
                    n.size -= len(v[0]) if v is not None else 0


def places(ids, token):
    """Where `token` stands in ids, an array('i')"""
    return np.flatnonzero(np.frombuffer(ids, np.int32) == token).tolist() if len(ids) else []


def prompt_ids(ids, at, runs):
    """The prompt's ids as an array('i'), with the token at each place of `at` replaced by its run"""
    out, prev = array.array("i"), 0
    for p, run in zip(at, runs):
        out += ids[prev:p]
        out += run
        prev = p + 1
    out += ids[prev:]
    return out
