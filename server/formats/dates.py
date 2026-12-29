"""The date in the system message of a chat template (Muse Glimmer 1.5, gpt-oss). The template writes today's: at midnight every conversation
would differ from its cached tokens at the first line and be read again whole. So a conversation keeps the date of its first request."""
import collections
import hashlib
import json
import threading
from datetime import datetime

from core.history import once
from qe_env import env_str


def _digest(x):
    return hashlib.blake2b(json.dumps(x, sort_keys=True, default=str).encode("utf-8", "surrogatepass"), digest_size=16).digest()


class Dates:
    """Known by its system message, first user message and first reply; at the first request with a reply by the two alone. One without
    a reply is new and gets today's. After a restart of the server a conversation gets the date of its first request then: nothing of it is
    cached any more (these models have no disk cache)."""

    def __init__(self, keep=4096, today=lambda: datetime.now().strftime("%Y-%m-%d")):
        self.d, self.keep, self.today, self.mu = collections.OrderedDict(), keep, today, threading.Lock()

    # The keys come from a digest of each message, worked out once for a kept message (history.once). QE_GL_DATE_MEMO=0: as before, every request
    # serializes and hashes its first messages twice: 8 ms of the first token of a prompt of 480K tokens (11 on Windows). Same dates, other key bytes
    MEMO = env_str("QE_GL_DATE_MEMO", "1") != "0"

    def of(self, messages):
        k = next((i for i, m in enumerate(messages) if m.get("role") == "user"), len(messages) - 1)
        if self.MEMO:
            root = b"".join(once(m, "date_root", lambda m=m: _digest([m.get("role"), m.get("content")])) for m in messages[:k + 1])
            r = next((m for m in messages if m.get("role") == "assistant"), None)
            reply = None if r is None else once(r, "date_reply", lambda: _digest([r.get("content"), r.get("tool_calls")]))
            new, key = (hashlib.blake2b(x, digest_size=16).digest() for x in (b"r" + root, b"k" + root + (reply or b"-")))
        else:
            root = [[m.get("role"), m.get("content")] for m in messages[:k + 1]]
            reply = next(([m.get("content"), m.get("tool_calls")] for m in messages if m.get("role") == "assistant"), None)
            new, key = (_digest(x) for x in (root, [root, reply]))
        with self.mu:
            if reply is None:
                key, day = new, None
            else:
                day = self.d.pop(key, None) or self.d.get(new)
            day = self.d[key] = day or self.today()
            self.d.move_to_end(key)
            while len(self.d) > self.keep:
                self.d.popitem(last=False)
        return day
