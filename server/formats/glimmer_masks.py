"""Muse Glimmer 1.5: where a reply is, token by token, and what may come next (thinking budget, tool_choice, structured output).

A reply is a row of messages, `to=RECIPIENT<|message|>BODY<|eom|>` with `<|start|>assistant ` in front of each but the first (the
prompt ends with it); only the recipient tells reasoning, answer and call apart. So a constraint is a walk over headers: inside a
header a trie of the allowed ones, in a body everything but the control tokens that do not belong there.

[gl15-srv-guide] A body needs no mask per token. Where the engine can end a step at a token (qe_cut_after) and ban a few
(qe_ban_tokens), core/job.py runs bodies unconstrained with the ban body_ban() and the cut at <|eom|> (Job.guide_on), and only
the header tokens go through masks. Without the two calls, or with logprobs, the whole reply is masked: the same rules, slower.
"""
import ctypes
import re

import numpy as np

from features import tool_choice
from features.think_budget import LOOP_WRAP, WRAP
from qe_env import env_str

NEXT = "<|start|>assistant"   # in front of every message after the first
TO_SELF, TO_USER, TO_COMMENTARY = (f" to={x}<|message|>" for x in ("self", "user", "commentary"))
_RECIPIENT = re.compile(r"\bto=(\S+?)(?=<\||\s|$)")
KINDS = {"self": "think", "user": "text", "commentary": "text"}


def kind_of(header):
    """think / text / tool of a message with this header (no recipient: text, as the parser)"""
    r = _RECIPIENT.search(header)
    return KINDS.get(r.group(1), "tool") if r else "text"


class Ids:
    """The control tokens, and masks made of them"""

    def __init__(self, tok):
        self.tok = tok
        self.start, self.message, self.eom, self.eot, self.eos = (
            tok.token_to_id(t) for t in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"))
        self.ok = None not in (self.start, self.message, self.eom, self.eot, self.eos)
        self._masks = {}

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def mask(self, words, only=None, but=()):
        """uint32 row: only these tokens, or all but those (cached: headers and bodies repeat)"""
        key = (words, None if only is None else frozenset(only), frozenset(but))
        m = self._masks.get(key)
        if m is None:
            m = np.zeros(words, np.uint32) if only is not None else np.full(words, 0xFFFFFFFF, np.uint32)
            for t in only if only is not None else but:
                m[t >> 5] ^= np.uint32(1 << (t & 31))
            if len(self._masks) > 512:
                self._masks.clear()
            self._masks[key] = m
        return m


# ---------------------------------------------------------------- thinking budget, logprobs

class Track:
    """The tracker of think_budget.ThinkControl: "hdr" in a header, "think", "body" (answer or call), "out" between messages"""

    def __init__(self, ti, ids=()):
        self.ti = ti
        self.fresh, self.last_final, self.answer_toks = True, False, 0   # fresh: no answer or call has begun
        self.state, self.head, self.kind = "hdr", [], None
        k = next((i for i in range(len(ids) - 1, -1, -1) if ids[i] == ti.start), None)
        if k is not None:
            self.feed(ids[k + 1:])
        self.last_final, self.answer_toks = False, 0

    @property
    def open(self):
        return self.state == "think"

    def feed(self, toks):
        """Advance; how many of the tokens were reasoning"""
        ti, n = self.ti, 0
        for t in toks:
            self.last_final = False
            if t in (ti.eom, ti.eot, ti.eos):
                self.state = "out"
            elif t == ti.start:
                self.state, self.head = "hdr", []
            elif self.state == "hdr":
                if t == ti.message:
                    self.kind = kind_of(ti.tok.decode(self.head, skip_special_tokens=False))
                    self.state = "think" if self.kind == "think" else "body"
                    self.fresh = self.fresh and self.kind == "think"
                else:
                    self.head.append(t)
            elif self.state == "think":
                n += 1
            elif self.state == "body":
                self.last_final = self.kind == "text"   # (logprobs: tokens of the text the client gets)
                self.answer_toks += 1
        return n


class Close:
    """A forced end of the reasoning: the token sequences by the newlines in front (think_budget.ThinkControl), and the matcher of the
    constraint that takes over behind it (None: nothing)."""

    def __init__(self, ti, tail, then=None):
        enc, tail = ti.tok.encode, ti.ids.enc(tail)
        body = env_str("QE_THINK_WRAP", WRAP).strip()

        def seq(s):
            return (enc(s, add_special_tokens=False).ids if s.strip() else []) + tail
        gaps = ("", "\n", "\n\n")
        self.wrap = {p: seq(p + body) for p in gaps}
        self.wrap_loop = {p: seq(p + LOOP_WRAP) for p in gaps}
        self.bare = {p: list(tail) for p in gaps}
        self.then = then


class GlimmerThinkIds:
    """think_budget.ThinkIds for this format. What a close opens depends on the request: the answer; with tools whatever the
    model wants but more reasoning; under a tool_choice that forces a call its header, which the constraint writes."""
    harmony = True   # (logprobs go by the tracker: Job.lp_token)

    def __init__(self, tok):
        self.tok, self.spaces, self.ids = tok, {}, Ids(tok)
        i = self.ids
        self.ok, self.message, self.eom, self.eot, self.eos = i.ok, i.message, i.eom, i.eot, i.eos
        self.start, self.end = i.start, i.eom
        if not self.ok:
            return
        self.answer = Close(self, "<|eom|>" + NEXT + TO_USER)
        self.call = Close(self, "<|eom|>")
        self.any = Close(self, "<|eom|>" + NEXT + " to", lambda: NotSelf(self.ids, self.recipients()))
        self.wrap, self.wrap_loop, self.bare = self.answer.wrap, self.answer.wrap_loop, self.answer.bare
        self.wrap_max = max(len(s) for c in (self.answer, self.call, self.any) for s in c.wrap.values())
        self._recipients = None

    def recipients(self):
        """The tokens a recipient may begin with behind ` to`, but the one that writes =self"""
        if self._recipients is None:
            self._recipients = [i for s, i in self.tok.get_vocab().items() if s.startswith("=") and s != "=self"
                                and (len(s) == 1 or s[1].isalnum() or s[1] == "_")]
        return self._recipients

    def close_for(self, job):
        c = getattr(job, "grammar", None) or getattr(job, "guide", None)
        if c is not None:
            return self.call if getattr(c.m, "forces_call", False) else self.answer
        return self.any if job.p.get("has_tools") else self.answer

    def tracker(self, ids=()):
        return Track(self, ids)

    def is_space(self, t):
        v = self.spaces.get(t)
        if v is None:
            v = self.spaces[t] = not self.tok.decode([t], skip_special_tokens=False).strip()
        return v

    def open_at_end(self, ids, im_start=None):
        """A reply may begin with its reasoning (the prompt ends inside the header)"""
        return Track(self, ids).state in ("hdr", "think")


# ---------------------------------------------------------------- constraints (the matcher interface of features/grammar.py)

class Walk:
    """States: "hdr" (node: the trie of the headers that may stand here), "body", "inner" (the JSON schema's matcher owns the
    message), "free" (nothing to enforce any more). Subclasses say which headers follow and what a finished header opens."""
    forces_call = False

    def __init__(self, ids, trie, inner=None):
        self.ids, self.inner = ids, inner
        self.state, self.node = "hdr", trie
        self.hist, self.error = [], None

    def body_ban(self):
        """Tokens that may not come in a body"""
        raise NotImplementedError

    def after_body(self):
        """The trie of the headers behind a body"""
        raise NotImplementedError

    def opens(self, leaf):
        """The state behind a finished header"""
        raise NotImplementedError

    def _step(self, t):
        if self.state == "hdr":
            nxt = self.node.get(t)
            if nxt is None:
                return None
            return (self.opens(nxt[None]), None) if None in nxt else ("hdr", nxt)
        if self.state == "body":
            if t in self.body_ban():
                return None
            return ("hdr", self.after_body()) if t == self.ids.eom else ("body", None)
        return self.state, self.node

    def consume_token(self, t):
        t, was = int(t), (self.state, self.node, self.state == "inner")
        if self.state == "inner":
            if not self.inner.consume_token(t):
                return False
        else:
            r = self._step(t)
            if r is None:
                self.error = f"token {t} ({self.ids.tok.decode([t], skip_special_tokens=False)!r}) not allowed in state {self.state}"
                return False
            self.state, self.node = r
        self.hist.append(was)
        if len(self.hist) > 1024:   # (a rollback undoes one step's tokens)
            del self.hist[:-512]
        return True

    def rollback(self, n):
        k = 0
        for _ in range(n):
            self.state, self.node, inner = self.hist.pop()
            k += inner
        if k:
            self.inner.rollback(k)
        self.error = None

    def compute_ff_tokens(self):
        if self.state == "inner":
            return self.inner.compute_ff_tokens()
        out, node = [], self.node if self.state == "hdr" else {}
        while len(node) == 1 and None not in node:
            (t, node), = node.items()
            out.append(t)
        return out

    def unsafe_compute_mask_ptr(self, ptr, nbytes):
        if self.state == "inner":
            return self.inner.unsafe_compute_mask_ptr(ptr, nbytes)
        w = nbytes // 4
        m = self.ids.mask(w, only=self.node.keys()) if self.state == "hdr" else \
            self.ids.mask(w, but=self.body_ban() if self.state == "body" else ())
        ctypes.memmove(ptr, m.ctypes.data, nbytes)

    def is_stopped(self):
        return self.state == "inner" and self.inner.is_stopped()

    def is_accepting(self):
        return self.state == "free" or (self.state == "inner" and self.inner.is_accepting())

    def is_error(self):
        return self.error is not None or (self.inner is not None and self.inner.is_error())

    def get_error(self):
        return self.error or (self.inner.get_error() if self.inner is not None else "")

    def released(self):
        return self.state == "free"

    def idle(self):
        """In a body: a ban and a cut do what the masks do (Job.guide_on)"""
        return self.state == "body"


def trie(seqs):
    """{token: node}; a finished header's node is {None: name}"""
    root = {}
    for name, seq in seqs:
        node = root
        for t in seq:
            node = node.setdefault(t, {})
        node[None] = name
    return root


class NotSelf(Walk):
    """Behind a forced close and ` to`: any recipient but self, one token, then free. A name that has no token together with its `=`
    (search, 9a) needs the bare one; `self` may not follow that either"""

    def __init__(self, ids, allowed):
        eq = ids.tok.token_to_id("=")
        super().__init__(ids, {t: {None: "body" if t == eq else "free"} for t in allowed})
        self.ban = frozenset((ids.tok.token_to_id("self"), ids.start, ids.message, ids.eom, ids.eot, ids.eos))

    def opens(self, leaf):
        return leaf

    def body_ban(self):
        return self.ban

    def _step(self, t):
        r = super()._step(t)
        return ("free", None) if r and self.state == "body" else r

    def idle(self):   # (one masked token, no body)
        return False


class SchemaReply(Walk):
    """Structured output: reasoning if the model wants it, then the answer's header, then the schema"""

    def __init__(self, tok, inner):
        ids = Ids(tok)
        super().__init__(ids, trie((("think", ids.enc(TO_SELF)), ("answer", ids.enc(TO_USER)))), inner)
        self.next = trie((("answer", ids.enc(NEXT + TO_USER)),))
        self.ban = frozenset((ids.start, ids.message, ids.eot, ids.eos))

    def body_ban(self):
        return self.ban

    def after_body(self):
        return self.next

    def opens(self, leaf):
        return "inner" if leaf == "answer" else "body"


class ToolWalk(Walk):
    """tool_choice. none: no header but reasoning, commentary and answer. required / a name: reasoning if the model wants it, then the
    header of a call and the line of the call that names the function; its arguments are free."""

    def __init__(self, tier, mode, names):
        self.t, self.names, self.forces_call = tier, tuple(names), mode != tool_choice.NONE
        super().__init__(tier.ids, tier.headers(self.names, True))
        self.ban = tier.ban_call if self.forces_call else tier.ban_none

    def body_ban(self):
        return self.ban

    def after_body(self):
        return self.t.headers(self.names, False)

    def opens(self, leaf):
        return "free" if leaf == "call" else "body"

    def is_accepting(self):   # (none: the reply may end in any message)
        return self.state == "free" or not self.forces_call


class GlimmerTier:
    """What core/generator.py asks of a format's tool_choice tier (features/tool_choice.py Tier)"""
    guided = True

    def __init__(self, tok, think_ids, eos, im_start):
        self.ids = Ids(tok)
        self.ok = self.ids.ok
        self.ban_none = frozenset((self.ids.start, self.ids.message))
        self.ban_call = frozenset((self.ids.start, self.ids.message, self.ids.eot, self.ids.eos))
        self._tries = {}

    def none_ids(self):
        """No token marks a call: core/generator.py then keeps its static ban off"""
        return []

    def call_header(self, lead, name):
        """The tokens up to the end of the line that names the function, cut back to those that do not depend on what follows"""
        head = f'{lead} to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
        h = self.ids.enc(head)
        for tail in ('<atem:parameter name="x">', "</atem:invoke>"):
            f = self.ids.enc(head + tail)
            h = h[:next((k for k in range(len(h)) if h[k] != f[k]), len(h))]
        return h

    def headers(self, names, first):
        """names: the tools of a forced call, () for tool_choice none"""
        node = self._tries.get((names, first))
        if node is None:
            lead = "" if first else NEXT
            seqs = [("call", self.call_header(lead, n)) for n in names]
            for h in (TO_SELF,) * first if names else (TO_SELF, TO_COMMENTARY, TO_USER):
                seqs.append(("text", self.ids.enc(lead + h)))
            if len(self._tries) > 256:
                self._tries.clear()
            node = self._tries[(names, first)] = trie(seqs)
        return node

    def matcher(self, spec, opens_in_think):
        return ToolWalk(self, spec["mode"], () if spec["mode"] == tool_choice.NONE else spec["names"])
