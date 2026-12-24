"""The text of a prompt in front of its last messages, kept, so that a turn renders only what is new in it.

A chat template may look at later messages (drop old reasoning, look for a final answer), so a format says itself for which
templates and settings, and up to where, the text of a conversation is settled: ChatFormat.settled(template source) -> a Rule, or
None (the default): every prompt is rendered whole.

How: the text is cut in front of the model's last turn. Of a prompt whose messages up to a cut are those of a kept one, only the
messages behind that cut are rendered, as a conversation of their own behind a short user message, whose text is known and taken
off. The first time a conversation is seen it is rendered whole, and its end must be the text of the last turn rendered that way,
else nothing is kept. The messages are compared by identity: core/history.py gives known ones back as the same objects.
Tests: tests/test_prompt_keep.py, every format against its template, random conversations."""
import hashlib
import re
import sys
import threading

import jinja2

from core.history import Msg, shared

TEXT_BYTES = 128 << 20  # ten conversations of 300K tokens are 10 to 22 MB (a character that is not Latin, or a marker in a text, makes it 2 bytes a character)
TEXTS = 64
MIN_CUT = 6  # messages in front of a cut: a shorter prompt is rendered whole
USER = {"role": "user", "content": "x"}


def template_id(src):
    """The hash of a template without the text of its comments (copies of qwen38_syssafe.jinja differ in nothing else); the
    comments' marks for white space count"""
    return hashlib.sha256(re.sub(r"\{#([-+]?).*?([-+]?)#\}", r"{#\1\2#}", src, flags=re.S).encode()).hexdigest()[:16]


def last_turn(msgs):
    """The message where the model's last turn begins (behind a message of another role), 0: none"""
    for i in range(len(msgs) - 1, 0, -1):
        if msgs[i].get("role") == "assistant" and msgs[i - 1].get("role") != "assistant":
            return i
    return 0


class Rule:
    """settings: the template variables the rule is known to hold for: {name: None or a test of its value}"""

    def __init__(self, settings=()):
        self.settings = dict(settings)

    def allows(self, kw):
        return all(k in self.settings and (self.settings[k] is None or self.settings[k](v)) for k, v in kw.items())

    def later(self, msgs, i):
        """What of the messages from i on has changed the text in front of i: messages that have the same effect on it"""
        return ()


class Kept:
    """The text of one prompt up to its last cut. cuts: [(message, end of the text in front of it, a note)]"""
    __slots__ = ("msgs", "tools", "key", "text", "cuts")

    def __init__(self, msgs, tools, key, text, cuts):
        self.msgs, self.tools, self.key, self.text, self.cuts = msgs, tools, key, text, cuts


class Texts:
    """The latest prompts' texts, the latest used last"""

    def __init__(self, cap=TEXT_BYTES, most=TEXTS):
        self.all, self.cap, self.most, self.lock = [], cap, most, threading.Lock()

    def find(self, msgs, tools, key):
        """(the kept text that shares most messages with these, how many)"""
        best, n = None, 0
        for e in reversed(self.all):  # (the list is replaced, never changed)
            if e.msgs[0] is msgs[0] and e.tools is tools and e.key == key:
                k = shared(e.msgs, msgs)
                if k > n:
                    best, n = e, k
        return best, n

    def keep(self, new, old, n):
        """new: Kept. old: the one it goes on from with n messages; it goes, unless it goes on in another way itself"""
        if old is not None and n < len(old.msgs) - 4:
            old = None
        with self.lock:
            left = [e for e in self.all if e is not old]
            size = sys.getsizeof(new.text) + sum(sys.getsizeof(e.text) for e in left)
            while left and (size > self.cap or len(left) >= self.most):
                size -= sys.getsizeof(left.pop(0).text)
            self.all = left + [new]


class Settled:
    """write(messages, tools, open, settings): the template (open: with the head of the reply to come at the end); day(): what it
    takes from the calendar"""

    def __init__(self, write, rule, day=lambda: ()):
        self.write, self.rule, self.day, self.texts, self.heads, self.seen = write, rule, day, Texts(), {}, set()

    def part(self, msgs, settings, key, open_, behind=()):
        """The text of messages from the middle of a conversation; behind: what stands behind them there (Rule.later)"""
        h = self.heads.get((key, len(behind)))
        if h is None:
            head = self.write([USER], None, False, settings)
            if len(self.heads) >= 256:
                self.heads.clear()
            h = self.heads[key, len(behind)] = head, self.write([USER, *behind], None, False, settings)[len(head):] if behind else ""
        head, end = h
        text = self.write([USER, *msgs, *behind], None, open_, settings)
        if not text.startswith(head) or not text.endswith(end):
            raise jinja2.TemplateError("another text as a part")
        return text[len(head):len(text) - len(end)]

    def text(self, msgs, tools, settings):
        """The text of the whole prompt, as write() gives it. None: not kept (render it whole)"""
        c = last_turn(msgs)
        if c < MIN_CUT or msgs[0].__class__ is not Msg or msgs[c].__class__ is not Msg or not self.rule.allows(settings):
            return None
        rule, key = self.rule, (self.day(), repr(sorted(settings.items())))
        try:
            tail = self.part(msgs[c:], settings, key, True)
            old, n = self.texts.find(msgs, tools, key)
            cuts = old.cuts if old is not None else []
            while cuts and not (cuts[-1][0] < n and cuts[-1][2] == rule.later(msgs, cuts[-1][0])):
                cuts = cuts[:-1]
            if cuts:
                i, end, _ = cuts[-1]
                text = old.text[:end]
                if i < c:
                    text += self.part(msgs[i:c], settings, key, False, rule.later(msgs, c))
        except Exception as ex:  # (the template refuses the messages, or only a part of them: what it says about the whole prompt counts)
            if not isinstance(ex, jinja2.TemplateError) and type(ex) not in self.seen:
                self.seen.add(type(ex))
                print(f"kept prompt text: {type(ex).__name__}, such prompts are rendered whole", flush=True)
            return None
        if not cuts:
            whole = self.write(msgs, tools, True, settings)
            if not whole.endswith(tail):
                return whole
            text = whole[:len(whole) - len(tail)]
        if (not cuts or cuts[-1][0] < c) and key[0] == self.day():
            self.texts.keep(Kept(msgs[:c + 1], tools, key, text, cuts + [(c, len(text), rule.later(msgs, c))]), old, n)
        return text + tail
