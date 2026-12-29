"""Muse Glimmer 1.5 and gpt-oss: the date a conversation keeps (server/formats/dates.py Dates), with and without its memo (QE_GL_DATE_MEMO, on by default).
A conversation keeps the date of its first request across midnight; a new one gets today's. With the memo a kept message (core/history.py Msg)
is serialized once: a second request of the same conversation hashes no message text again (480K tokens: 11 ms of every first token before).

  python3 tests/test_glimmer_dates.py     (QE_GPTOSS_MODEL, QE_GLIMMER_MODEL: also with the models' own templates)"""
import os
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import formats.dates as fg  # noqa: E402
from core.history import Msg  # noqa: E402

SYS = {"role": "system", "content": "You are terse."}
U1 = {"role": "user", "content": "x" * 200000}
A1 = {"role": "assistant", "content": "Done."}
U2 = {"role": "user", "content": "And again?"}


def run(memo, kept):
    fg.Dates.MEMO = memo
    day = ["2026-12-26"]
    d = fg.Dates(today=lambda: day[0])
    wrap = Msg if kept else dict
    s, u1, a1, u2 = (wrap(m) for m in (SYS, U1, A1, U2))
    calls = [0]
    real = fg._digest

    def counted(x):
        calls[0] += 1
        return real(x)
    fg._digest = counted
    try:
        first = d.of([s, u1])                                  # new: today's
        day[0] = "2026-12-27"                                  # midnight
        again = d.of([s, u1, a1, u2])                          # the same conversation, its second turn: the first date
        n0 = calls[0]
        third = d.of([s, u1, a1, u2, dict(A1), dict(U2)])      # and its third
        fresh = d.of([s, wrap({"role": "user", "content": "other"})])   # another conversation: today's
        return first, again, third, fresh, calls[0] - n0
    finally:
        fg._digest = real


fails = 0
if "QE_GL_DATE_MEMO" not in os.environ:
    fails += not fg.Dates.MEMO
    print(f"{'ok  ' if fg.Dates.MEMO else 'FAIL'} the memo is on by default, on every system")
off = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import formats.dates as g; print(g.Dates.MEMO)", os.path.join(HERE, "..", "server")],
                     env=dict(os.environ, QE_GL_DATE_MEMO="0"), capture_output=True, text=True).stdout.strip()
fails += off != "False"
print(f"{'ok  ' if off == 'False' else 'FAIL'} QE_GL_DATE_MEMO=0 turns it off")
for memo in (False, True):
    for kept in (False, True):
        first, again, third, fresh, hashed = run(memo, kept)
        ok = (first, again, third, fresh) == ("2026-12-26", "2026-12-26", "2026-12-26", "2026-12-27")
        # memo and kept messages: the third request hashes only the new conversation's user message (1); else every message of the root again
        ok_hash = hashed == 1 if memo and kept else True
        fails += not (ok and ok_hash)
        print(f"{'ok  ' if ok and ok_hash else 'FAIL'} memo={memo} kept={kept}: {first} {again} {third} {fresh}, digests after the second request {hashed}")


def prompts(name, src):
    """The prompts of two turns with midnight between them, and of the same conversation after a restart of the server and at its next turn"""
    from datetime import datetime
    import formats
    import formats.template as ft
    F = formats.get(name)
    day = [datetime(2026, 12, 26, 23, 59)]
    clock = types.SimpleNamespace(now=lambda: day[0])
    today = lambda: day[0].strftime("%Y-%m-%d")  # noqa: E731
    real, ft.datetime = ft.datetime, clock
    keep, F.dates = getattr(F, "dates", None), fg.Dates(today=today)
    try:
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".jinja", encoding="utf-8") as f:
            f.write(src)
            f.flush()
            g = types.SimpleNamespace(tmpl=ft.Template(f.name, F), marks=None, profile=types.SimpleNamespace(defaults={}))
        talk = [SYS, {"role": "user", "content": "Hello"}]
        more = talk + [A1, U2]
        write = lambda m, **kw: F.render(g, [Msg(x) for x in m], None, kw, None, False)  # noqa: E731
        first = write(talk)
        day[0] = datetime(2026, 12, 27, 0, 1)
        out = [first, write(more), write([SYS, {"role": "user", "content": "New"}]), write(more, current_date="1999-01-01")]
        F.dates = fg.Dates(today=today)                        # a restart: the cache is empty too
        out.append(write(more))
        day[0] = datetime(2026, 12, 28, 0, 1)
        return out + [write(more + [A1, U2])]
    finally:
        ft.datetime, F.dates = real, keep


# the lines of the templates that matter here; QE_GPTOSS_MODEL, QE_GLIMMER_MODEL: a directory with the model's own chat_template.jinja
TAIL = "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}<|start|>assistant"
OSS = """{%- macro head() -%}
Current date: {{ strftime_now("%Y-%m-%d") }}
{%- endmacro -%}
<|start|>system<|message|>{{ head() }}<|end|>""" + TAIL
GLIMMER = """{%- set current_date = current_date | default(strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}
<|start|>system<|message|>Current date: {{ current_date }}<|end|>""" + TAIL
CASES = [("harmony", "a small template", OSS), ("glimmer", "a small template", GLIMMER)]
for name, var in (("harmony", "QE_GPTOSS_MODEL"), ("glimmer", "QE_GLIMMER_MODEL")):
    f = os.path.join(os.environ.get(var, ""), "chat_template.jinja")
    if os.environ.get(var) and os.path.exists(f):
        CASES.append((name, "its own template", open(f, encoding="utf-8").read()))
for name, which, src in CASES:
    from formats import _REGISTRY
    if name not in _REGISTRY:   # (an export without this family)
        continue
    a, b, new, client, again, later = prompts(name, src)
    head = a[:a.rindex("<|start|>assistant")]
    for what, ok in (("a conversation goes on after midnight: the same text in front", "2026-12-26" in a and b.startswith(head) and "2026-12-27" not in b),
                     ("a new one gets today's date", "2026-12-27" in new and "2026-12-26" not in new),
                     ("a client can set it (chat_template_kwargs current_date)", "1999-01-01" in client),
                     ("after a restart: one date again, kept past the next midnight", "2026-12-27" in again and later.startswith(again[:again.rindex("<|start|>assistant")]))):
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}, {which}: {what}")
print("passed" if not fails else f"{fails} failed")
sys.exit(1 if fails else 0)
