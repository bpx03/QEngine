"""What was measured about the formats of the K/V cache (kv_measured.json, written by kv_speed.py), in words for the setup. Percentages only: how fast a model is depends on the computer; how much a
format changes that depends far less on it."""
import functools
import json
import os

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kv_measured.json")
PAGE = "https://github.com/bpx03/QEngine/blob/main/docs/kv-speeds.md"
SMALL = 2                                                       # percent: less than that is called the same


@functools.lru_cache(1)
def load():
    with open(FILE, encoding="utf-8") as f:
        return json.load(f)["models"]


def percent(new, old, spread=0.):
    """0 for less than SMALL, before it is rounded: 1.6 % is the same, not 2 %; and for less than spread (0.03 = 3 %), what the runs differ among themselves"""
    d = (new / old - 1) * 100
    return 0 if abs(d) < max(SMALL, spread * 100) else round(d)


def between(x, base, what, at):
    """percent() of two measured formats. Runs from 304 to 313 and from 309 to 321 say nothing about the format: a difference counts from both spreads together (they were kept for writing)"""
    return percent(x[at][what], base[at][what], x[at]["spread"] + base[at]["spread"] if what == "write" else 0.)


def speed(model, bits, usual):
    """what the format does to the speed, against the usual one of the model; "" when that was not measured"""
    m = load().get(model, {}).get("speed", {})
    base, x = m.get(usual), m.get(bits)
    if not base or not x or bits == usual:
        return ""

    def word(what, at):
        d = between(x, base, what, at)
        return "as fast" if not d else f"about {abs(d)} % {'faster' if d > 0 else 'slower'}"
    near, late, read = word("write", "short"), word("write", "long"), word("read", "long")
    if near == late == read == "as fast":
        return "writes and reads as fast"
    long = f"in conversations of {round(base['long']['tokens'] / 1000, -1):.0f}K tokens"
    write = f"writes {near}" if near == late else f"writes {late} {long}" + ("" if near == "as fast" else f", {near} in short ones")
    return write + f"; reads {read}"
