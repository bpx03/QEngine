"""What the estimates are based on: starts.json, starts of real servers, ours and those that users sent in (share.py, add_result.py).

basis(): the sentence of the wizard's summary, counted from the file for this model, these cards and these settings. compare(): what a start really took against its
estimate. tests/test_setup_sizing.py holds sizing.py against the same file."""
import collections
import json
import os
import re

from . import sizing

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "starts.json")
CARD_OFF, POOL_OFF, CTX_OFF = 2.0, 0.10, 0.05    # more than this between estimate and start is worth a word: GB of a card, parts of the tokens


def load(path=FILE):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d.get("starts"), list) else {"starts": []}
    except (OSError, ValueError, AttributeError):
        return {"starts": []}


def kind(name):
    """NVIDIA GeForce RTX 3090 -> RTX 3090"""
    return re.sub(r"^(NVIDIA )?(GeForce )?", "", (name or "").strip())


def size(card):
    return round((card.get("total_mb") or 0) / 1024)


def cards_of(start, data):
    """its cards with their names"""
    return [dict(c, name=kind(c.get("name") or data.get("card") or "?")) for c in start["cards"]]


def computer(start, data):
    """the computer of a start as sizing.plan() takes it"""
    return dict(cards=[dict(c, index=i, arch=c.get("arch", "8.6")) for i, c in enumerate(cards_of(start, data))], ram_total_gb=start.get("ram_total_gb") or data.get("ram_total_gb"), ram_free_gb=None)


def manner(model, choice, p):
    """the settings that decide where the memory goes; a length or a number of conversations is no other manner"""
    c = {k: str(v).lower() for k, v in (choice or {}).items() if v is not None}
    can, first = sizing.CAP["models"][model]["can"], lambda k: ((can.get(k, {}).get("options") or [[""]])[0][0])
    return (p["kv_form"], p["kv_place"], c.get("weights", "fast"), c.get("checkpoint", first("checkpoint")), c.get("split", "auto"), c.get("drafts", "auto") == "off",
            c.get("vision", str(int(can.get("images", {}).get("d") == "on"))) in ("1", "true"))


def named(cards):
    """one RTX 3090, 2 x RTX 3090; "cards like yours" for a mixture or a long name"""
    names = {kind(c.get("name")) for c in cards}
    one = next(iter(names)) if len(names) == 1 else ""
    return "cards like yours" if not one or len(one) > 24 else f"one {one}" if len(cards) == 1 else f"{len(cards)} x {one}"


def real(n):
    return f"{n} real start{'' if n == 1 else 's'}"


def basis(model, cards, choice, p, data=None):
    """(the sentence, what is new about this case: "cards", "settings" or ""). cards: those that are used; p: the plan"""
    data = data or load()
    rows = [(s, cards_of(s, data)) for s in data["starts"] if s["model"] == model]
    if not rows:
        return "Estimate. No start of this model is known yet, so it can be off.", "cards"
    sizes, kinds = sorted(map(size, cards)), sorted(kind(c.get("name")) for c in cards)
    large = [(s, c) for s, c in rows if len(c) == len(cards) and all(abs(a - b) < 2 for a, b in zip(sorted(map(size, c)), sizes))]
    same = [(s, c) for s, c in large if sorted(x["name"] for x in c) == kinds and not s.get("held")]
    if same:
        mine, n, users = manner(model, choice, p), len(same), sum(1 for s, _ in same if s.get("issue"))
        like = sum(1 for s, _ in same if manner(model, s["choice"], sizing.plan(model, computer(s, data), s["choice"])) == mine)
        how = "with settings like these" if like == n == 1 else "all with settings like these" if like == n else f"{like} of them with settings like these" if like else "but with other settings"
        by = f" ({'' if users == n > 1 else f'{users} ' if n > 1 else ''}{'all ' if users == n > 1 else ''}from users)" if users else ""
        return f"Estimate, checked against {real(n)} of this model on {named(cards)}{by}, {how}.", "" if like else "settings"
    no = f"Estimate. No start of this model on {named(cards)} is known yet"
    if large:
        there = sorted({x["name"] for _, c in large for x in c})
        held = f", held to {sizes[0]} GB" if all(s.get("held") for s, _ in large) else ""
        return f"{no}; checked against {real(len(large))} on cards with as much memory ({', '.join(there)}{held}).", "cards"
    groups = collections.Counter((tuple(sorted(map(size, c))), tuple(x["name"] for x in c)) for s, c in rows if not s.get("held"))
    far = lambda g: (abs(len(g[0]) - len(cards)), abs(sum(g[0]) - sum(sizes)), -groups[g])
    near = min(groups, key=far, default=None)
    if near is None:
        return no + ", so it can be off.", "cards"
    what = named([dict(name=x) for x in near[1]]) if len(set(near[1])) == 1 else " + ".join(near[1])
    return f"{no}, so it can be off. The nearest: {real(groups[near])} on {what} ({near[0][0]} GB).", "cards"


def compare(est, took, lent=False):
    """[(what, came, estimated, is that clearly another value)] of a start: est: the plan, took: as in the file of the last start"""
    out, far = [], lambda a, b, part: abs(a - b) > part * max(a, b, 1)
    if took.get("context"):
        a, b = took["context"], est["ctx"]
        out.append(("one conversation", sizing.tok(a), sizing.tok(b), sizing.tok(a) != sizing.tok(b) and far(a, b, CTX_OFF)))
    if took.get("pool_tokens") and not lent:
        a, b = took["pool_tokens"], est["pool_tokens"]
        out.append(("all together", sizing.tok(a), sizing.tok(b), far(a, b, POOL_OFF)))
    used, want = [c.get("used_gb") for c in took.get("cards") or []], est["vram_gb"]
    if used and len(used) == len(want) and all(isinstance(x, (int, float)) for x in used):
        a, b = max(zip(used, want), key=lambda x: abs(x[0] - x[1]))
        out.append(("a card", f"{a:.1f} GB", f"{b:.1f} GB", abs(a - b) > CARD_OFF))
    return out
