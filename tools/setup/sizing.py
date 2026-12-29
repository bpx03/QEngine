#!/usr/bin/env python3
"""What fits: context, room for all conversations, card memory and RAM of a model on a computer, before anything is loaded.

  plan(model, hw, choice)   what the engine would do with these settings
  recommend(model, hw)      the settings for people who press Enter
  costs(model, hw)          every setting with what its values take of the cards and of the RAM; the wizard and the docs take their words from the same functions

Every number is computed from the sizes of the model (SIZES: bytes that every card holds whole, bytes that the cards share, bytes of a
position) by the rules with which the engine divides them. Where a rule is written down in a C++ header that needs no CUDA, it stands here
in the same form, and tests/test_setup_sizing.py compares the two; the rest is held against logs of real starts (tools/setup/starts.json).
What hangs on the driver and not on the model (CUDA's own memory on a card) is DRIVER and OWN.

Everything is rounded to the careful side: a context that is called possible must not be lowered by the engine.
Bytes inside, GB (1e9) outside; `ram_total_gb`, `ram_free_gb` of hw are GiB, as the system counts.
  python3 tools/setup/sizing.py MODEL 2x24:64 [max_ctx=1M ...]        the plan
  python3 tools/setup/sizing.py --costs MODEL 2x24:64 [kv_bits=4 ...]  all settings with their memory, a table in Markdown
"""
import json
import math
import os
import re
import sys

GB, GIB, MIB = 1e9, 1 << 30, 1 << 20
K, M = 1024, 1024 * 1024
DRIVER = 400 / 24576   # of a card's memory, what the driver keeps (nvidia-smi: memory.reserved)
OWN = 0.45e9           # CUDA's own memory of a process on a card
DESKTOP = 1.0e9        # what a screen takes when nobody has measured it
BUSY = 3e9             # more than this in use is not a desktop but another model, which ends before ours starts
CAREFUL = 0.97         # of a pool that was computed and not measured


# ---------------------------------------------------------------- the models
# whole: bytes that every card holds; shared: bytes that the cards divide among themselves (weights and buffers together, without K/V and experts).
SIZES = {
    # q27/kv_plan.inc plan_slots; q27/config.h (16 full-attention layers + the MTP layer, 4 K/V heads of 256)
    "qwen27": dict(layers=16, heads=4, row={"16": 512, "8": 256, "4": 144}, stage=512, mtp={"16": 1024}, whole=1.30e9, shared=16.74e9, uneven=0.50e9, draft=(0.46e9, 0.86e9),
                   state=0.328e9, int8=12.8e9, embed=2.54e9, snap=0.167e9),
    # gptoss/load.cuh ctx_row_bytes, ctx_fit; capi.cpp qe_create (384 + 320 MiB stay free)
    "gpt-oss": dict(layers=18, heads=8, row={"16": 256, "12": 164, "8": 132}, whole=1.42e9, shared=63.5e9, head=0.239e9, keep=704 * MIB),
    # inkling/memory.inc fit_memory, ctx_tok_bytes, ring_b; kv_form.h (8 full-attention applications, 8 K/V heads: bytes of a row of K and V; the short-range layers have BF16 in every format)
    "inkling": dict(heads=8 * 8, row={"16": 512, "8": 260, "4": 144}, most=2095104, draft_row=2 * 8 * (128 + 4), ring=40 * 2 * 8 * 2048 * 128 * 2 + 48 * 6 * (1024 + 2304) * 4, whole=0.53e9, shared=17.52e9,
                    fixed={1: 2.74e9, 2: 3.23e9}, chunk=1 << 21, original=0.40e9, asks=1048576),   # asks: without --max-ctx the server asks for this much (server/core/args.py)
    # glimmer/exchange_cards.h (card_need, positions), attention_plan.h (pages), engine.cu alloc_pool; kv_form.h: pages of the 39 short-range layers of a conversation, both K/V heads (KvSet::rings), and the
    # units of host memory of their last 2,048 positions (host_units), by format; the 13 long-range layers have 4 bits in every format
    "glimmer": dict(page=64 * 17024, page_pos=512, window={"8": 78, "16": 156, "4": 48}, units={"8": 78, "16": 152, "4": 48}, unit=565248, heads=2, rings=40, whole=13.0e9, head=0.69e9, draft=(0.18e9, 1.28e9), bufs=0.99e9, keep=0.6e9, parts=0.70e9),
    # qfn/exchange_pp_plan.h (tp_fixed_need, tp_fixed_real, small_*), load_alloc.cuh alloc_state; an expert group is a quarter of an expert
    "qwen4": dict(layers=10, groups=40 * 256 * 4, group=405504, group6=602112, table=20.8e9, fixed=2.0e9, dense=(1.16e9, 2.2e9), second=4.5e9, native=1048576, states=7 * 0.117e9),
    "flash": dict(layers=12, groups=48 * 512 * 5, group=506880, table=51.8e9, fixed=1.3e9, native=262144,
                  states=0.209e9 + 6 * 0.119e9),   # (a copy of 57.5K tokens is 1.75 GB, half of it states)
    # mistral5/step_vram.cuh, memory_need.cuh (all of 27B experts: 46.22 GiB), memory_one.h, memory_start.h; GiB
    "mistral5": dict(experts=46.22, other=(0.277, 5.722), other_original=(0.036, 7.696), steps=0.12, later=(0.70, 0.17), own=0.45, layer_expert=46.22 * 28 / 29 / 512, page=64 * K,
                     embed=1.61e9, gives=0.20, own_rows=(0.82, 0.63, 0.10),
                     row={"8": 528, "4": 272, "16": 1024}, index=132, state={"8": 28 * 835584, "4": 29786112, "16": 42614784}, mtp=(0.017, 0.153),
                     select={"8": (3, 3, 3, 3), "4": (3, 3, 3, 3), "16": (3, 3, 3, 3)}),   # select: blocks of a selection that an SM holds, on 1 to 4 cards (tests/mistral5_select_regs.py reads them from the kernels); kv_form.h: bytes of a K/V row, its index row; memory_need.cuh start_parts: a state on four cards; step_vram.cuh other_bytes: the MTP layer without its experts
    # glm/load.cuh, memory_lend.cuh, format_kv.h (12 layers: a row a token, an index key for 4): one conversation at a time on the cards, in the memory of the expert cache
    "glm": dict(experts=158.5e9, whole=2.3e9, shared=9.7e9, kv={"16": 12 * (1024 + 512 // 4), "8": 12 * (512 + 128 // 4), "4": 12 * (272 + 128 // 4)}, slice=4.51e6, idle=32e9),
    # dsv4/load_slots.cuh, load_host.cuh: K/V in the memory of the expert pool. kv: rows of a token, three sources with a row for two tokens and one with a row each (load_cards.cuh kv_size), kv_row_b + ik_row_b
    # of engine.h; rope: on the cards beside them, cos and sin of two kinds of 32 fp32 values a position (load_cards.cuh), which a conversation in RAM does not have
    "deepseek": dict(experts=156.9e9, whole=1.9e9, shared=7.2e9, kv={"16": 5 * (1024 + 256) // 2, "4": 5 * (288 + 68) // 2}, rope=4 * 32 * 4, base_ctx=32768, idle=32 * GIB, least=0.10),
}
# the image encoder: (bytes of one card that it keeps, bytes of RAM). server/features/vision.py: the 27B keeps all of it on the last card, Flash-Next streams the blocks from
# RAM, Qwen4 takes card memory only while an image is read; vision_deepseek.py (first card), vision_mistral.py (3.34 GB in RAM, borrows pages of the pool), src/models/glimmer/vision.cu
IMAGES = {"qwen27": (1.42e9, 0.), "flash": (0.73e9, 0.8e9), "qwen4": (0., 0.93e9), "deepseek": (0.73e9, 0.97e9), "mistral5": (0., 3.34e9), "glimmer": (0., 1.7e9)}
VECTOR = 5e6           # a steering vector on every card, at most: [2 modes][layers][width] floats (src/common/steer.h), 1 MB on Flash-Next
FORMS = {"bf16": ("16", "16-bit"), "k12": ("12", "12-bit keys"), "fp8": ("8", "8-bit"), "8": ("8", "8-bit"), "4": ("4", "4-bit")}   # kv of size_facts: --kv-bits, name


def forms(model):
    """[(name in size_facts.kv, --kv-bits, what it is called)] of the formats in which this model stores conversations, the default first: "d" of kv_format in capabilities.json"""
    m = CAP["models"][model]
    kv, short = m["can"]["kv_format"], m["can"]["kv_format"].get("short", {})
    out = [(k, FORMS[k][0], short.get(k, FORMS[k][1])) for k in m["size_facts"]["kv"]]
    return sorted(out, key=lambda x: x[1] != kv["d"].split("-")[0])


TALK = 100000          # tokens of the conversation that the texts about idle ones count with


def idle_size(model, bits):
    """What a conversation keeps in RAM while it waits: (bytes a token, bytes of its states). The rows are copied as they are; the number of states is the usual one"""
    s = SIZES[model]
    if model == "qwen27":
        return s["heads"] * (s["layers"] * 2 * s["row"].get(bits, 256) + s["mtp"].get(bits, 512)), 3 * s["snap"]          # its end and two states before it (QE_ARCH_SUBS)
    if model == "gpt-oss":
        return s["layers"] * s["heads"] * s["row"].get(bits, 256), 0.
    if model == "inkling":
        return s["heads"] * s["row"][bits] + s["draft_row"], 2 * s["ring"]                                                    # the ring of the short-range layers, and one before the last answer
    if model == "glimmer":
        return 4 * s["unit"] / 512, 2 * (s["units"][bits] + s["rings"]) * float(s["unit"])                 # engine.h PAGE_UNITS, win_units(), UNIT_AT; two windows: at its end and before the newest message (capi_srv.h; measured 2026-12-29: 0.61 GB for two conversations of 34,548 tokens)
    if model in ("flash", "qwen4"):
        return (s["layers"] + 1) * (kv_layer(bits) + 64.), s["states"]
    if model == "mistral5":
        return 9 * (s["row"][bits] + s["index"]), 3 * 70e6                                                                           # state_bytes() of step_pool.cuh
    if model == "glm":
        return s["kv"][bits], 2 * 0.156e9                                                                    # its states twice, at its end and before the newest message (measured 2026-12-29: 1.70 GB for two of 35,595 tokens)
    return s["kv"][bits], 0.02e9                                                                           # deepseek, dsv4/kv_seq.cuh: the rows without the rope tables


# ---------------------------------------------------------------- amounts
def tokens(v):
    """800K, 2.5M, 2,5m or a number -> tokens (K = 1024); None: no amount"""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v)
    x = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*([kKmM]?)\s*", str(v))
    if not x:
        return None
    n = float(x[1].replace(",", "."))
    if x[2] in "kK" and x[2] and x[1] in ("131", "262", "524"):   # the names of 2^17, 2^18, 2^19
        return {"131": 131072, "262": 262144, "524": 524288}[x[1]]
    return int(n * {"": 1, "k": K, "m": M}[x[2].lower()])


def gigabytes(v):
    """20GB, 20 -> bytes; None: no amount"""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v * GB
    x = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*(?:gi?b?)?\s*", str(v), re.I)
    return float(x[1].replace(",", ".")) * GB if x else None


def tok(n):
    """262144 -> 262K, 1048576 -> 1M: about, never more than it is"""
    if n >= M or n > 950000 and n % K:
        return f"{math.floor(n / M * 100) / 100:g}M"
    return f"{n // K}K" if n % K == 0 and n not in (131072, 262144, 524288) else f"{int(n) // 1000}K"


def gb(b):
    return f"{b / GB:.1f} GB" if b < 9.95e9 else f"{b / GB:.0f} GB"


def kb(b):
    """bytes of a token: 1 KB = 1,000 bytes, as GB"""
    return f"{b / 1000:.1f} KB"


# ---------------------------------------------------------------- the RAM plan of the engines: src/common/memory_budget.h plan()
def server_ram(model, n):
    """bytes of RAM that a server of this model takes on n cards beside what the rules here count by themselves (experts, tables, conversations, image encoder, buffers that grow with a setting): measured,
    measured.json, made by measured.py from the starts of audit.py. A number of cards without a start gets the largest of the model"""
    x = MEASURED["server_gb"][model]
    return x.get(str(n), max(x.values())) * 1e9


def host_plan(total, avail=None, margin=None, base=6e9, fixed=0., experts=0., table=0., arch_def=0., pref_def=0., arch_user=None, kv_want=0., kv_seats=0., kv_one=0., kv_tok=13520., needs_archive=False, reserve=None):
    """What the RAM of the machine is divided into: {archive, prefix, table_pinned, kv, pinned, left}"""
    avail = total if avail is None else avail
    margin = max(8e9, 0.05 * total) if margin is None else margin
    f01 = lambda b: 0. if b <= 0 else math.floor(b / 1e8) * 1e8
    room, now = total - (max(8e9, 0.08 * total) if reserve is None else reserve) - base - fixed - experts, avail - margin - experts
    kv, pinned = 0., False
    if kv_want > 0:
        most = min(room, now)
        one, seats = min(kv_want, kv_one), min(max(kv_seats, min(kv_want, kv_one)), kv_want)
        kv, pinned = kv_want, table > 0
        rows = lambda b: math.floor(b / kv_tok) * kv_tok
        for least in (seats, one):
            if (table if pinned else 0) + kv > most:
                kv = max(least, rows(most - (table if pinned else 0)))
        if (table if pinned else 0) + kv > most and pinned:
            pinned = False
            kv = min(max(rows(most - 12e9), one), kv_want)
    elif table > 0:
        archive_on = arch_user != 0 and (bool(arch_user) or arch_def > 0)
        pinned = table + (min(8e9, arch_def + pref_def) if archive_on else 0.) <= room
    left = room - (table if pinned else 0.) - kv
    if table > 0 and not pinned:
        left -= f01(min(12e9, max(0., left) / 2))
    left = max(0., left - margin)
    p, a = pref_def, arch_def
    if arch_user is not None:
        a = arch_user
    elif arch_def > 0:
        a = max(a, f01(max(0., left - p) / 3))
    if a <= 0 and needs_archive:
        p = 0.
    if a + p > left:
        if arch_user is not None:
            p = min(p, f01(max(0., left - a)))
        else:
            p = f01(p * left / (a + p))
            a = f01(left - p)
    return dict(archive=a, prefix=p if a > 0 or not needs_archive else 0., table_pinned=pinned, kv=kv, pinned=experts + (table if pinned else 0.) + kv, left=room - (table if pinned else 0.) - kv)


# ---------------------------------------------------------------- qfn/exchange_pp_plan.h
def kv_layer(bits):
    return 576. if bits == "4" else 1040.


def tp_fixed_need(n, seats, ctx, bits="8", s16=False):
    return 1.58e9 + 5.46e9 / n + (seats - 1) * (0.206e9 - (0.0315e9 if s16 else 0.)) / n + (24.8e3 - 13. * (1040. - kv_layer(bits))) * ctx / n + 0.9e9


def tp_fixed_real(n, seats, ctx, bits="8"):   # Qwen4
    return 3.9e9 + 2.2e9 / n + (seats - 1) * 0.117e9 / n + 1.1 * 10 * (kv_layer(bits) + 64.) * ctx / n + 0.5e9


def ctx_fit(ctx, free, need):
    least = min(8192, ctx)
    while ctx > least and need(ctx) > free:
        ctx = max(least, (ctx - max(ctx // 8, 8192)) // 8192 * 8192)
    return ctx


def small_need(seats, ctx, bits="8", pool=0, n=1):
    return tp_fixed_real(n, seats, ctx, bits) + (704. * ((pool - ctx) / n + 512.) if pool > ctx else 0.)


def small_slots(free, ctx, bits="8", ram=False, n=1):
    if n == 2 and not ram:
        for s in (16, 8):
            if small_need(s, ctx, bits, 0, n) + 2e9 <= free:
                return s
    c = min(ctx, 32768)
    return next((s for s in (4, 2) if small_need(s, c, bits, s * c if ram else 0, n) <= free), 1)


def small_card(n, total):
    return (n == 1 and total < 18 * GIB) or (n == 2 and total < 14 * GIB)


# ---------------------------------------------------------------- glimmer/exchange_cards.h
def gl_card_need(n, r, whole, slots, bits="8"):
    g = SIZES["glimmer"]
    rings = slots * ((g["window"][bits] if whole or n < 3 or r != 1 else 0) + g["rings"] // n) * g["page"]
    return (13.0e9 if whole else 13.0e9 / n) + 0.9e9 + (1.6e9 if whole else 0.5e9) + (0. if r else 0.7e9) + rings


def gl_fits_whole(n, r, free, slots, bits="8"):
    return free >= gl_card_need(n, r, True, slots, bits) + (0.55e9 if n < 3 or r != 1 else 0.)


def gl_positions(n, r, free, slots, bits="8"):
    g = SIZES["glimmer"]
    left = free - g["keep"] - gl_card_need(n, r, n == 1 or gl_fits_whole(n, r, free, slots, bits), slots, bits)
    if n == 3 and r == 1:
        return 1e18 if left > 0 else 0.
    return max(0., left) / g["page"] / (g["heads"] if n == 1 else 1) * g["page_pos"]


def gl_choose(free, keep, slots, bits="8"):
    """places of the cards that the engine takes, in its order: free, keep: bytes, one value a card"""
    room = [f - (k - 0.6e9) for f, k in zip(free, keep)]
    alone = [min(gl_positions(1, 0, x, slots, bits), 1048576.) for x in room]
    best = max(range(len(free)), key=lambda i: (alone[i], -i))
    for n in range(min(3, len(free)), 1, -1):
        i = sorted(sorted(range(len(free)), key=lambda k: -int(free[k] / 2e9))[:n])
        if n == 3:
            for k in (0, 2):
                if free[i[k]] < min(free[i[1]], free[i[2 - k]]) - 2e9:
                    i[k], i[1] = i[1], i[k]
                    break
        if min(min(gl_positions(n, r, room[k], slots, bits) for r, k in enumerate(i)), 1048576.) >= max(4096., alone[best]):
            return i
    return [best]


# ---------------------------------------------------------------- mistral5/memory_start.h start_plan (four cards), memory_one.h (one card)
def m5_other(n, original=False):
    a, b = SIZES["mistral5"]["other_original" if original else "other"]
    return a + b / n


def m5_share(n):
    """of the experts' rows, the largest share of a card: steps of 32 of 4,096"""
    return math.ceil(4096 / n / 32) * 32 / 4096


def m5_layer(n):
    """GiB of a card that the MTP layer takes; without drafts it is not loaded"""
    a, b = SIZES["mistral5"]["mtp"]
    return SIZES["mistral5"]["experts"] / 29 * m5_share(n) + a + b / n


def m5_fixed(n, original=False, drafts=True):
    """GiB of a card in front of the pool, 32 rows, without what grows with the context (memory_need.cuh fixed_need), conversations in 8 bits"""
    s = SIZES["mistral5"]
    return s["experts"] * m5_share(n) + m5_other(n, original) + s["steps"] + s["later"][0] + s["later"][1] / n + s["own"] - (0. if drafts else m5_layer(n))


def m5_prompt(n, ctx, ram, bits):
    """GiB of a card that the rows of the history which a prompt brings along take more than in 8 bits (prefill.cuh PfCard::rows: kv_split.h kv_rows_bytes, state_split.h KWIN)"""
    window = min(ctx, math.ceil(132096 * (2 if n < 2 else min(n, 3)) / (K * n)) * K * n)
    return (SIZES["mistral5"]["row"][bits] - 528) * (max(window, ctx / n) if ram else window * (n - 1) / n) / GIB


def m5_grows(n, rows):
    return rows * 4. / n + (n - 1) * 132. / n + 66.


def m5_start(free, fixed, want, bits="8", row=0.082 / 24, cold=18.25e6 / GIB, most=512, ram=False, rows=32, set_kv=False, set_rows=False):
    """four cards: (K/V in RAM, rows of a step, row cache, experts a layer in RAM, context, pool, ok)"""
    kv, state = SIZES["mistral5"]["row"][bits], SIZES["mistral5"]["state"][bits] / GIB
    def gib(ram, rows, cache, c, ctx, pool):
        return fixed - (32 - rows) * row - c * cold + min(rows, 8) * state + (ctx * m5_grows(4, rows) + pool * 9. * (136 if ram else kv + 132) / 4 + (9. * cache * (kv + 8) if ram else 0.)) / GIB
    want = max((want + 4095) // 4096 * 4096, 8192)
    n = 96 if want > 262144 else 32
    to = [(want, 1000000, n), (want, want, n)]
    if want > 262144:
        to += [(262144, 1000000, 32), (262144, 262144, 32)]
    to += [(c, 0, 512) for c in range(min(want, 262144), 8191, -4096)]
    for ctx, pool, cmost in to:
        pool, cmost, p = max(ctx, pool), min(cmost, most), [ram, rows, 32768]
        fits = lambda c=0: gib(p[0], p[1], p[2], c, ctx, pool) <= free
        if fits():
            return (*p, 0, ctx, pool, True)
        if not set_kv:
            p[0] = True
            if fits():
                return (*p, 0, ctx, pool, True)
        def less():                                                    # the row cache for these rows, then experts
            if p[0]:
                p[2] = min(32768, max(8192, 512 * p[1]))
                if fits():
                    return 0
            k = max(0, int((gib(*p, 0, ctx, pool) - free) / cold) + 1)
            return k if k <= cmost else None
        k = less()
        if k is None and not set_rows:                                 # rows last: 24 of them take what five experts do
            for r in (16, 8):
                if r < p[1] and k is None:
                    p[1] = r
                    k = less()
        if k is not None:
            return (*p, k, ctx, pool, True)
    return (True, 8, 8192, 0, 8192, 8192, False)


def one_front(ctx, original=False, bits="8", drafts=True):
    """one card, GiB: (in front of the experts, what comes behind them besides pool, states, cache and reserve). m5_run --need 23.2 --cards 1, lines "slots" (memory_need.cuh)"""
    return (7.913 if original else 6.189) + ctx * 131. / GIB - (0. if drafts else sum(SIZES["mistral5"]["mtp"])), (1.298 if original else 1.345) + min(ctx, 264192) * 528. / GIB + m5_prompt(1, ctx, True, bits)


def one_plan(free, ctx=262144, seqs=32, spare=0.75, original=False, cache=32768, bits="8", drafts=True):
    """one card: (GiB kept for what follows the experts, halves of experts that find a place), of 29,696 (28,672 without the MTP layer). memory_one.h one_plan"""
    front, later = one_front(ctx, original, bits, drafts)
    after = 0.10 + spare + later + (min(seqs, 9) + 1) * 16 * 4 * 1081344. / GIB + 9. * cache * (SIZES["mistral5"]["row"][bits] + 8) / GIB + ctx * 9. * 136 / GIB
    left = free - 0.30 - front - after - (2 * 32 * 1671168. / GIB + 1 / 256)
    return after, int(min(max(left * GIB / 1671168., 0), (28 + drafts) * 512 * 2)) & ~1


# ---------------------------------------------------------------- the computer and the choice
class Card:
    def __init__(self, c, i):
        self.index = c.get("index", i)
        self.name = c.get("name") or f"card {self.index}"
        self.total = (c.get("total_mb") or 0) * MIB
        self.display = bool(c.get("display"))
        self.arch = str(c.get("arch") or "")
        self.sms = c.get("sms") or 60                      # (not known: fewer than any card of 16 GB and more has, so nothing is promised that is not there)
        self.driver = max(400 * MIB, DRIVER * self.total)
        used = self.total - self.driver - c["free_mb"] * MIB if c.get("free_mb") is not None else None
        self.busy = used is not None and used > BUSY and not c.get("stays")   # stays: the other program goes on beside ours
        self.used = max(0., used) if used is not None and not self.busy else DESKTOP if self.display else 0.
        self.free = max(0., self.total - self.driver - self.used)   # as CUDA reports it before a program of ours runs


class Ask:
    """the choice in numbers"""
    def __init__(self, model, hw, choice):
        self.key, self.c, self.m = model, dict(choice or {}), CAP["models"][model]
        every = [Card(c, i) for i, c in enumerate(hw.get("cards") or [])]
        ids = self.c.get("cards")
        ids = [int(x) for x in re.findall(r"\d+", str(ids))] if ids not in (None, "") else [c.index for c in every][:self.m["needs"]["cards"][1]]
        self.missing = [i for i in ids if i not in [c.index for c in every]]
        self.cards = [next(c for c in every if c.index == i) for i in ids if i not in self.missing]
        self.n = len(self.cards)
        keep = [x for x in re.split(r"[,; ]+", str(self.c.get("free_vram") or "").strip()) if x]
        self.keep = [gigabytes(keep[min(i, len(keep) - 1)]) for i in range(self.n)] if keep else None   # a short list repeats its last value
        self.ctx = tokens(self.c.get("max_ctx"))
        self.pool = tokens(self.c.get("kv_pool"))
        self.pool_bytes = gigabytes(self.c["kv_pool"]) if self.pool is None and self.c.get("kv_pool") is not None else None
        have = {b: name for _, b, name in forms(model)}
        self.bits = str(self.c.get("kv_bits") or "")
        self.bits = self.bits if self.bits in have else next(iter(have))   # (a value that the model does not have: the engine takes its default, options.py)
        self.form = have[self.bits]                                    # what the format is called
        self.place = {"ram": "ram", "vram": "vram", "cards": "vram"}.get(str(self.c.get("kv_place") or ""), None)
        self.seqs = tokens(self.c.get("max_seqs"))
        self.seqs = self.seqs and min(self.seqs, self.m["can"]["slots"].get("most", self.seqs))
        self.idle = gigabytes(self.c.get("idle_ram"))
        self.vision = str(self.c.get("vision", self.m["can"].get("images", {}).get("d") == "on")).lower() in ("1", "true", "yes", "on")
        d, ways = str(self.c.get("drafts") or "auto").lower(), self.m["can"]["drafts"].get("ways", [])   # is the draft model on the card?
        self.drafts = not (d in ("0", "off", "no", "false", "none") and "off" in ways or d == "mtp" and d in ways)
        self.free_ram = gigabytes(self.c.get("free_ram"))
        self.p2p = bool(hw.get("p2p", True)) and str(self.c.get("links") or "auto") != "host"      # the cards write to each other (the wizard asks the driver; not known: yes)
        self.weights, self.version = str(self.c.get("weights") or ""), str(self.c.get("checkpoint") or "")
        self.version = version(self)
        self.split = str(self.c.get("split") or "")
        self.ram = (hw.get("ram_total_gb") or 0) * GIB
        self.ram_free = (hw.get("ram_free_gb") or 0) * GIB
        self.top = self.m["can"]["ctx"]["max"]
        self.want = min(self.ctx or SIZES[model].get("asks") or self.m["can"]["ctx"]["d"], self.top)

    def kept(self, usual, i):
        return self.keep[i] if self.keep else usual

    def spare(self):   # RAM that the engines leave free while they run
        return max(8e9, 0.05 * self.ram) if self.free_ram is None else self.free_ram

    def per_pool(self, per_token):   # the pool that was asked for, also as an amount of memory (of every card, or of RAM: bytes of a token there)
        return self.pool if self.pool is not None else int(self.pool_bytes / per_token) if self.pool_bytes else None


class Plan:
    def __init__(self, a):
        self.a, self.loads, self.ctx, self.pool, self.seqs = a, True, 0, 0, a.seqs or a.m["can"]["slots"]["d"]
        self.vram, self.ram, self.idle, self.experts, self.pool_ram = [0.] * a.n, 0., 0., 0., 0.
        self.notes, self.reasons, self.full, self.known, self.place = [], {}, None, True, "vram"
        self.tight = False                                             # it starts, but nobody can work with the context
        self.must, self.guard = 0., 2 * GIB                            # RAM that has to be there for a start, and what the engine leaves free beside it
        self.prompts = 0.                                              # of idle: system prompts that many conversations share
        self.token, self.token_ram = [0.] * a.n, 0.                    # bytes that a token of a conversation takes: of every card, of RAM
        self.lent_from = 0                                             # tokens that a conversation has on the cards before it borrows from the experts
        self.on = [dict(experts=0., conversations=0., images=0.) for _ in range(a.n)]   # what lies on every card; the rest of vram: weights and buffers
        self.server = server_ram(a.key, a.n)                             # RAM of the server itself, measured
        self.images_ram, self.rest_ram = 0., self.server                       # RAM of the image encoder; RAM that is neither experts nor conversations nor tables, at least
        self.table = 0.                                                # word tables in RAM
        self.running = None                                            # bytes of every card that a further conversation takes only while it runs; None: not known, or it is in the plan
        self.version = 0.                                              # bytes of every card that the chosen version of the weights takes more than the usual one

    def note(self, s):
        if s not in self.notes:
            self.notes.append(s)

    def put(self, what, values):   # bytes of one kind on every card
        for d, v in zip(self.on, values):
            d[what] = max(0., v)

    def use(self, i, b):   # bytes of a card that the engine holds
        self.vram[i] = max(0., min(b, self.a.cards[i].free))

    def host(self, total=None, **kw):   # the archive for idle conversations by the engines' common plan
        a = self.a
        if a.free_ram is not None:   # (--free-ram: the reserve of the plan, and on most engines what stays free later)
            kw.update(reserve=a.free_ram, **({"margin": a.free_ram} if a.key != "mistral5" else {}))
        o = host_plan(total or a.ram, avail=0.93 * (total or a.ram), arch_user=a.idle, **kw)
        self.idle += o["archive"] + o["prefix"]
        self.prompts += o["prefix"]
        return o


def config(folder):
    """config.json of a checkpoint (its text part), {} without one"""
    try:
        with open(os.path.join(folder, "config.json")) as f:
            c = json.load(f)
        return {**c, **c.get("text_config", {})}
    except (OSError, ValueError, TypeError):
        return {}


def version(a):
    """the version of the checkpoint: as chosen, else by the size of the files of the folder (their formats differ in little else)"""
    if a.version or not a.c.get("folder"):
        return a.version
    try:
        size = sum(e.stat().st_size for e in os.scandir(a.c["folder"]) if e.name.endswith(".safetensors"))
    except OSError:
        return ""
    return "int8" if a.key == "qwen27" and size > 26e9 else "int6" if a.key == "qwen4" and size > 50e9 else ""


def kv_sizes(key, folder):
    """layers with K/V over the whole context, K/V heads and head size from the checkpoint; the facts where it does not say"""
    s, c = SIZES[key], config(folder) if folder else {}
    kinds = c.get("layer_types") or []
    full = sum(k == "full_attention" for k in kinds)
    return full or s.get("layers"), c.get("num_key_value_heads") or s.get("heads"), c.get("head_dim")


# ---------------------------------------------------------------- one function a model
def qwen27(a, p):
    s, n = SIZES["qwen27"], a.n
    layers, heads, _ = kv_sizes("qwen27", a.c.get("folder"))
    head = layers * 2 * s["row"].get(a.bits, 256) + s["mtp"].get(a.bits, 512)            # bytes of a token and K/V head, with the MTP layer
    stage = s["stage"] if a.bits == "4" else 0                         # a 4-bit store is filled through 8-bit rows of one context
    fixed = s["whole"] + s["shared"] / n + (s["uneven"] if n == 3 else 0.) + (s["int8"] / n if a.version == "int8" else 0.)   # three cards: each computes 12 of the 24 query heads, not 8
    drafter = s["draft"][0] + s["draft"][1] / n
    state = s["state"] / n

    def pool_of(draft, keep, ctx):
        f = [max(0., c.free - k - fixed + (0. if draft else drafter) - p.on[i]["images"] - ctx * stage * heads / n) for i, (c, k) in enumerate(zip(a.cards, keep))]
        if n < 3 or a.bits == "16":                                    # (16 bits on three cards: every card holds two whole heads)
            on = head * heads / min(n, 2)
            p.token = [on] * n
            return min(f) / on
        per = sum(f) / 4                                               # K/V heads 1 and 2 lie on two cards each, by positions: the cards fill at the same time
        x, y = (min(0.55, max(0.25, v / per - 1)) if per else 0.25 for v in (f[0], f[2]))
        p.token = [head * k for k in (1 + x, 2 - x - y, 1 + y)]
        return min(f[0] / (1 + x), f[1] / (2 - x - y), f[2] / (1 + y)) / head * 0.985
    p.version, p.running = s["int8"] / n if a.version == "int8" else 0., state
    p.put("images", [IMAGES["qwen27"][0] if a.vision and i == n - 1 else 0. for i in range(n)])
    keep = [a.kept(1.5e9, i) for i in range(n)]
    draft, want = a.drafts, a.want
    grown = lambda pool, ctx: pool / 1.01 if ctx > 262144 else pool    # buffers of a context above the model's own
    if n == 1 and draft:                                               # one card: the drafter stays when the context that was asked for fits beside it (without one: 32K)
        least = 32768 if a.ctx is None else min(a.ctx, a.top) + 1024
        draft = grown(pool_of(True, keep, least), want) * CAREFUL >= least
    if not a.keep:
        for low in (1.0e9, 0.5e9):                                     # a small card: less is kept free until 32K fit
            if pool_of(draft, keep, 32768) < 32768:
                keep = [min(k, low) for k in keep]
    if stage:                                                          # staging and pool share what is free
        lo, hi = 0, want
        while hi - lo > 1024:
            c = (lo + hi + 1) // 2
            lo, hi = (c, hi) if pool_of(draft, keep, c) * CAREFUL >= c + 2048 else (lo, c)
        reach = hi if pool_of(draft, keep, hi) * CAREFUL >= hi + 2048 else lo
    pool = pool_of(draft, keep, min(want, reach) if stage else 0)
    asked = a.per_pool(head * heads / n)
    p.pool = int(min(pool * CAREFUL, asked or 1e18)) // K * K
    p.loads = p.pool >= 8192
    p.ctx = int(min(want, grown(p.pool, want), reach if stage else want)) // K * K
    p.seqs = a.seqs or 16
    p.full = conversations(p.pool, p.ctx, state / (head * heads / n))
    p.put("conversations", [p.pool * x for x in p.token])
    for i, c in enumerate(a.cards):
        p.use(i, c.free - keep[i] if not asked else fixed + p.pool * head * heads / n)
    states = max(32, 4 * p.seqs, min(8 * p.seqs, int(0.08 * a.ram / s["snap"])))      # engine_setup.inc max_snaps_: states of prompts by the conversations at once, 8 for each while they take at most 8 % of the RAM
    fix = s["embed"] * 2 + states * s["snap"]                                          # with the embeddings and head rows
    p.ram = p.server + fix
    p.host(base=6e9, fixed=fix, arch_def=32 * GIB, pref_def=8 * GIB)
    if n == 1:
        p.known = a.cards[0].total > 22 * GIB
        p.reasons["drafts"] = "the draft model stays on the card" if draft else "so long a context leaves no room for the draft model: MTP drafts, slower" if a.drafts else "drafts are off"
        if a.ctx is None:
            p.reasons["max_ctx"] = f"the engine takes the longest context that fits beside the draft model: about {tok(p.ctx)}"
    if want > 262144:
        p.note("More than 262K tokens in one conversation is beyond what the model was trained for.")
    if a.bits == "4" and stage:
        p.reasons["kv_bits"] = "4-bit: more than half as much again fits"


def gpt_oss(a, p):
    s, n = SIZES["gpt-oss"], a.n
    layers, heads, dim = kv_sizes("gpt-oss", a.c.get("folder"))
    by = sorted(range(n), key=lambda i: -a.cards[i].free)              # K/V heads: the ones that do not divide go to the cards with the most free memory (load_index.cuh)
    kv = [heads // n + (by.index(i) < heads % n) for i in range(n)]
    most, one = max(kv), layers * s["row"].get(a.bits, 256) * (dim or 64) / 64   # one: bytes of a row and K/V head
    held = [s["whole"] + s["shared"] / n - (most - h) * s["head"] for h in kv]   # (shared: with the most heads; head: the query, key, value and output weights of one more)
    left = [c.free - x - max(384 * MIB, a.kept(s["keep"], i)) for i, (c, x) in enumerate(zip(a.cards, held))]
    asked = a.per_pool(one * most)
    p.pool = int(max(0., min(x / h for x, h in zip(left, kv)) / one) * CAREFUL)
    p.loads = min(left) > -0.4e9                                       # so full that a desktop decides it
    if p.loads and p.pool < 4096:
        p.pool, p.tight = max(p.pool, 256), True
        p.note("The model fills these cards to the last bit: it may start with a very short context, or not at all. Memory that other programs give back on the card with the screen goes to the conversations.")
    if asked:
        p.pool = min(p.pool, max(asked, min(a.want, p.pool)))
    p.ctx, p.seqs = min(a.want, p.pool) // 256 * 256, a.seqs or (8 if a.want >= 32768 else 4)
    p.full = conversations(p.pool, p.ctx)
    p.token = [one * h for h in kv]
    p.put("conversations", [p.pool * x for x in p.token])
    for i, c in enumerate(a.cards):
        p.use(i, held[i] + p.pool * one * kv[i])
    p.ram = p.server
    p.idle = archive_rest(a, p.ram, 128 * GIB)
    p.known = n == 3
    if n == 3 and any(c.display for c in a.cards):
        p.note(f"The model fills the cards almost completely: every GB that the desktop takes costs about {tok(int(GB / one / most))} tokens ({a.form}).")


def inkling(a, p):
    """in the order of src/models/inkling/memory.inc fit_memory: tests/test_setup_sizing.py Inkling holds the two against each other"""
    s, n = SIZES["inkling"], a.n
    p.version = s["original"] / n if a.weights == "original" else 0.
    # the slots that the engine makes: 8, or fewer where the server hands --max-seqs on (server/model_profile.py common_seats)
    want_seqs = a.seqs or 8
    slots = want_seqs if n > 1 and want_seqs < 8 and want_seqs * a.want >= s["most"] and min(c.free for c in a.cards) >= 20 * GIB else 8
    p.seqs = min(want_seqs, slots)
    row = lambda dr: s["heads"] * s["row"][a.bits] / n + (s["draft_row"] if dr else 0)
    fixed = lambda dr: s["fixed"][min(n, 2)] - (0. if dr else 0.95e9) + p.version
    free = lambda dr: min(c.free - s["whole"] - s["shared"] / n - fixed(dr) for c in a.cards)
    asked = a.per_pool(row(a.drafts))
    careful = 1. if n == 1 else CAREFUL

    def rows(dr, rings):
        return max(0., (free(dr) - rings * s["ring"]) / row(dr)) * careful
    drafts, capped = a.drafts, False
    if asked:                                                          # a pool that was asked for: every ring set is made at the load, and drafts go before the pool gets smaller
        rings, reqp = slots - 1, min(asked, s["most"])
        both = [int(rows(dr, rings)) // K * K for dr in (True, False)]
        if a.drafts and rows(True, rings) < reqp:
            drafts = both[1] < reqp and both[0] >= both[1]
        p.pool = min(reqp, both[0 if drafts else 1])
        capped = p.pool == reqp
    else:                                                              # as many rows as fit, at most slots x context; the server's own choice
        want = min(slots * a.want, s["most"])
        for dr in ((True, False) if a.drafts else (False,)):
            lazy = n == 1 and rows(a.drafts, slots - 1) < want          # one card: the ring set of a conversation comes from the pool's end when it is used
            rings, page = (0, s["chunk"] // (16 * int(a.bits))) if lazy else (slots - 1, K)      # (then the pool grows by pieces of 2 MB of every K/V head)
            p.pool = int(min(rows(dr, rings), want)) // page * page
            drafts = dr
            if not dr or p.pool >= min(16384, want):
                break
        capped = p.pool >= want // page * page
    if a.drafts and not drafts:
        p.note("Beside so much text there is no room for the drafts: the engine turns them off and writes more slowly." if asked else "There is no room for the drafts on this card: the engine writes without them.")
    p.loads = p.pool >= 1024
    p.ctx = max(0, min(a.want, p.pool - 32)) // K * K
    each_row = row(drafts)
    p.full = conversations(p.pool, p.ctx, 0 if rings else s["ring"] / each_row)
    p.token, p.running = [each_row] * n, None if rings else s["ring"]
    p.put("conversations", [p.pool * each_row + rings * s["ring"]] * n)
    for i, c in enumerate(a.cards):
        p.use(i, s["whole"] + s["shared"] / n + fixed(drafts) + rings * s["ring"] + p.pool * each_row if capped else c.free - 0.6e9)
    p.ram = p.server
    p.idle = archive_rest(a, p.ram, 128 * GIB)
    if a.ctx is None:
        p.reasons["max_ctx"] = f"the engine takes the longest context that fits: about {tok(p.ctx)}"
    if n == 2:
        p.note("Two cards need P2P between them; without it the model runs on one.")
    if any(c.arch and not c.arch.startswith("8.") for c in a.cards):
        p.loads = False
        p.note("The engine of this model has code for RTX 3000 cards only.")


def glimmer(a, p):
    s = SIZES["glimmer"]
    p.seqs = max(1, min(a.seqs or 16, 32))
    keep = [max(s["keep"], a.kept(s["keep"], i)) for i in range(a.n)]
    use, window = gl_choose([c.free - OWN for c in a.cards], keep, p.seqs, a.bits), s["window"][a.bits]
    n = len(use)
    want = min(a.ctx or 262144, a.top)

    def pages(draft, small):                                           # of the card that limits
        d, least = (s["draft"][0] + s["draft"][1] / n) if draft else 0., None
        for r, i in enumerate(use):
            free = a.cards[i].free - OWN
            whole = n == 1 or gl_fits_whole(n, r, free - (keep[i] - s["keep"]), p.seqs, a.bits)
            held = (s["whole"] + s["head"] / n if whole else s["whole"] / n + s["head"] / n) + d + (s["bufs"] if whole else s["parts"]) - (0.27e9 if not draft else 0.) - (0.5e9 if small else 0.) + (0.02e9 if a.bits == "16" else 0.)   # (16: queries and copies of tiles in fp16)
            left = free - keep[i] - held
            if n == 3 and r == 1:                                      # the middle card holds the windows of all conversations and no long rows
                if left < p.seqs * (window + s["rings"] // n) * s["page"]:
                    return -1, held
                continue
            least = left if least is None else min(least, left)
        return int(least // s["page"]), held
    heads = s["heads"] if n == 1 else 1
    rings = lambda draft: window + (s["rings"] // n if draft else 0)
    ctx_of = lambda pg, draft: int(pg / heads) * s["page_pos"] - math.ceil(rings(draft) / heads) * s["page_pos"] - 1024
    draft, small = a.drafts, False
    pg, held = pages(draft, small)
    if ctx_of(pg, draft) < min(want, 32768) and draft:                 # too small: first without the drafter, then with small buffers
        draft = False
        pg, held = pages(draft, small)
    if ctx_of(pg, draft) < 4096:
        small = True
        pg, held = pages(draft, small)
    asked = a.per_pool(heads * s["page"] / s["page_pos"])
    if asked:
        pg = min(pg, (asked + s["page_pos"]) // s["page_pos"] * heads + rings(draft))
    pg = int(pg * 0.99)
    p.ctx = max(0, min(want, ctx_of(pg, draft)))
    p.loads = p.ctx >= 4096
    p.ctx = p.ctx // K * K
    p.pool = max(0, int(pg / heads) * s["page_pos"] - math.ceil(rings(draft) / heads) * s["page_pos"])
    each = math.ceil(p.ctx / s["page_pos"]) * heads + rings(draft)
    p.full = max(1, int(pg // each)) if p.loads else 0
    for r, i in enumerate(use):
        p.use(i, held + OWN + (pg * s["page"] if not (n == 3 and r == 1) else p.seqs * (window + s["rings"] // n) * s["page"]))
    long = [i for r, i in enumerate(use) if not (n == 3 and r == 1)]   # the cards that hold the rows of the whole conversation
    p.token = [heads * s["page"] / s["page_pos"] if i in long else 0. for i in range(a.n)]
    p.running = rings(draft) * s["page"]
    p.put("conversations", [pg * s["page"] if i in long else p.seqs * (window + s["rings"] // n) * s["page"] if i in use else 0. for i in range(a.n)])
    p.images_ram = IMAGES["glimmer"][1] if a.vision else 0.            # (on is the default: 5 GB count with it)
    p.ram = p.server + p.images_ram
    p.idle = min(a.idle if a.idle is not None else 0.35 * a.ram, max(0., a.ram - a.spare() - p.ram - max(4e9, 0.06 * a.ram)))
    if n < a.n:
        p.note(f"The engine will use {n} of the {a.n} cards ({', '.join(str(a.cards[i].index) for i in use)}): the others have too little memory to help.")
    if a.drafts and not draft:
        p.note("Too little card memory for the draft model: replies are slower.")
        p.reasons["drafts"] = f"the draft model needs {gb(s['draft'][0] + s['draft'][1] / n)} that the conversations need more"
    p.known = min(a.cards[i].total for i in use) > 22 * GIB


def flash_ram(a, p, n, experts, fixed, table, kv_want=0., kv_tok=13520., copies=1):
    """RAM of Qwen4 and Flash-Next: experts, the n-gram table, conversations. copies: several engines share the computer (server/core/replica.py)"""
    total = a.ram / copies + ((max(8e9, 0.08 * a.ram) if a.free_ram is None else a.free_ram) + table) * (1 - 1. / copies)   # each copy plans its part of the RAM, the reserve and the shared table once
    whole = {"reserve": max(8e9, 0.08 * a.ram)} if copies > 1 else {}           # (each copy keeps the reserve of the whole computer free, not that of its part)
    o = p.host(total, margin=max(8e9, 0.05 * a.ram), base=6e9, fixed=fixed, experts=experts, table=table, arch_def=48e9 / copies, pref_def=8e9 / copies, needs_archive=True, kv_want=kv_want, kv_seats=p.seqs * a.want * kv_tok, kv_one=a.want * kv_tok, kv_tok=kv_tok, **whole)
    held = table if o["table_pinned"] else min(12e9, table)
    p.ram += p.server / copies + fixed + o["pinned"] + (0. if o["table_pinned"] else held)
    p.table += held
    p.experts += experts
    if a.vision and p.images_ram == 0:
        p.images_ram = IMAGES[a.key][1]
        p.ram += p.images_ram
    if a.key == "flash":
        p.must = experts + fixed
    if not o["table_pinned"]:
        p.note(f"The word table of the model ({gb(table)}) does not fit the RAM beside the rest: it is read from the disk as it is needed, which is slower.")
        p.reasons["table"] = "RAM"
    return o


def flash(a, p):
    s, n = SIZES["flash"], a.n
    tok_ram = 13 * (576 if a.bits == "4" else 1040)
    p.place = "ram" if a.place == "ram" else "vram"
    want, seqs = a.want, a.seqs or (32 if n == 3 and min(c.total for c in a.cards) >= 22 * GIB else 16)
    p.seqs = seqs
    if want > s["native"] and p.place != "ram":
        p.note("A context above 262K needs the conversations in RAM: without that the engine lowers it to 262K.")
        p.reasons["max_ctx"] = "above 262K only with --kv-place ram"
        want = s["native"]
    p.put("images", [IMAGES["flash"][0] if a.vision and i == n - 1 else 0. for i in range(n)])
    free = [c.free - 0.35e9 - p.on[i]["images"] - max(0., a.kept(0.256e9, i) - 0.256e9) for i, c in enumerate(a.cards)]
    if p.place == "vram":
        need = lambda c: tp_fixed_need(n, seqs, c, a.bits)
        p.ctx = ctx_fit(want, min(free), need)
        p.loads = need(p.ctx) <= min(free)
        period = 1536 if n == 3 else 1024                              # positions go round the cards in blocks of 512
        p.pool = math.ceil(p.ctx / period) * period
        fixed = need(p.ctx) + (0.50e9 if n == 3 else 0.15e9)
    else:
        asked = max(want, a.per_pool(tok_ram) or 1000000)
        p.ctx, p.pool = want, asked
        keys = 832. * asked / n
        fixed = tp_fixed_need(n, seqs, 0, a.bits) + (1965. + 1.26 * tok_ram) * want / n + keys + (0.35e9 if n == 3 else 0.)
        p.loads = tp_fixed_need(n, seqs, 0, a.bits) + tok_ram * want / n + keys <= min(free)
        if n > 3:
            p.note("Conversations in RAM on four cards need P2P between all of them.")
    groups = s["groups"] * s["group"]
    held = [min(max(0., f - fixed), groups * 0.36 if n == 3 else groups / n) for f in free]
    held = [x * min(1., groups / max(1., sum(held))) for x in held]    # (large cards: all of them, not more)
    o = flash_ram(a, p, n, groups - sum(held), s["fixed"], s["table"], p.pool * tok_ram if p.place == "ram" else 0., tok_ram)
    if p.place == "ram":
        p.pool = int(o["kv"] / tok_ram) // K * K
        p.pool_ram = o["kv"]
        p.ctx = min(p.ctx, p.pool)
        if p.pool < asked * 0.99:
            p.note(f"The RAM holds about {tok(p.pool)} tokens of the {tok(asked)} that were asked for.")
    p.full = conversations(p.pool, p.ctx)
    p.token, p.token_ram = ([INDEX["flash"] / n] * n, tok_ram) if p.place == "ram" else ([13 * (kv_layer(a.bits) + 64) / n] * n, 0.)
    p.put("experts", held)
    p.put("conversations", [p.pool * x for x in p.token])
    for i in range(n):
        p.use(i, a.cards[i].free - a.kept(0.256e9, i) - 0.2e9)
    p.known = n in (2, 3) and min(c.total for c in a.cards) > 22 * GIB
    if want > s["native"]:
        p.note("More than 262K tokens in one conversation is beyond what the model was trained for.")


def qwen4_group(a, p, cards, seqs_set, ram, single=False):
    """one engine of Qwen4 on 1, 2 or 3 cards -> (context, pool, seats, expert bytes in RAM, loads)"""
    def lies(pool, held):                                              # what is on these cards
        for i, h in zip(at, held):
            p.token[i] = INDEX["qwen4"] / n if ram else kv * (kv_layer(bits) + 64) / n
            p.on[i].update(experts=max(0., h), conversations=pool * p.token[i])
    s, n, bits = SIZES["qwen4"], len(cards), a.bits
    group = s["group6"] if a.version == "int6" else s["group"]
    experts = s["groups"] * group
    at = [a.cards.index(c) for c in cards]
    free = [c.free - (0.45e9 if n > 1 else 0.35e9) for c in cards]    # (images: the encoder takes card memory only while it reads one, IMAGES)
    margin = [max(0., a.kept(0.256e9, i) - 0.256e9) for i in at]
    low, total = min(free), min(c.total for c in cards)
    small = small_card(n, total)
    kv = 10 + 1                                                        # layers with K/V: every fourth, and the MTP block
    tok_ram, keys = kv * (576 if bits == "4" else 1040), 704
    if small:
        low -= 0.15e9                                                  # the context hangs on every 0.1 GB here
        seats = seqs_set or small_slots(low, a.want, bits, ram, n)
        extra = max(0., max(margin) + 0.52e9 - 1264 * MIB)              # what the start plans for more free memory than usual
        asked = max(a.want, a.per_pool(tok_ram) or 1000000) if ram else 0
        need = lambda sl: lambda c: small_need(sl, c, bits, max(c, min(asked, seats * c)) if ram else 0, n) + extra
        c_full = ctx_fit(a.want, low, need(seats))
        c_lazy = ctx_fit(a.want, low, need(1)) if seats > 1 and n < 3 else c_full
        lazy = c_lazy > c_full                                         # the states of the other seats come from the experts' memory when they are used
        p.running = 0.117e9 / n if lazy else None
        ctx, sl = (c_lazy, 1) if lazy else (c_full, seats)
        loads = need(sl)(ctx) <= low
        each = [min(experts / n, max(0., low - small_need(sl, ctx, bits, 0, n) - m)) for m in margin]      # (what --free-vram keeps comes out of the experts, exchange_pp_plan.h small_margin_extra)
        pool = ctx
        if ram:
            pool = int(min(asked, seats * ctx + int(max(0., low - need(sl)(ctx)) * n / keys)) * CAREFUL)
        lies(pool, each)
        return ctx, pool, seats, experts - sum(each), loads
    s16 = True
    seats = seqs_set or (32 if (n == 2 or (n == 1 and a.want <= 262144)) and total >= 22 * GIB and not single and a.n != 3 else 16)
    need = lambda c: tp_fixed_need(n, seats, c, bits, s16)
    ctx = ctx_fit(a.want, low, need) if not ram else a.want
    loads = need(ctx if not ram else 0) <= low
    period = 512 * n
    pool = math.ceil(ctx / period) * period
    if ram:
        pool = max(ctx, a.per_pool(tok_ram) or 1000000)
        fixed = tp_fixed_real(n, seats, 0, bits) + (tok_ram * ctx + keys * pool) / n + 0.8e9
    else:
        fixed = tp_fixed_real(n, seats, ctx, bits) - (seats - 1) * 0.031e9 / n
    if n > 1 and not ram:                                              # two and three cards: what is left when every expert lies on the cards belongs to the conversations
        second = s["second"] if n == 2 and a.split not in ("tp", "pp") and a.version != "int6" and total >= 20e9 and ctx <= 786432 else 0.
        left = min(f - g - s["dense"][0] - s["dense"][1] / n - experts / n - 80 * MIB - 4096 * MIB - 0.52e9 - second for f, g in zip(free, margin))
        pool = max(pool, min(int(left / ((tok_ram + keys) / n)) // period * period, 8 * M))
        if pool > ctx:
            pool = max(math.ceil(ctx / period), int(pool * CAREFUL) // period) * period
            fixed = 0.                                                 # all experts are on the cards
    each = [min(experts / n, max(0., f - g - fixed)) if fixed else experts / n for f, g in zip(free, margin)]
    held = sum(each)
    lies(pool, each)
    return ctx, pool, seats, max(0., experts - held), loads


def qwen4(a, p):
    s, n = SIZES["qwen4"], a.n
    ram = a.place == "ram"
    p.place = "ram" if ram else "vram"
    tok_ram = 11 * (576 if a.bits == "4" else 1040)
    copies = n == 3 and a.split not in ("tp", "pp") and not ram        # three cards: one engine on two of them and one on the third
    if copies or a.split == "copies":
        order = sorted(a.cards, key=lambda c: (c.used > 256 * MIB, c.used, a.cards.index(c)))   # server/core/replica.py choose_cards
        teams = [order[:2], order[2:]] if copies and a.split != "copies" else [[c] for c in a.cards]
        got = [qwen4_group(a, p, [c for c in a.cards if c in t], a.seqs, False, True) for t in teams]
        p.reasons["split"] = "three cards: a pair and a single card, each with a copy of the model; every conversation stays on one of them" if copies else "a copy of the model on every card"
        p.ctx, p.pool, p.seqs, p.loads = min(g[0] for g in got), sum(g[1] for g in got), sum(g[2] for g in got), all(g[4] for g in got)
        p.full = sum(conversations(g[1], p.ctx) for g in got)
        p.ram -= (len(teams) - 1) * s["table"]                         # one table for all copies
        p.table -= (len(teams) - 1) * s["table"]
        for g, t in zip(got, teams):
            flash_ram(a, p, len(t), g[3], s["fixed"] + 0.6e9, s["table"], copies=len(teams))
    else:
        p.ctx, p.pool, p.seqs, experts, p.loads = qwen4_group(a, p, a.cards, a.seqs, ram)
        o = flash_ram(a, p, n, experts, s["fixed"] + 0.02e9 * p.seqs, s["table"], p.pool * tok_ram if ram else 0., tok_ram)
        if ram:
            p.pool, p.pool_ram = int(o["kv"] / tok_ram) // K * K, o["kv"]
            p.ctx, p.token_ram = min(p.ctx, p.pool), tok_ram
        p.full = conversations(p.pool, p.ctx)
    if a.version == "int6":
        p.version = s["groups"] * (s["group6"] - s["group"]) / (n if n < 3 or a.split in ("tp", "pp") else 2)
    for i in range(n):
        p.use(i, a.cards[i].free - a.kept(0.256e9, i) - 0.2e9)
    if min(c.total for c in a.cards) < 22 * GIB:
        p.reasons["cards"] = "small cards: the experts that are used most stay on the card, the others wait in RAM"
        p.known = n < 3
    if a.per_pool(tok_ram) and not ram:
        p.note("The size of the shared memory cannot be set for this model when it lies on the cards: the engine takes what is free.")
    if n == 2 and not a.split and a.want <= 786432:
        p.reasons["split"] = f"a second pair of workers reads long prompts faster and takes {gb(s['second'])} of each card; --split tp gives them to the conversations"


def m5_own(free, per, want, asked, p2p):
    """GiB of every card that three cards give to the prompts: the first of these amounts that is worth it (load_own_plan.h own_worth). free: GiB for the pool without them; per: bytes of a token on a card"""
    pool = lambda x: max(0., 1.05 * free - x) * GIB / per             # (free is reckoned up to 4 % too low: near a limit the start may be over it already, and the smaller pool is promised)
    least = (2 if p2p else 1) * max(1000000, want)
    return next((x for x in SIZES["mistral5"]["own_rows"] if pool(x + 0.0625) >= 0.92 * pool(0) or not asked and pool(x + 0.0625) >= least), 0.)


def mistral5(a, p):
    s, n = SIZES["mistral5"], a.n
    original = a.weights == "original"
    rows = p.seqs = max(1, min(a.seqs or 32, 32))
    free = [c.free / GIB for c in a.cards]
    spare = [a.kept((1.25 if c.display else 0.75) * GIB, i) / GIB for i, c in enumerate(a.cards)]
    want = max(8192, min((a.want + 4095) // 4096 * 4096, a.top))
    longest = n * min(c.sms for c in a.cards) * s["select"][a.bits][n - 1] * 4096   # step.cuh longest_context: a card selects among its share of a conversation, a block for 4,096 tokens, and holds all of them at once
    if want > longest:
        want = longest
        p.reasons["max_ctx"] = f"{'this card reads' if n == 1 else 'these cards read'} at most {tok(longest)} tokens of one conversation at once"
    low = min(f - x for f, x in zip(free, spare))
    ram = a.place == "ram" if a.place else n < 3
    kv, layers = s["row"][a.bits], 8 + a.drafts                        # bytes of a K/V row; layers with K/V (the MTP layer is one)
    kv_ram = float(layers * kv)
    asked = a.per_pool(kv_ram)
    ask = asked and asked * layers / 9                                 # (the plans of a start count nine layers in any case)
    talk = 53248 if n == 2 else 51200                                  # positions that the states and the spare pages take of the pool (step_pool.cuh pool_init)
    two = 9 * K * n if a.bits == "4" else 0                            # (a page of 4-bit rows on the cards is smaller than a state's: two each)
    if not ram and n in (2, 3):
        talk += two
    grows = lambda ctx: ctx * m5_grows(n, rows) / GIB
    cache = 9. * 32768 * (kv + 8) / GIB
    prompt = m5_prompt(n, want, ram, a.bits)
    own = 0.                                                           # GiB of a card that make prompts faster (three cards)
    experts, colds = 0., None                                          # colds: of a layer's experts, how many of a card lie in RAM, where the cards differ
    if n == 1:
        one = lambda ctx, seqs=p.seqs: one_plan(free[0], ctx, seqs, spare[0], original, bits=a.bits, drafts=a.drafts)
        halves, ctx = one(want)[1], want
        while halves <= 0 and ctx > 8192 and one(ctx)[1] <= 0:
            ctx = ctx // 2 // 4096 * 4096
        p.ctx, p.loads = ctx, one(8192, 1)[1] > 0
        pool_gib = one(ctx)[0] - spare[0] - 8192 * 160 * 1024 / GIB - m5_prompt(1, ctx, True, a.bits) - cache - max(0, ctx - 262144) * 300. / GIB   # (300: what a longer context takes behind the experts beyond the plan, measured at 1,007,616 tokens)
        p.pool = int(pool_gib * GIB / (9. * 136) * CAREFUL) - 64000
        if asked and asked - 64000 > p.pool:                           # moe_place.h (since 2.7.3): a pool that was asked for keeps the room for its index before the experts take the rest; 960 halves of them stay
            row, half = 9. * 136, 1671168.
            base = ctx * row + (min(p.seqs, 9) + 1) * 69206016.
            most = int((base + max(0, halves - 960) * half) / row) - 8192
            got = min(asked, most)
            lost = math.ceil(max(0., (got + 8192) * row - base) / half / 2) * 2
            halves, p.pool = max(0, halves - lost), max(p.pool, got - 64000)
            if got < asked:
                p.note(f"About {tok(p.pool)} are the most that fit on one card beside the model.")
            p.reasons["kv_pool"] = f"one card: the index of so many tokens takes the place of {gb(lost * half)} of experts, which stay in RAM"
        elif asked:
            p.pool = asked - 64000
        homes = (28 + a.drafts) * 512 * 2 - halves + 960 + 128
        p.put("experts", [halves * 1671168.])
        experts = (homes + halves) * 1671168. if a.ram > 90 * GIB else homes * 1671168.   # with room for it every expert keeps a copy in RAM
        ram = True
        p.reasons["kv_place"] = "one card: conversations in RAM, their index on the card"
    elif n == 2 or a.place == "ram" and n == 3:
        fixed = m5_fixed(n, original, a.drafts)
        if not ram:
            keep = 4.0
        else:
            later = s["later"][0] + s["later"][1] / n + prompt + cache
            keep = later + grows(want) + max(15 << 17 if n == 2 else 0, want + 28 * 32768, 0) * 9. * 136 / n / GIB
            if ask:
                keep = max(keep, min(later + grows(want) + ask * 9. * 136 / n / GIB, max(4., keep)))
        per = 9. * (136 if ram else kv + s["index"]) / n
        full = fixed - s["later"][0] - s["later"][1] / n               # all tensors, the steps' buffers and CUDA
        if n == 2:
            cold = min(512, max(0, math.ceil((full + keep - low) / (s["layer_expert"] / 2))))
            left = keep if cold else low - full                        # (a start rounds the experts up: what that leaves is not promised)
        else:
            cold, left = 0, low - full
        p.loads = left > 0.9
        free_for = left - s["later"][0] - s["later"][1] / n - prompt - (cache if ram else 0.) - grows(want) + (0.04 - max(0, want - 262144) * 198. / GIB if n == 2 and ram else s["gives"])   # (198: what a longer context takes behind the experts beyond what keep2_ram counts, measured at 1M)
        own = m5_own(free_for, per, want, asked, a.p2p) if n == 3 else 0.
        free_for -= own
        p.pool = int(max(0., free_for * GIB / per) * CAREFUL) - talk
        if ram and asked:
            p.pool = min(p.pool, asked - talk)
        elif ram and n == 2:
            p.pool = min(p.pool, int(1.25 * (15 << 17)))
        experts = cold * s["layer_expert"] * GIB
        p.ctx = min(want, max(0, p.pool - 14336))
        if n == 2 and ram:
            p.reasons["kv_place"] = "two cards: conversations in RAM leave room for more experts on the cards"
    elif n == 3:
        fixed, cold, per = m5_fixed(n, original, a.drafts) + prompt, 0, 3. * (kv + s["index"])
        room = low - fixed - grows(want) + s["gives"]
        own = m5_own(room, per, want, asked, a.p2p)
        p.pool = int(max(0., room - own) * GIB / per * CAREFUL) - talk
        p.loads = p.pool > 8192
        p.ctx = want if p.pool - 14336 >= want else max(0, p.pool - 14336) * 15 // 16   # (too long: the start tries a sixteenth less again and again, capi.cpp)
        if not p.loads:                                                # not even 4,096 tokens beside all experts: the least used go to RAM until 4 GiB are free (capi.cpp, cold -2)
            each = s["layer_expert"] / 3
            colds = [max(0, math.ceil((fixed - s["later"][0] - s["later"][1] / n - prompt + 4. - f + x) / each)) for f, x in zip(free, spare)]
            cold = min(512, sum(colds) / n)
            p.loads = fixed + 4. - low < 512 * each
            p.pool = int((4. - s["later"][0] - s["later"][1] / n - prompt - grows(want) + s["gives"]) * GIB / per * CAREFUL) - talk
            p.ctx = min(want, max(0, p.pool - 14336))
            experts = cold * s["layer_expert"] * GIB
            p.reasons["cards"] = "the cards are too small for all experts: the ones that are used least wait in RAM"
    else:
        fixed = m5_fixed(4, original, a.drafts) + m5_prompt(4, 1 << 20, False, a.bits)
        r = m5_start(low, fixed, want, a.bits, ram=ram and a.place == "ram", rows=rows, set_kv=a.place is not None, set_rows=a.seqs is not None)
        ram, rows, _, cold, p.ctx, pool, p.loads = r
        p.seqs = min(p.seqs, rows)
        talk += 0 if ram else two
        per = 9. * (136 if ram else kv + s["index"]) / 4
        room = (low - (fixed - (32 - rows) * 0.082 / 24 - cold * 18.25e6 / GIB) - p.ctx * m5_grows(4, rows) / GIB - (cache if ram else 0.)) * GIB / per
        p.pool = int(max(p.ctx, room * CAREFUL - talk))
        if ram:
            p.pool = min(p.pool, max(p.ctx, (asked or 4 * M) - talk))
        experts = cold * s["layer_expert"] * GIB
        p.reasons["kv_place"] = "the cards are too small for conversations beside the model" if ram and a.place is None else "the cards hold the model and the conversations"
    p.place = "ram" if ram else "vram"
    p.ctx = p.ctx // 4096 * 4096
    p.token, p.token_ram = ([layers * 136. / n] * n, kv_ram) if ram else ([float(layers * (kv + s["index"])) / n] * n, 0.)
    p.put("conversations", [(p.pool + talk) * x + (cache * GIB if ram else 0.) for x in p.token])
    if n > 1:
        colds = colds or [cold] * n
        p.put("experts", [(s["experts"] * m5_share(n) * (28 + a.drafts) / 29 - x * s["layer_expert"] / n) * GIB for x in colds])
    p.version = (m5_other(n, True) - m5_other(n)) * GIB if original else 0.
    if ram:
        want_ram = p.pool * kv_ram
        o = host_plan(a.ram, 0.93 * a.ram, fixed=s["embed"], experts=experts, kv_want=want_ram, kv_seats=want_ram, kv_one=p.ctx * kv_ram, kv_tok=kv_ram)
        if o["kv"] < want_ram * 0.99:
            p.pool = int(o["kv"] / kv_ram)
            p.ctx = min(p.ctx, max(0, p.pool - 65536)) // 4096 * 4096
            p.note(f"The RAM holds about {tok(p.pool)} tokens of conversations.")
        p.pool_ram = p.pool * kv_ram
    p.experts, p.must, p.guard = experts, experts + s["embed"], max(8e9, 0.05 * a.ram) + 4e9   # load_pins.h, memory_one.h
    p.images_ram = IMAGES["mistral5"][1] if a.vision else 0.
    p.ram = p.server + s["embed"] + experts + p.pool_ram + p.images_ram
    p.host(fixed=s["embed"] + experts + p.pool_ram, arch_def=128 * GIB)
    p.full = conversations(p.pool, p.ctx)
    for i in range(n):
        if n < 3:                                                      # the experts take what is left
            p.use(i, a.cards[i].free - spare[i] * GIB + 0.3e9)
        else:                                                          # the fullest card sets the pool, the others keep the rest free
            p.use(i, min(a.cards[i].free - spare[i] * GIB + 0.3e9, fixed * GIB - (colds[i] * s["layer_expert"] * GIB / n) + (0.2 + grows(p.ctx) + (cache if ram else 0.) + own) * GIB +
                         (p.pool + talk) * p.token[i]))
    p.known = min(c.total for c in a.cards) > 22 * GIB and n < 4 and not (n == 3 and not ram and min(c.total for c in a.cards) <= 22 * GIB)


def glm(a, p):
    s, n = SIZES["glm"], a.n
    margin = 300 * MIB
    keep = max(a.kept(margin, i) for i in range(n))                    # the engine knows one amount for all cards: the largest (options.py; its start says so)
    slab = [c.free - s["whole"] - s["shared"] / n - max(0., keep - margin) for c in a.cards]
    row = s["kv"][a.bits]
    kv = lambda ctx: ctx * row
    ctx = a.want
    while ctx > 8192 and kv(ctx) > min(slab) * 0.6:
        ctx = ctx // 2
    p.ctx = p.pool = ctx
    p.loads, p.full, p.seqs = min(slab) > 2.5e9, 1, a.seqs or 8
    p.token = [float(row)] * n
    p.put("experts", slab)
    p.ram = p.server + s["experts"]
    p.experts = p.must = s["experts"]
    p.idle = archive_rest(a, p.ram, a.idle if a.idle is not None else s["idle"])
    for i, c in enumerate(a.cards):
        p.use(i, c.free - keep)
    p.known = n == 3 and min(c.total for c in a.cards) > 22 * GIB
    if keep > margin and n > 1 and len({a.kept(margin, i) for i in range(n)}) > 1:
        p.note(f"This model keeps the same amount free on every card: {gb(keep)}.")
    p.reasons["max_seqs"] = "one conversation at a time is on the cards, the others wait in RAM and take turns"
    p.note(f"A conversation of {tok(ctx)} takes {gb(kv(ctx))} ({a.form}) of each card from the experts while it runs; short ones take almost nothing.")


def deepseek(a, p):
    s, n = SIZES["deepseek"], a.n
    keep = [a.kept(0.6e9, i) for i in range(n)]
    p.put("images", [IMAGES["deepseek"][0] if a.vision and i == 0 else 0. for i in range(n)])
    slab = [c.free - s["whole"] - s["shared"] / n - k - p.on[i]["images"] for i, (c, k) in enumerate(zip(a.cards, keep))]
    row = s["kv"][a.bits] + s["rope"]
    more = lambda ctx: max(0, ctx - s["base_ctx"]) * row
    ctx = a.want
    while ctx > 8192 and more(ctx) > min(slab) * 0.6:
        ctx = ctx // 2
    p.ctx = p.pool = ctx
    p.loads, p.full, p.seqs = min(slab) > 1.5e9, 1, a.seqs or 8
    p.token, p.lent_from = [float(row)] * n, s["base_ctx"]
    p.put("experts", slab)
    p.images_ram, p.rest_ram = IMAGES["deepseek"][1] if a.vision else 0., p.server
    p.ram = p.rest_ram + s["experts"] + p.images_ram
    p.experts = s["experts"]
    p.idle = archive_rest(a, p.ram, a.idle if a.idle is not None else s["idle"])
    if a.ram and a.ram < p.ram + max(8e9, 0.05 * a.ram):               # experts without room in RAM are read from the file
        p.note("There is too little RAM for all experts: the rest is read from the disk at every use, which is much slower.")
        p.ram = a.ram - max(8e9, 0.05 * a.ram)
    for i, c in enumerate(a.cards):
        p.use(i, c.free - keep[i])
    p.known = n in (2, 3) and min(c.total for c in a.cards) > 22 * GIB
    p.reasons["max_seqs"] = "one conversation at a time is on the cards, the others wait in RAM and take turns"
    if more(ctx) > 0:
        p.note(f"A conversation of {tok(ctx)} takes up to {gb(more(ctx))} ({a.form}) of a card from the experts while it runs; short ones take almost nothing.")


ENGINES = {"qwen27": qwen27, "gpt-oss": gpt_oss, "inkling": inkling, "glimmer": glimmer, "flash": flash, "qwen4": qwen4, "mistral5": mistral5, "glm": glm, "deepseek": deepseek}


def archive_rest(a, used, most):
    """engines without the common plan: at most `most`, and never more than is free above 8 GB"""
    return max(0., min(a.idle if a.idle is not None else most, 0.93 * a.ram - used - a.spare()))


def conversations(pool, ctx, state=0.):
    """of full length at once; state: tokens that every one after the first costs besides"""
    return 0 if ctx <= 0 or pool < ctx else max(1, int((pool + state) // (ctx + state)))


def load_capabilities():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "capabilities.json")) as f:
        return json.load(f)


CAP = load_capabilities()
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "measured.json"), encoding="utf-8") as f_:
    MEASURED = json.load(f_)


# ---------------------------------------------------------------- what the wizard calls
def plan(model, hw, choice=None):
    """What the engine would do:. Besides the fields named there: loads (starts at all; fits also asks that the
    context is the one that was chosen), idle_ram_gb, pool_ram_gb, experts_ram_gb, seqs, kv_place, tried (this combination has run somewhere),
    and where the memory goes: cards_gb (a card: model, experts, conversations, images = vram_gb; kept, others = the rest of it), ram_parts_gb (server, experts, tables, conversations, images = ram_gb),
    kv_form (what the format of conversations is called), token_bytes (card: a list, ram, idle), lent_from, running_gb, version_gb"""
    a = Ask(model, hw, choice)
    lo, hi = a.m["needs"]["cards"]
    none = dict(fits=False, loads=False, ctx=0, pool_tokens=0, full_conversations=0, vram_gb=[], ram_gb=None, reasons={}, tried=False, seqs=0, kv_place=None, idle_ram_gb=None, pool_ram_gb=0., experts_ram_gb=0., prompts_ram_gb=0., cards_gb=[], ram_parts_gb={}, kv_form=a.form,
                token_bytes=dict(card=[], ram=0., idle=0.), lent_from=0, borrows=bool(a.m["size_facts"].get("lent")), card_ids=[c.index for c in a.cards], idle_talk_gb=talk_idle(model, a.bits), running_gb=None, version_gb=0.)
    if a.missing:
        return dict(none, notes=[f"There is no card {', '.join(map(str, a.missing))} in this computer."])
    if not lo <= a.n <= hi:
        return dict(none, notes=["No NVIDIA card was found." if not a.n else f"{a.m['name']} runs on {lo} to {hi} cards, not on {a.n}." if lo < hi else f"{a.m['name']} runs on {lo} cards, not on {a.n}."])
    if not all(c.total for c in a.cards):
        return dict(none, notes=["The memory of a card is not known, so nothing can be computed. The engine takes what is free at its start."])
    p = Plan(a)
    ENGINES[model](a, p)
    short = p.loads and a.ram and p.must and p.must + p.guard > 0.93 * a.ram - 3e9
    if short:
        p.loads = False
        p.note(f"The model needs about {gb(p.must + p.guard + 0.07 * a.ram + 3e9)} of RAM on {'this card' if a.n == 1 else 'these cards'}; this computer has {gb(a.ram)}.")
    elif p.loads and p.ctx < 4096 and not p.tight:
        p.loads = False
    if not p.loads and not short:
        p.note(f"The model does not fit {'this card' if a.n == 1 else 'these cards'}.")
    if not p.loads:
        p.ctx = p.pool = p.full = 0
    asked = a.ctx is not None
    if asked and a.ctx > a.top:
        p.note(f"{a.m['name']} reads at most {tok(a.top)} tokens in one conversation.")
    lowered = p.loads and asked and p.ctx < min(a.ctx, a.top)
    if lowered:
        p.note(f"A context of {tok(a.ctx)} is too long here: about {tok(p.ctx)} fit.")
    if p.loads and a.ram:
        rest = a.ram - max(8e9, 0.08 * a.ram)
        if p.ram > rest and not any("too little RAM" in x for x in p.notes):
            p.note(f"The model needs about {gb(p.ram)} of RAM; this computer has {gb(a.ram)}. It starts, but the computer may become slow.")
        elif p.idle < 2e9 and p.loads:
            p.note("Little RAM is left for idle conversations: one that has to leave the cards is read again from its beginning.")
    elif not a.ram:
        p.note("The size of the RAM is not known: nothing is said about it.")
    if any(c.busy for c in a.cards):
        p.note("Another program holds memory of the chosen cards now; the numbers are for the time when it has ended.")
    if p.loads and not p.known:
        p.note("This model has not been tried on such cards yet: the numbers are computed.")
    sizes = [c.total for c in a.cards]
    if p.loads and max(sizes) > min(sizes) + 1.5 * GIB and model not in ("glimmer", "deepseek", "flash", "qwen4"):
        p.note("The cards differ in size: each gets the same share, so the smallest one decides.")
    big(a, p)
    known_ram = bool(a.ram)
    down = lambda b: math.floor(b / 1e8) / 10
    vram, ram = [round(v / GB, 1) for v in p.vram], round(p.ram / GB, 1)
    return dict(fits=p.loads and not lowered and not p.tight, loads=p.loads, ctx=int(p.ctx), pool_tokens=int(p.pool), full_conversations=int(p.full or 0), vram_gb=vram if p.loads else [], ram_gb=ram,
                idle_ram_gb=down(p.idle) if known_ram else None, prompts_ram_gb=down(p.prompts), pool_ram_gb=round(p.pool_ram / GB, 1), experts_ram_gb=round(p.experts / GB, 1), seqs=int(p.seqs), kv_place=p.place, tried=p.known, notes=p.notes, reasons=p.reasons,
                cards_gb=[on_card(c, d, v) for c, d, v in zip(a.cards, p.on, vram)] if p.loads else [], ram_parts_gb=in_ram(p, ram), kv_form=a.form, token_bytes=dict(card=p.token, ram=p.token_ram, idle=idle_size(model, a.bits)[0]),
                lent_from=p.lent_from, borrows=bool(a.m["size_facts"].get("lent")), card_ids=[c.index for c in a.cards], idle_talk_gb=talk_idle(model, a.bits), running_gb=None if p.running is None else round(p.running / GB, 2), version_gb=round(p.version / GB, 1))


def talk_idle(model, bits):
    """GB of RAM of an idle conversation of TALK tokens"""
    row, states = idle_size(model, bits)
    return round((TALK * row + states) / GB, 1)


def parts(total, first, rest):
    """{first: what the others leave of total, ...}: values of one decimal whose sum is the total"""
    left, out = round(total * 10), {}
    for k, v in rest:
        out[k] = min(left, round(v / 1e8))
        left -= out[k]
    return {first: left / 10, **{k: v / 10 for k, v in out.items()}}


def on_card(c, d, vram):
    out = parts(vram, "model", [(k, d[k]) for k in ("images", "conversations", "experts")])
    total, kept = round(c.total / GB, 1), round(max(0., c.free / GB - vram), 1)
    return dict(out, kept=kept, others=round(max(0., total - kept - vram), 1))


def in_ram(p, ram):
    experts = min(p.experts, p.ram - p.rest_ram - p.images_ram - p.pool_ram - p.table)   # (experts that find no room there are read from the file)
    return parts(ram, "server", [("images", p.images_ram), ("conversations", p.pool_ram), ("tables", p.table), ("experts", max(0., experts))])


def big(a, p):
    """what a context of 1M and a pool of 3M to 4M cost"""
    if not p.loads:
        return
    if p.pool_ram >= 1e9:
        p.note(f"Conversations: about {gb(p.pool_ram)} of RAM for {tok(p.pool)} tokens ({a.form}).")
    if p.ctx >= 900000 and p.full < 2:
        p.note("One conversation of this length fills the memory of all of them: a second long one waits in RAM or is read again.")
    if p.place == "ram" and p.pool >= 3000000:
        p.note(f"The index of so many tokens also takes {gb(INDEX[a.key] * p.pool / a.n)} of each card" + (", which experts then lack: they move to RAM." if a.n < 3 or a.key != "mistral5" else "."))


INDEX = {"mistral5": 1224, "flash": 832, "qwen4": 704}   # bytes a position whose K/V rows lie in RAM still takes of the cards, all cards together


def contexts(model, hw, choice=None):
    """for the question about the length of a conversation: a row a length with what plan() says about it"""
    top = CAP["models"][model]["can"]["ctx"]["max"]
    out = []
    for v in sorted({x for x in (131072, 262144, 524288, 1048576, 2097152, top) if x <= top}):
        r = plan(model, hw, dict(choice or {}, max_ctx=v))
        out.append(dict(tokens=v, fits=r["fits"], ctx=r["ctx"], full_conversations=r["full_conversations"], pool_tokens=r["pool_tokens"], ram_gb=r["ram_gb"], experts_ram_gb=r["experts_ram_gb"], notes=r["notes"]))
    return out


def pools(model, hw, choice=None, sizes=(1048576, 2097152, 3145728, 4194304)):
    """for the question about the memory of all conversations: what each size costs. pool_ram_gb: RAM; card_gb: of every card, for the index; experts_ram_gb: experts
    that then lie in RAM; idle_ram_gb: what is left for idle conversations. fits: the size is reached (a part goes to the states of the conversations)"""
    a, out = Ask(model, hw, choice), []
    for v in sizes:
        r = plan(model, hw, dict(choice or {}, kv_pool=v))
        ram = r["kv_place"] == "ram"
        out.append(dict(tokens=v, fits=r["loads"] and r["pool_tokens"] >= 0.92 * v, pool_tokens=r["pool_tokens"], full_conversations=r["full_conversations"], pool_ram_gb=r["pool_ram_gb"], ram_gb=r["ram_gb"], experts_ram_gb=r["experts_ram_gb"],
                        idle_ram_gb=r["idle_ram_gb"], card_gb=round(INDEX[model] * r["pool_tokens"] / a.n / GB, 1) if ram and a.n else None))
    return out


# ---------------------------------------------------------------- what a setting takes, in words: from plans alone, for the wizard and for costs()
SMALL = 0.05            # GB: less is not worth a word


def each(values, more=""):
    """[GB of a card, ...] -> "1.6 GB on each card"; "" for next to nothing. more: a word behind the amount"""
    v = [x for x in values if x >= SMALL]
    if not v:
        return ""
    lo, hi = gb(min(v) * GB), gb(max(v) * GB)
    where = (more and more + " ") + ("on the card" if len(values) == 1 else "on each card" if len(v) == len(values) else "on one card" if len(v) == 1 else f"on {len(v)} of the cards")
    return f"{lo} {where}" if lo == hi else f"{lo[:-3]} to {hi} {where}"


def talk_gb(p, tokens):
    """([GB of every card], GB of RAM) of one conversation of so many tokens"""
    t = p["token_bytes"]
    return [max(0, tokens - p["lent_from"]) * x / GB for x in t["card"]], tokens * t["ram"] / GB


def where(cards, ram, form=""):
    """"1.2 GB of RAM (FP8) and 0.2 GB on each card" """
    form = f" ({form})" if form else ""
    c = each(cards)
    if ram >= SMALL:
        return f"{gb(ram * GB)} of RAM{form}" + (f" and {c}" if c else "")
    return c + form if c else ""


def full(p, tokens=None):
    """what one conversation of full length takes"""
    cards, ram = talk_gb(p, tokens or p["ctx"])
    if p["borrows"]:
        return each(cards) and f"a full conversation borrows {each(cards)} from the experts ({p['kv_form']})"
    w = where(cards, ram, p["kv_form"])
    return w and "a full conversation takes " + w


def a_token(p, named=True):
    """"3.0 KB per token on each card (FP8)" """
    t, card, form = p["token_bytes"], [x for x in p["token_bytes"]["card"] if x], f" ({p['kv_form']})" if named else ""
    if t["ram"]:
        return f"{kb(t['ram'])} of RAM per token" + form
    lo, hi = kb(min(card)), kb(max(card))
    return (lo if lo == hi else f"{lo[:-3]} to {hi}") + f" per token on {'the' if len(t['card']) == 1 else 'each'} card" + form


def beside(p, base):
    """what a conversation that runs takes of a card beside its text, where that hangs on the format (Muse Glimmer: its short-range layers)"""
    x, y = p["running_gb"] or 0., base["running_gb"] or 0.
    return f"{x * 1000:.0f} MB of {'the' if len(p['token_bytes']['card']) == 1 else 'each'} card for every conversation, not {y * 1000:.0f}" if x != y else ""


def smaller(p, base):
    """", 1.7 times less" than in the other format"""
    x, y = (q["token_bytes"]["ram"] or max(q["token_bytes"]["card"] or [0.]) for q in (p, base))
    return f", {y / x:.1f} times less" if x and y > 1.05 * x else ""


def pool_gb(p):
    """([GB of every card], GB of RAM) that the rows of all conversations take when their memory is full"""
    t = p["token_bytes"]
    return [p["pool_tokens"] * x / GB for x in t["card"]], p["pool_tokens"] * t["ram"] / GB


def all_talks(p):
    """what the memory of all conversations takes when it is full"""
    return f"about {tok(p['pool_tokens'])} tokens take {where(*pool_gb(p), p['kv_form'])}"


def roomy(p, named=True):
    """how much text all conversations together may hold, where that is more than one of full length"""
    return f"room for {tok(p['pool_tokens'])} tokens" + (f" ({p['kv_form']})" if named else "") if p["pool_tokens"] > p["ctx"] * 1.01 and not p["borrows"] else ""


def holds(p):
    """how long one conversation may get, and how much all of them together hold"""
    return f"one conversation up to {tok(p['ctx'])}" + (f"; {roomy(p)}" if roomy(p) else f" ({p['kv_form']})")


def example(p, tokens):
    """the calculation behind full(): what a token takes, times the length"""
    t, n = p["token_bytes"], tokens - p["lent_from"]
    card, out = max(t["card"]), []
    front = f"{tokens:,} tokens" if not p["lent_from"] else f"the first {p['lent_from']:,} tokens have their place already, the other {max(0, n):,}"
    if t["ram"]:
        out.append(f"{t['ram']:,.0f} bytes = {gb(tokens * t['ram'])} of RAM")
    if n * card >= SMALL * GB:
        out.append(f"{card:,.0f} bytes = {gb(n * card)} {'on the card' if len(t['card']) == 1 else 'on each card' if min(t['card']) == card else 'on the card with the most of it'}")
    return f"Stored as {p['kv_form']}: {front} x " + (f", and x ".join(out)) + "." if out else ""


def heavier(p, base):
    """[GB of each card] that p's version of the model takes more than base's. The rest is more experts in RAM, which then() says: what found no room on the card before finds none now"""
    d = [round(max(x["experts"] - y["experts"], x["model"] + x["experts"] - y["model"] - y["experts"]), 1) for x, y in zip(p["cards_gb"], base["cards_gb"])]
    return [x if x > 0.15 else 0. for x in d]      # (each of these numbers is rounded)


def then(p, base, room=True, named=True):
    """What else changes when p is taken instead of base: [sentences without an end]. Differences of the numbers that both plans show. room: True, False (nothing about the room for
    text) or "length" (of one conversation only). named: with the format of the conversations"""
    if not p["loads"] or not base["loads"]:
        return ["the model does not fit then"] if base["loads"] else []
    out, form = [], f" ({p['kv_form']})" if named else ""
    more = lambda d: "more" if d > 0 else "less"
    if room and p["ctx"] != base["ctx"] and abs(p["ctx"] - base["ctx"]) >= 0.01 * base["ctx"]:
        out.append(f"one conversation gets {tok(p['ctx'])} at most{form}")
    d = p["pool_tokens"] - base["pool_tokens"]
    if room is True and not p["borrows"] and p["pool_tokens"] > p["ctx"] * 1.01 and abs(d) >= max(4096, 0.01 * base["pool_tokens"]):
        out.append(f"room for {tok(abs(d))} tokens {more(d)}{form}")
    d = round(p["experts_ram_gb"] - base["experts_ram_gb"], 1)
    if abs(d) >= 0.1:
        out.append(f"{gb(abs(d) * GB)} {more(d)} of the experts in RAM")
    elif p["borrows"] and len(p["cards_gb"]) == len(base["cards_gb"]):
        d = [round(x["experts"] - y["experts"], 1) for x, y in zip(p["cards_gb"], base["cards_gb"])]
        least = max(d, key=abs)
        if abs(least) >= 0.1:
            out.append(f"{each([abs(x) for x in d], more(least))} for the experts")
    return out


def experts(p):
    return f"{gb(p['experts_ram_gb'] * GB)} of the experts in RAM" if p["experts_ram_gb"] >= 0.1 and not p["borrows"] else ""


def idle_talks(p, amount=None):
    """how many conversations of 100K tokens find a place in so many GB of RAM (None: what the plan has for them)"""
    return int((idle_gb(p) if amount is None else amount) / p["idle_talk_gb"])


def idle_gb(p):
    """GB of RAM for idle conversations, that is --idle-ram: without what is kept for system prompts beside it"""
    return max(0., round((p["idle_ram_gb"] or 0.) - p["prompts_ram_gb"], 1))


def one_idle(p):
    return f"{gb(p['idle_talk_gb'] * GB)} ({p['kv_form']})"


def prompts(p):
    return f"{gb(p['prompts_ram_gb'] * GB)} more keep system prompts" if p["prompts_ram_gb"] >= 0.1 else ""


def seats(model, p):
    """what a further conversation takes while it runs"""
    can = CAP["models"][model]["can"]["slots"]
    n = len(p["token_bytes"]["card"])
    if can.get("turns"):
        return "one at a time is on the cards, the others wait in RAM"
    return f"nothing before it is used, then {each([p['running_gb']] * n)} beside its text" if p["running_gb"] else ""


def for_seats(p, base):
    """then() for another number of conversations at once; what a start gives back although it has more of them is taken again when they run (seats)"""
    if p["running_gb"] and not base["running_gb"]:
        return [f"each one that runs then takes {each([p['running_gb']] * len(p['cards_gb']))} from the experts"]
    return [x for x in then(p, base) if p["seqs"] < base["seqs"] or not re.search(r"less of the experts|tokens more", x)]


def for_image(p, base):
    """what images take: p with them, base without"""
    card = [x["images"] - y["images"] for x, y in zip(p["cards_gb"], base["cards_gb"])]
    w = where(card, p["ram_parts_gb"]["images"] - base["ram_parts_gb"]["images"])
    return w + ("" if any(x >= SMALL for x in card) else "; card memory only while an image is read")


def and_so(*texts):
    return "; ".join(x for t in texts for x in ([t] if isinstance(t, str) else t) if x)


def costs(model, hw, choice=None):
    """[{option, value, usual, cards_gb, ram_gb, text}] for every setting of this model that needs memory: usual: the recommended value; cards_gb: a list, ram_gb: what the value itself takes
    (None: nothing of its own, or not known); text: that in words, and what changes against the recommended value. choice: settings that are decided already"""
    m, can = CAP["models"][model], CAP["models"][model]["can"]
    base = {**recommend(model, hw, choice), **(choice or {})}
    b = plan(model, hw, base)
    rows = []

    def add(option, value, usual, p, cards, ram, *texts):
        if p["loads"]:
            rows.append(dict(option=option, value=value, usual=usual, cards_gb=list(cards) if cards and max(cards) >= SMALL else None, ram_gb=ram if ram and ram >= SMALL else None, text=and_so(*texts)))
        else:
            rows.append(dict(option=option, value=value, usual=usual, cards_gb=None, ram_gb=None, text="does not fit"))
    go = lambda **k: plan(model, hw, {**{x: y for x, y in base.items() if x not in k}, **{x: y for x, y in k.items() if y is not None}})
    if not b["loads"]:
        return rows
    lo, hi = m["needs"]["cards"]
    by = order(hw, m)
    for n in range(min(hi, len(by)), lo - 1, -1):
        ids = ",".join(str(x) for x in sorted(c.index for c in by[:n]))
        c = {**recommend(model, dict(hw, cards=[x for i, x in enumerate(hw["cards"]) if str(x.get("index", i)) in ids.split(",")]), choice, exact=True), **(choice or {}), "cards": ids}
        p = plan(model, hw, c)
        add("--cards", ids, ids == base.get("cards"), p, None, None, holds(p), experts(p))
    for key, name in (("checkpoint", "version of the model"), ("mode", "--weights")):
        o = can.get(key, {}).get("options") or []
        for i, x in enumerate(o):
            words = x[3].split()
            v = {"checkpoint": x[0]} if key == "checkpoint" else {"weights": words[1] if words else None}
            p = go(**v)
            more = heavier(p, b) if i and p["loads"] else []
            add(name, x[1], not i, p, more, None, each(more, "more"), then(p, b))
    if "desk" in can:
        have = [gigabytes(x) for x in str(base.get("free_vram") or can["desk"]["base"]).split(",")]
        p = go(free_vram=",".join(f"{x / GB + 1:g}" for x in have))
        add("--free-vram", "1 GB more on each card", False, p, None, None, then(p, b))
    for i, (_, v, name) in enumerate(forms(model)):
        p = go(kv_bits=v)
        if not i:
            first = p
        add("--kv-bits", v, p["kv_form"] == b["kv_form"], p, *talk_gb(p, TALK), a_token(p) + smaller(p, first), f"100K tokens take {where(*talk_gb(p, TALK))}", beside(p, first), then(p, b, named=False))
    for v in sorted({131072, 262144, 524288, 1048576, b["ctx"]}):
        if v <= min(can["ctx"]["max"], 1048576):
            p = go(max_ctx=v)
            if not p["fits"] and "bytes" in can.get("kv_ram", {}):
                p = go(max_ctx=v, kv_place="ram")
            if p["fits"]:
                add("--max-ctx", tok(v), v == b["ctx"], p, *talk_gb(p, v), "with conversations in RAM" if p["kv_place"] != b["kv_place"] else "", full(p), then(p, b, False))
            else:
                rows.append(dict(option="--max-ctx", value=tok(v), usual=False, cards_gb=None, ram_gb=None, text=f"too long: about {tok(p['ctx'])} fit ({p['kv_form']})"))
    if "bytes" in can.get("kv_ram", {}):
        for v in ("vram", "ram"):
            p = go(kv_place=v, kv_pool=None)
            add("--kv-place", v, v == b["kv_place"], p, *pool_gb(p), all_talks(p), experts(p))
    if "pool" in can and (b["kv_place"] == "ram" or "bytes" not in can.get("kv_ram", {})):
        p = go(kv_pool=None)
        add("--kv-pool", "not set", True, p, *pool_gb(p), all_talks(p))
        for v in (1048576, 2097152, 3145728, 4194304) if b["kv_place"] == "ram" else (262144, 1048576, 2097152):
            q = go(kv_pool=v)
            if q["pool_tokens"] >= 0.92 * v and v >= b["ctx"]:
                add("--kv-pool", tok(v), False, q, *pool_gb(q), f"takes {where(*pool_gb(q), q['kv_form'])}", then(q, p, False))
    if seats(model, b):
        add("--max-seqs", "each one", False, b, [b["running_gb"] or 0.] * len(b["token_bytes"]["card"]), None, seats(model, b))
    for v in sorted({1, 4, 8, 16, 32, b["seqs"]}):
        if v <= can["slots"].get("most", can["slots"]["max"]):
            p = go(max_seqs=v)
            add("--max-seqs", str(v), v == b["seqs"], p, None, None, for_seats(p, b))
    if idle_gb(b):
        for v, usual in ((None, True), (idle_gb(b) // 2, False)):
            p = go(idle_ram=v)
            add("--idle-ram", f"{idle_gb(p):.0f} GB", usual, p, None, idle_gb(p), f"about {idle_talks(p)} conversations of 100K tokens, {one_idle(p)} each", prompts(p))
    if "images" in can:
        off, on = go(vision=0), go(vision=1)
        add("--vision", "1", can["images"].get("d") == "on", on, [x["images"] for x in on["cards_gb"]], on["ram_parts_gb"].get("images"), for_image(on, off) if on["loads"] else "", then(on, off))
    if "vectors" in can and not can["vectors"].get("hidden"):
        add("--steer", "a file", False, b, None, None, vector())
    for v in ("auto", *can["split"].get("ways", [])):
        n = len(b["token_bytes"]["card"])
        if can["split"].get("ways") and n > 1 and not (v == "2+1" and n != 3) and not (v == "pp" and b["kv_place"] == "ram"):
            p = go(split=v)
            add("--split", v, v == "auto", p, None, None, then(p, b))
    says = {x["option"] for x in rows if x["text"] or x["ram_gb"]}
    return [x for x in rows if x["text"] or x["usual"] and x["option"] in says]   # (what makes no difference, or none that is known, is left out)


def vector():
    return f"at most {VECTOR / 1e6:.0f} MB on each card"


def markdown(model, hw, choice=None):
    """costs() as a table, with the summary of the recommended settings in front of it"""
    c = {**recommend(model, hw, choice), **(choice or {})}
    p, rows = plan(model, hw, c), costs(model, hw, choice)
    out = [f"### {CAP['models'][model]['name']}: {' + '.join(f'{x.total / GIB:.0f} GB' for x in Ask(model, hw, c).cards)} on the cards, {hw.get('ram_total_gb') or 0:.0f} GB of RAM", ""]
    if not p["loads"]:
        return "\n".join(out + p["notes"])
    head, body = summary(p, hw)
    out += ["Recommended settings, GB (1 GB = 1,000,000,000 bytes), conversations stored as " + p["kv_form"] + ":", "", "| | " + " | ".join(head) + " |", "|---|" + "---:|" * len(head), *("| " + " | ".join([k, *v]) + " |" for k, v in body), ""]
    out += ["| Setting | Value | On each card, GB | RAM, GB | What it means |", "|---|---|---:|---:|---|"]
    for x in rows:
        cards, name = [f"{v:.1f}" for v in x["cards_gb"] or []], f"`{x['option']}`" if x["option"].startswith("--") else x["option"]
        card = (cards[0] if len(set(cards)) == 1 else " / ".join(cards)) if cards else ""
        out.append(f"| {name} | {x['value']}{' (recommended)' if x['usual'] else ''} | {card} | {'%.1f' % x['ram_gb'] if x['ram_gb'] else ''} | {x['text']} |")
    return "\n".join(out)


def summary(p, hw):
    """What lies where, in GB: (names of the columns, [(row, [text, ...])]). The parts of a column add up to "Engine, together", that is vram_gb and ram_gb of the plan"""
    cards, ram = p["cards_gb"], p["ram_parts_gb"]
    f = lambda v: f"{v:.1f}" if v >= 0.1 else ""
    names = (("Weights and buffers", "model", "server"), ("Experts", "experts", "experts"), ("Word tables", None, "tables"), (f"Conversations ({p['kv_form']})", "conversations", "conversations"), ("Images", "images", "images"))
    rows = [(name, [f(c.get(a, 0.)) for c in cards] + [f(ram.get(b, 0.))]) for name, a, b in names]
    rows = [x for x in rows if any(x[1])] + [("Engine, together", [f"{v:.1f}" for v in p["vram_gb"]] + [f"{p['ram_gb']:.1f}"])]
    total, idle = (hw.get("ram_total_gb") or 0) * GIB / GB, p["idle_ram_gb"] or 0.
    rows += [(k, [""] * len(cards) + [f(v)]) for k, v in (("Idle conversations", idle_gb(p)), ("System prompts", p["prompts_ram_gb"])) if v >= 0.1]
    rows += [("Others, driver", [f(c["others"]) for c in cards] + [""]), ("Free", [f"{c['kept']:.1f}" for c in cards] + [f"{max(0., total - p['ram_gb'] - idle):.1f}" if total else ""])]
    return [f"card {i}" for i in p["card_ids"]] + ["RAM"], rows


def order(hw, m):
    """cards in the order in which they are taken: large ones first, the one with the screen last"""
    cards = [Card(c, i) for i, c in enumerate(hw.get("cards") or [])]
    if m["needs"].get("only"):
        cards = [c for c in cards if not c.arch or c.arch.startswith("8.")]
    return sorted((c for c in cards if c.total), key=lambda c: (-round(c.total / (2 * GIB)), c.display, c.index))


AT_ONCE = 4      # conversations at once that the setup recommends (user 2026-12-29): one person with a coding agent; what further ones would hold goes to experts and context


def recommend(model, hw, given=None, exact=False):
    """The choice for this computer; a key that is missing is left to the engine. The reasons: explain()
    given: what is decided already (a choice): it is in the result, and the rest is made for it. exact: all cards of hw, not fewer"""
    m = CAP["models"][model]
    lo, hi = m["needs"]["cards"]
    usual, base = m["can"]["ctx"]["d"], m["can"].get("desk", {}).get("base")
    by, best, given = order(hw, m), None, {k: v for k, v in (given or {}).items() if k != "cards"}
    for n in range(min(hi, len(by)), (min(hi, len(by)) if exact else lo) - 1, -1):
        cards = sorted(by[:n], key=lambda c: c.index)
        screen = base is not None and any(x.display for x in cards) and "free_vram" not in given
        tries = []
        for desk in (1.5, 0.5, None) if screen else (None,):           # room for the desktop, as far as it costs neither the start nor the context
            if desk and desk <= base:
                continue
            c = {**given, "cards": ",".join(str(x.index) for x in cards)}
            if desk:
                c["free_vram"] = ",".join(f"{desk if x.display else base:g}" for x in cards)
            r = plan(model, hw, c)
            tries.append((min(r["ctx"], usual) if r["loads"] else -1, c, r))
        most = max(t[0] for t in tries)
        good, c, r = next(t for t in tries if t[0] >= min(most, most * 0.9))
        # more cards, unless they do not start, or leave no context to work with (64K) where fewer would, or the smallest card would halve what the others hold
        left = min(x.total for x in by[:n]) - min(x.total for x in by[:best[3]]) if best else 0
        if best is None or best[0] < 0 <= good or (best[0] < 65536 and good > best[0] * 1.5) or (left > 1.5 * GIB and good >= best[0] and r["pool_tokens"] > 2 * best[2]["pool_tokens"]):
            best = (good, c, r, n)
    if best is None:
        return {}
    good, c, r, _ = best
    if "max_seqs" not in given and r["seqs"] > AT_ONCE:
        c["max_seqs"] = AT_ONCE
        r = plan(model, hw, c)
    idle = [i for i, v in zip(c["cards"].split(","), r["vram_gb"]) if v == 0]   # cards that the engine would leave out, also with so many conversations at once
    if idle and not exact:
        return recommend(model, dict(hw, cards=[x for i, x in enumerate(hw["cards"]) if str(x.get("index", i)) not in idle]), given)
    if r["loads"] and 4096 <= r["ctx"] < usual and "max_ctx" not in given and "max_ctx" not in r["reasons"]:   # (else the engine takes the longest one by itself)
        for _ in range(8):                                             # said, so that nobody is surprised by what the engine lowers; a shorter context can need other settings
            c["max_ctx"] = r["ctx"]
            r = plan(model, hw, c)
            if r["fits"] or not r["loads"]:
                break
    return c


def explain(model, hw, choice):
    """setting -> why, for the choice of recommend()"""
    m, r = CAP["models"][model], plan(model, hw, choice)
    why, cards = dict(r["reasons"]), [Card(c, i) for i, c in enumerate(hw.get("cards") or [])]
    ids = [int(x) for x in re.findall(r"\d+", str(choice.get("cards", "")))]
    if ids and "cards" not in why:
        if len(ids) == len(cards):
            why["cards"] = "all cards: faster, and more room for conversations" if len(ids) > 1 else "the only card"
        elif len(ids) == m["needs"]["cards"][1]:
            why["cards"] = f"{m['name']} uses at most {len(ids)} card{'s' if len(ids) > 1 else ''}" + ("; the one with your screen stays free" if any(c.display for c in cards if c.index not in ids) else "")
        else:
            why["cards"] = "the other cards are too small to help: every card holds the same share"
    if choice.get("free_vram"):
        why["free_vram"] = "the card that draws your screen keeps memory for the desktop"
    if choice.get("max_seqs") == AT_ONCE and "max_seqs" not in why:
        why["max_seqs"] = "enough for one person with a coding agent; more at once would take memory from the model on some computers. Further ones wait"
    if choice.get("max_ctx") and "max_ctx" not in why and r["fits"] and r["ctx"] < m["can"]["ctx"]["d"]:
        why["max_ctx"] = "the longest context that fits these cards"
    return why


def made_up(text):
    """2x24:64, 24+8:64 (cards : GiB of RAM); the last card draws the screen"""
    x = re.fullmatch(r"(?:(\d)x(\d+)|([\d+]+))(?::(\d+))?", text)
    if not x:
        raise ValueError("CARDSxGB:RAM, for example 2x24:64, or 24+12:64")
    sizes = [int(x[2])] * int(x[1]) if x[1] else [int(v) for v in x[3].split("+")]
    return dict(cards=[dict(index=i, name=f"{v} GB", arch="8.6", total_mb=v * 1024, free_mb=None, display=i == len(sizes) - 1, sms={24: 82, 32: 170}.get(v)) for i, v in enumerate(sizes)], ram_total_gb=int(x[4] or 64), ram_free_gb=None)


def main():
    table = "--costs" in sys.argv
    sys.argv = [x for x in sys.argv if x != "--costs"]
    if len(sys.argv) < 3 or sys.argv[1] not in CAP["models"]:
        sys.exit("sizing.py [--costs] MODEL 2x24:64 [max_ctx=1M kv_pool=3M ...]\nmodels: " + ", ".join(CAP["models"]))
    hw = made_up(sys.argv[2])
    if table:
        return print(markdown(sys.argv[1], hw, dict(x.split("=", 1) for x in sys.argv[3:])))
    c = recommend(sys.argv[1], hw)
    c.update(x.split("=", 1) for x in sys.argv[3:])
    print(json.dumps(dict(choice=c, plan=plan(sys.argv[1], hw, c), why=explain(sys.argv[1], hw, c)), indent=1))


if __name__ == "__main__":
    main()
