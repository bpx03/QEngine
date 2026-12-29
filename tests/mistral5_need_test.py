#!/usr/bin/env python3
"""What a start of Mistral 5 Nano reckons with before it loads anything (src/models/mistral5/memory_need.cuh), for 1 to 4 cards, against what was measured. No card: `m5_run --need GIB` counts on paper.

  python3 tests/mistral5_need_test.py [--bin build_mistral5/m5_run] [--table]     --table: new against the numbers that were typed in until 2.7.2

The estimate must never be below a measured start (a card would run out behind the load) and not far above it (context, pool and experts in VRAM would be lost). Without a build it says so and ends with 77 (skipped)."""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# GiB in front of the pool on three RTX 3090 with P2P, 32 rows, the MTP layer (context_that_fits FIX until 2.7.2, "measured"), by card
MEASURED3 = {'fast': (18.73, 18.72, 18.35), 'original': (19.20, 19.19, 18.82)}
# the tensors of one card but the routed experts, with the control blocks and one row (memory_one.h until 2.7.2): fast measured, original counted
ONE = {'fast': 5.94, 'original': 7.74}
# four cards: nothing is measured; the sums of 2.7.2 (beside_gib + tensor_bytes). Two cards: GiB behind the experts, measured with the K/V rows on the cards
FOUR, TWO_LATER, TWO_KEEP = {'fast': 14.27, 'original': 14.58}, 0.68, 2.07
ONE_BEHIND = {'ram': 3.43, 'split': 4.67}                     # one_after() until 2.7.2: 262,144 tokens, 32 conversations on one pool
bad = seen = 0


def chk(ok, what):
    global bad, seen
    seen += 1
    if not ok:
        bad += 1
        print('FAILED', what)


def rows(text, kind):
    """'kind a 1 b x' lines as dicts; numbers as floats"""
    out = []
    for l in text.splitlines():
        w = l.split()
        if w and w[0] == kind:
            out.append({k: float(v) if re.fullmatch(r'-?[\d.]+', v) else v for k, v in zip(w[1::2], w[2::2])})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bin', default=os.path.join(ROOT, 'build_mistral5', 'm5_run'))
    ap.add_argument('--table', action='store_true')
    a = ap.parse_args()
    if not os.path.exists(a.bin):
        print('mistral5_need_test: no build at %s: skipped' % a.bin)
        return 77
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')    # no card can be opened
    first = subprocess.run([a.bin, '--need', '23.6'], env=env, capture_output=True, text=True)
    if first.returncode == 127 and 'error while loading shared libraries' in first.stderr:      # a computer without the driver, such as the test stage of the Docker image: no libcuda
        print('mistral5_need_test: %s: skipped' % first.stderr.strip()[-200:])
        return 77

    def need(free):
        return subprocess.run([a.bin, '--need', str(free)], env=env, check=True, capture_output=True, text=True).stdout
    big, small = need(23.6), need(11.0)
    n = {(int(x['cards']), int(x['card']), x['mode'], int(x['rows']), x['kv']): x for x in rows(big, 'need')}
    keep = {(x['mode'], int(x['rows'])): x for x in rows(big, 'keep')}
    slots = {(x['mode'], int(x['rows']), x['kv'], int(x['ctx'])): x for x in rows(big, 'slots')}
    chk(len(n) == (1 + 2 + 3 + 4) * 2 * 2 * 2, 'every number of cards, mode, rows and place of the K/V rows')
    for mode, was in MEASURED3.items():
        for r, m in enumerate(was):
            new = n[3, r, mode, 32, 'split']['all']
            chk(m <= new <= m + 0.15, '3 cards, card %d, %s: %.3f GiB counted, %.2f measured' % (r, mode, new, m))
    for mode, was in FOUR.items():
        chk(abs(n[4, 0, mode, 32, 'split']['all'] - was) < 0.1, '4 cards, %s: %.3f, %.2f until 2.7.2' % (mode, n[4, 0, mode, 32, 'split']['all'], was))
    for mode, was in ONE.items():
        x = n[1, 0, mode, 8, 'split']
        chk(was - 0.01 <= x['other'] + x['steps'] <= was + 0.2, '1 card, %s: %.3f GiB in front of the routed experts, %.2f until 2.7.2' % (mode, x['other'] + x['steps'], was))
    chk(TWO_LATER <= n[2, 0, 'fast', 32, 'split']['later'] <= TWO_LATER + 0.15, '2 cards: behind the experts')
    for (mode, r), x in keep.items():
        chk(TWO_KEEP - 0.01 <= x['keep'] <= TWO_KEEP + 0.25, '2 cards, %s, %d rows: %.3f GiB kept free by the experts, %.2f until 2.7.2 (fast)' % (mode, r, x['keep'], TWO_KEEP))
    for (c, r, mode, rw, kv), x in n.items():
        chk(x['all'] >= x['tensors'] + x['steps'] + x['later'] + 0.19, 'the margin')
        chk(n[c, r, mode, 32, kv]['all'] >= n[c, r, mode, 8, kv]['all'], 'more rows never need less')
        chk(n[c, r, 'original', rw, kv]['all'] >= n[c, r, 'fast', rw, kv]['all'], 'the original mode never needs less')
    # contexts. 24 GB cards: the longest there is, for every number of cards. Issue #222: two cards of 12 GB with all experts in host RAM have the context that was asked for, not 4,096; with too many in VRAM none
    ctx = {free: {(int(x['cards']), x['mode'], int(x['rows']), x['kv'], int(x['cold'])): int(x['tokens']) for x in rows(t, 'context')} for free, t in ((23.6, big), (11.0, small))}
    chk(all(v == 1 << 20 for (c, m, r, kv, cold), v in ctx[23.6].items() if cold in (-1, 512)), '24 GB cards: the longest context')
    for kv in ('split', 'ram'):
        chk(min(ctx[11.0][2, 'fast', 8, kv, cold] for cold in (512, 480)) >= 262144, '2 cards of 12 GB, experts in host RAM: the context, K/V %s' % kv)
        chk(ctx[11.0][2, 'fast', 8, kv, 300] < 4096, '2 cards of 12 GB, too many experts in VRAM')
    if a.table:
        print('| Cards | Mode | What | until 2.7.2 (GiB) | now, counted (GiB) | difference (GiB) |\n|---|---|---|---:|---:|---:|')
        line = lambda c, m, w, o, x: print('| %s | %s | %s | %.2f | %.2f | %+.2f |' % (c, m, w, o, x, x - o))  # noqa: E731
        for mode in ('fast', 'original'):
            line(1, mode, 'in front of the routed experts, 1 to 8 rows', ONE[mode], n[1, 0, mode, 8, 'split']['other'] + n[1, 0, mode, 8, 'split']['steps'])
        for kv, w in (('ram', 'in host RAM'), ('split', 'on the card')):
            line(1, 'fast', 'kept behind them, 262,144 tokens, 32 rows, K/V rows ' + w, ONE_BEHIND[kv], slots['fast', 32, kv, 262144]['behind'])
        line(2, 'fast', 'buffers behind the experts, K/V rows on the cards', TWO_LATER, n[2, 0, 'fast', 32, 'split']['later'])
        line(2, 'fast', 'kept free by the experts, K/V rows in host RAM (default), 262,144 tokens', TWO_KEEP, keep['fast', 32]['keep'])
        for mode, was in MEASURED3.items():
            for r, m in enumerate(was):
                line(3, mode, 'in front of the pool, card %d' % r, m, n[3, r, mode, 32, 'split']['all'])
        for mode, was in FOUR.items():
            line(4, mode, 'in front of the pool, every card', was, n[4, 0, mode, 32, 'split']['all'])
    print('%s: %d of %d checks failed' % ('FAILED' if bad else 'ok', bad, seen))
    return int(bad > 0)


if __name__ == '__main__':
    sys.exit(main())
