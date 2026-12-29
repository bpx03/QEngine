#!/usr/bin/env python3
"""CPU test of the event order of the Mistral 5 prefill (src/models/mistral5/prefill.cuh): streams, events and byte ranges of whole
chunks are replayed, and any two accesses of a buffer, one of them a write, must be ordered by streams and events.

  python3 tests/mistral5_events_test.py            the cases below (ctest runs this)
  python3 tests/mistral5_events_test.py --chunks 8192,8192,5000 [--pos N] [--mode original]     one prompt, chunk by chunk
  python3 tests/mistral5_events_test.py --print    the order of steps as read from the source

The replay is a model of the host code WRITTEN BY HAND. It is tied to the source by ORDER: every wait, record, pull and launch of the
functions below, in the order of the source. A difference fails the test. What to update then:
- an event, a wait or a step moved, added or removed: the function of the same name here (coll, route_in, gdp, mqa, s2, latents, s3,
  s1, chunk), then ORDER (--print gives the new text);
- a buffer or a scratch layout changed (PfCard, the a.get<> calls, sizes such as SPK, LK16, XD8): the byte ranges in the same function.
  ORDER does not see this, nor a changed condition around a call; look at them by hand;
- constants (chunk, split, block pattern): the lines at the top.
A pull is one access of its stream whoever carries the bytes: a copy engine, or a kernel of the pulling card (k_pf_zp, short pieces).
Accesses inside one kernel are not covered. The one wait the replay takes from the source itself is the own card's eH (review 3, H1).
"""
import argparse
import collections
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src/models/mistral5/prefill.cuh')
NG = int(sys.argv[sys.argv.index('--cards') + 1]) if '--cards' in sys.argv else 3
H, PF, GC, TOPK, LAT, KSEL, PG, NHA, PSB = 3072, 128, 32, 10, 768, 2048, 2, 16, 544
ER, NHQ, RTR = {1: ([4096], [16], [512]), 2: ([2048] * 2, [8] * 2, [256] * 2), 3: ([1376, 1376, 1344], [6, 5, 5], [172, 172, 168]), 4: ([1024] * 4, [4] * 4, [128] * 4)}[NG]   # as shape_of (state_split.h)
NHQ0, LATR, GHC, DFR, MTC = [sum(NHQ[:g]) for g in range(NG)], LAT // NG, 24 // NG, 12288 // NG, 2 * H // NG
GOR = GHC * 64
SPK, LK16, XD8, DBR, EX8, YS, PSW = (KSEL + 32) * 2, H * 2 + H // 32 * 2, H + 128, 132, (ER[0] + 63) // 64 * 64, 768 * GHC, 20512
RTB, PKB = 512 * 4 + LAT * 2, 864                         # router values of a token; its packet for the experts
GOB, LT16 = GOR * 2, LAT * 2 + LAT // 32 * 2              # a card's values of a token in front of the GDP's wo; the experts' sums of a token as int16
GATHER = SHARE_N = 16384
ROUND = 82 * 8 // 2                                        # pairs that fill the workers of a card once
KW = 36864                                                # KWIN, the positions whose K/V rows have room on a card at once: the engine's are 396,288 (-DM5_KWIN=36864 builds this one); the order of the steps is the same
CHUNK = 8192
RND = 32 * NG                                             # KVRND; also the blocks of a page, KVBP
PAGE = RND * 32                                           # KVPG
assert KW % PAGE == 0
CAP = min(CHUNK, (CHUNK // 2 + PF) // PF * PF)
OWN = CAP // NG + 1
BLOCKS = []                                               # [mixer, ffn] as make_blocks()
for ch in 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-':
    if ch in 'M*':
        BLOCKS.append([ch, ''])
    else:
        BLOCKS[-1][1] = ch
NB = len(BLOCKS)
FUNCS = ('listed', 'coll', 'ready', 's1', 'packet', 'packets_in', 'plan_ahead', 'plan_early', 'route_in', 'gdp', 'rows_done', 'after_rows', 'kv_out', 'kv_rows', 'kv_in', 'index_start', 'index_next', 'fetch', 'fetch_next', 'put', 'expand', 'lists', 'attend_as', 'attend', 'scores', 'select', 'mqa', 'experts8', 'bring', 'here', 's2', 'latents', 'latents_own', 'have_latents', 's3_own', 's3', 'mtp_in', 'mtp_kv', 'start', 'run_chunk')
OWN_EH = 'wait p.cs[l] p.eH[l]'
ORDER = {                                                 # --print shows the source's
    'listed': ('k_pf_units'),                             # on the compute stream, as every launch that reads the list: no access that another stream could meet
    'coll': ('record p.eP[l] k.s; wait p.cs[l] p.eP[l]; wait p.cs[l] c[g].eP[l]; wait p.cs[l] c[g].eP[l]; pull p.cs[l] d; gemm; k_pf_own_st on copy; k_pf_own on copy; record p.eS[l] p.cs[l]; '   # one of the two forms runs, on the same buffers
        'wait p.cs[l] c[g].eS[l]; pull p.cs[l] p.xf+a; pull p.cs[l] xm8; pull p.cs[l] p.xm+a; record p.eM[l] p.cs[l]; wait p.cx[0] p.eS[l]; '
        'wait p.cx[0] c[g].eS[l]; pull p.cx[0] p.xs+a; record p.eD[l] p.cx[0]; pull p.cs[l] p.xs+a; record p.eD[l] p.cs[l]; packet; packets_in; plan_ahead; '
        'index_next; k_pf_unx8 on copy; gemm; record p.eB[l] p.cs[l]'),
    'ready': ('wait k.s p.eD[n.l]'),
    's1': ('ready; route_in; plan_early; wait k.s p.eM[n.l]; ready; route_in; mqa; gdp; ready; route_in'),   # the first three: one card with the processor lane only (plan_early; not replayed here: one stream, no peer)
    'packet': ('wait s p.eS[l]; k_pf_unx8; gemm; gemm; record p.eO[l] s; gemm; k_pf_route; record p.eR[l] s; wait p.cs[l] p.eO[l]; cudaMemcpyAsync; '
        'wait p.cs[l] c[g].eO[l]; pull p.cs[l] d+q*rb; record p.eB[l] p.cs[l]'),
    'packets_in': ('wait p.cs[l] p.eR[l]; wait p.cs[l] c[g].eR[l]; pull p.cs[l] p.pkt+at; record p.eG[l] p.cs[l]'),
    'plan_ahead': ('wait p.cx[l] p.eG[i]; k_pf_packet; k_pf_plan; record p.eK p.cx[l]'),
    'plan_early': ('wait k.s p.eG[n.l]; k_pf_route; k_pf_plan'),   # one card with the processor lane: the experts' lists in front of the mixer, all on the compute stream
    'route_in': ('gemm; record p.eR[l] st; wait st c[g].eR[l]; pull st p.ry[g]+(u64)n.t0*RTR[g]; pull st p.rz[g]+(u64)n.t0*LATR; record p.eG[l] st'),
    'gdp': ('dense8; gemm; gemm; wait k.s p.eB[n.l]; k_pf_prep; k_pf_scan; k_pf_hist; k_pf_gate; finish; finish'),
    'rows_done': ('record p.eC k.s'),
    'after_rows': ('wait s c[r].eC; wait s c[g].eC'),
    'kv_out': ('cudaMemcpyAsync'),
    'kv_rows': ('pull c[r].cf (j?q.kv[t]:q.ko)+from*o.kvb()'),
    'kv_in': ('kv_rows; record p.eV p.cf'),
    'index_start': ('after_rows; after_rows; record p.eI p.ci; record p.eV p.cf; index_next'),
    'index_next': ('wait p.ci c[g].eD[l]; wait p.cf c[g].eD[l]; pull p.ci q.ik[t]+from*e.c[g].ixb(); kv_rows; record p.eI p.ci; record p.eV p.cf'),
    'fetch': ('rows_done; index_start; after_rows; pull p.cf q.ik[t]; record p.eI p.cf; kv_in'),
    'fetch_next': ('fetch'),
    'put': ('k_pf_kv'),                                    # one launch for every form of the cache (CardsRun::by_cache)
    'expand': ('k_pf_kvx'),
    'lists': ('k_pf_lists; k_pf_merge'),
    'attend_as': ('k_pf_attn_hl'),                        # few jobs: in place of k_pf_attn_h, on the same buffers
    'attend': ('k_pf_attn_h'),
    'scores': ('k_pf_score'),
    'select': ('expand; scores; k_pf_cut; expand; scores; k_pf_pick; k_pf_rest; expand; scores; k_pf_selunpack'),
    'mqa': ('fetch; index_next; k_pf_mqa_in; gemm; wait k.s p.eE; put; k_pf_qpack; record p.eU[l] k.s; record p.eN[l] k.s; wait p.cf p.eN[l]; kv_out; '
        'record p.eE p.cf; wait p.cs[l] p.eU[l]; wait p.cs[l] c[g].eU[l]; pull p.cs[l] seg_q(r,g); record p.eW[l] p.cs[l]; wait k.s p.eB[l]; wait k.s p.eI; '
        'put; gemm; wait k.s p.eI; select; expand; scores; k_pf_select; k_pf_select; cudaMemcpyAsync; record p.eH[l] k.s; wait p.cs[l] p.eH[l]; '
        'wait p.cs[l] c[g].eH[l]; pull p.cs[l] s.pack?q[r].in[i]+s.fr[g]*s.sb:(char*); record p.eJ[l][j] p.cs[l]; wait k.s p.eJ[l][j]; wait k.s p.eW[l]; '
        'wait k.s p.eV; expand; k_pf_attn; lists; attend; record p.eX[l][x] k.s; k_pf_selunpack; record p.eX[l][0] k.s; wait p.cs[l] p.eH[l]; '
        'wait p.cs[l] c[g].eX[l][x]; pull p.cs[l] q[r].rv[g]+o; record p.eY[l] p.cs[l]; wait k.s c[g].eY[l]; k_pf_attn_s; finish'),
    's2': ('s2; wait k.s p.eK; wait k.s p.eG[q.l]; k_pf_packet; k_pf_route; k_pf_plan; here; experts8; gemm; here; gemm; record p.am.done k.s; k_pf_sum10q; k_pf_sum10; k_pf_sum10; k_pf_sum10; record p.eL[q.l] k.s; latents_own; latents; bring'),
    'experts8': ('gemm8; k_pf_level; gemm8; gemm8; k_pf_level; here; gemm8'),   # in the text's order: first the arm of one card (two pieces of the experts' rows, no wait: nothing is brought), then the others'
    'bring': ('wait a.s a.done; cudaMemcpyAsync; record a.in[j] a.s'),
    'here': ('wait k.s c[r].am.in[j]'),
    'latents': ('wait p.cs[l] p.eL[l]; wait p.cs[l] p.eZ[first]; wait p.cs[l] c[g].eL[l]; pull p.cs[l] d; k_pf_lat on copy; record p.eQ[l] p.cs[l]; '
        'record p.eZ[l] p.cs[l]; wait p.cs[l] c[g].eQ[l]; pull p.cs[l] p.ss[g]+n.t0; record p.eZ[l] p.cs[l]'),
    'latents_own': ('wait p.cs[l] p.eL[l]; wait p.cs[l] p.eZ[first]; wait p.cs[l] c[g].eL[l]; pull p.cs[l] d; k_pf_lat_own on copy; record p.eZ[l] p.cs[l]'),
    'have_latents': ('wait k.s c[g].eZ[n.l]'),
    's3_own': ('ready; gemm; have_latents; gemm; gemm; gemm; s3_own'),   # (itself: the check with the shared expert alone)
    's3': ('s3_own; ready; gemm; gemm; have_latents; gemm; gemm; gemm; finish; have_latents; finish'),
    'mtp_in': ('ready; k_pf_mtp_in; finish'),
    'mtp_kv': ('ready; k_pf_mqa_in; gemm; wait k.s p.eB[n.l]; put'),
    'start': ('cudaMemcpyAsync; cudaMemcpyAsync; cudaMemcpyAsync'),
    'run_chunk': ('fetch_next; bring; coll; s1; fetch_next; coll; s2; s2; s3; coll; mtp_in; coll; mtp_kv'),
}


def launches(s):
    """The launches that hang on the number of cards (run->name(.., stream), prefill_cards.cuh) as if their kernels stood here."""
    cards = re.sub(r'//[^\n]*', '', open(os.path.join(os.path.dirname(SRC), 'prefill_cards.cuh')).read())
    ms = list(re.finditer(r'^    void (\w+)\([^\n]*override \{', cards, re.M))
    kernels = {}
    for m, n in zip(ms, ms[1:] + [None]):
        kernels[m[1]] = re.findall(r'(k_pf_\w+)<[^;]*?<<<', cards[m.end():n.start() if n else len(cards)])
    kernels = {k: v for k, v in kernels.items() if v}
    s = s.replace('run->exp8(', 'gemm8(')
    out, at = '', 0
    for m in re.finditer(r'run->(\w+)\(', s):
        if m[1] not in kernels:
            continue
        depth, i, comma = 1, m.end(), m.end()
        while depth:
            depth += (s[i] in '([{') - (s[i] in ')]}')
            if s[i] == ',' and depth == 1:
                comma = i + 1
            i += 1
        last = s[comma:i - 1].strip()
        stream = last if re.fullmatch(r'k\.s|s|p\.c[sx]\[\w+\]', last) else 'k.s'
        out += s[at:m.start()] + ' '.join('%s<<<%s>>>' % (k, stream) for k in kernels[m[1]]) + '('
        at = m.end()
    return out + s[at:]


def order():
    """The calls of the source per function: wait STREAM EVENT, record EVENT STREAM, pull, kernel launches and the steps they call."""
    s = '\n'.join(re.sub(r'//[^\n]*', '', open(x).read()) for x in (SRC, SRC.replace('prefill.cuh', 'prefill_run.cuh')))
    s = re.sub(r'\bplan\(([\w.\[\]]+), ', r'k_pf_plan<<<1, 1, 0, \1>>>(', launches(s).replace('sh.', ''))
    out = {}
    heads = [(m.start(), m.group(1)) for m in re.finditer(r'^    (?=\S)(?:static )?(?:template <[^\n]*> )?[\w:<>\*& ]+ (\w+)\([^\n]*\{', s, re.M)]
    call = re.compile(r'cudaStreamWaitEvent\((?P<ws>[\w.\[\]]+), (?P<we>c\[\(r \+ i\) % ng\]\.\w+(?:\[\w+\])?|[\w.\[\]]+)|cudaEventRecord\((?P<re>[\w.\[\]]+), (?P<rs>[\w.\[\]]+)\)'
                      r'|(?P<pull>\bpull)\((?P<ps>[\w.\[\]]+), (?P<pd>(?:[^,()]|\([^()]*\))+)|(?P<k>k_pf_\w+)(?:<[\w, ]*>)?<<<(?P<ks>.*?)>>>|\b(?P<f>gemm8?|dense8|finish|experts8|cudaMemcpyAsync)(?:<[^;()]*?>)?\((?=\w)'
                      r'|\b(?P<c>coll|ready|s1|s2|s3|packet|packets_in|have_latents|plan_ahead|plan_early|route_in|mqa|gdp|latents_own|latents|s3_own|start|mtp_in|mtp_kv|fetch|fetch_next|put|expand|lists|attend|scores(?=<)|select|rows_done|after_rows|kv_out|kv_rows|kv_in|index_start|index_next|bring|here)(?:<\d>)?\((?=[\w-]|PfLane|\))')
    for i, (at, name) in enumerate(heads):
        if name not in FUNCS:
            continue
        end = heads[i + 1][0] if i + 1 < len(heads) else len(s)
        body = s[s.index('{', at):end]
        seq = out.setdefault(name, [])
        for m in call.finditer(body):
            g = m.groupdict()
            if g['ws']:
                seq.append('wait %s %s' % (g['ws'], g['we'].replace('c[(r + i) % ng]', 'c[g]')))
            elif g['re']:
                seq.append('record %s %s' % (g['re'], g['rs']))
            elif g['pull']:
                seq.append('pull %s %s' % (g['ps'], re.sub(r'\s+', '', g['pd'])))
            else:
                seq.append((g['k'] or g['f'] or g['c']) + (' on copy' if 'cs[' in (g['ks'] or '') else ''))
    return out


class Replay:
    def __init__(self, fast=True, own_eh=True, peers_ep=True, mtp=False, split=False, own_ec=True, p2p=True, drop='', tile=True, owns=True, ram=False, kvp=True, x2=True, ffn=True, xz=False, cold=False):      # cold: experts of the next block come out of host memory ahead of it (bring()); xz: M5_XZC 2, 3 (without P2P): rows go to host memory on a stream of the source card that waits for the pull's event alone; ffn: the owner of a token computes its feed-forward and the GDP's wo alone (M5_PF_X 512, 1024, 2048); x2: M5_PF_X 64, 128, 256 (P2P: squares of the latents by the kernel, late packets, places of the pieces); kvp: the K/V rows in pieces with the index rows (M5_PF_X 32); ram: the K/V rows in host memory, this card's own come over the link too; p2p: K/V rows and index rows of the history on streams of their own, the index rows in pieces; split: the K/V cache split over the cards; mtp: the MTP layer is loaded; blocks NB (head read) and NB + 1 (MTP layer)
        self.mtp, self.split, self.own_ec, self.p2p = mtp, split, own_ec, p2p
        self.ram, self.kvp = ram, kvp
        self.x2 = x2 and p2p
        self.cold, self.at = cold, -1                     # at: the block whose experts are in the place
        self.held = []
        self.byown = owns and fast                        # Prefill::byown: the owner of a token makes decay rows and expert packets for all cards; False: every card for itself (M5_PF_X without 4)
        self.xz, self.seen = xz and not p2p, {}
        self.ffn = ffn and self.byown                     # Prefill::ownf, ownw, ownd
        self.lrecv = OWN * (max((NG - 1) * LK16, (NG - 1) * GOB + H * 4) if self.ffn else (NG - 1) * (LK16 if fast else H * 4))   # bytes of a lane in recv
        self.tile = tile                                  # the wait for the index rows before a chunk writes into a tile that another card began
        self.drop = drop                                  # controls: a wait left out ('cx eS': cx behind the owners; 'peers eL', 'peers eS'; of byown: 'own eS', 'peers eO', 'peers eR')
        self.ix = None                                    # index_start(): [layer, next page, pages to come, collectives to come]
        self.fast, self.own_eh, self.peers_ep = fast, own_eh, peers_ep
        self.last, self.pred, self.ev, self.info = {}, [], {}, []
        self.acc = collections.defaultdict(list)
        self.pend = collections.defaultdict(list)
        self.part = ('pk', LK16) if fast else ('part', H * 4)
        self.pos = self.chunks = self.cend = 0
        self.have = dict(b=-1, to=0)

    # streams and events. An operation knows all operations that are done before it, as a bit set
    def op(self, st, name, rw):
        if self.xz and ' pull ' in name:                  # early(): the store on its own, here not even behind the stores issued before it; then the load on the target's stream
            src = [x for x in rw if x[0] == 'r' and x[1][1] != st[0]]
            if src:
                g, out = src[0][1][1], (src[0][1][1], 'out%d' % len(self.info))
                if self.seen.get((st, g)) is not None:
                    self.pend[out].append(self.seen[st, g])
                self.pend[st].append(self.op(out, name.replace(' pull ', ' store '), src))
                rw = [x for x in rw if x not in src]
        i, p = len(self.info), 0
        for q in self.pend.pop(st, []) + ([self.last[st]] if st in self.last else []):
            p |= self.pred[q] | (1 << q)
        self.pred.append(p)
        self.info.append((st, name))
        self.last[st] = i
        for (m, buf, a, b) in rw:
            if b > a:
                self.acc[buf].append((i, m, a, b))
        return i

    def rec(self, st, e):
        self.ev[e] = self.op(st, 'record ' + e[0], [])

    def wait(self, st, e):
        if e in self.ev:
            self.pend[st].append(self.ev[e])
            if e[1] != st[0]:
                self.seen[st, e[1]] = self.ev[e]          # what a pull from that card on this stream waits for

    def mix8(self, b):
        return self.fast and b < NB and BLOCKS[b][0] == 'M'

    def xm(self, r, n, b, a, e, m):                       # rows a..e of a lane in either layout of xm
        base, rb = n['t0'] * H * 2, XD8 if self.mix8(b) else H * 2
        return (m, ('xm', r), base + a * rb, base + e * rb)

    def parts(self, r, a, b, m):
        return rows(self.part[0], r, self.part[1], a, b, m)

    def sums(self, r, l, m, c):                           # own_sums(): fp32 rows of the own tokens of a lane, m of them
        a = l * self.lrecv + OWN * (NG - 1) * GOB
        return (c, ('recv', r), a, a + m * H * 4)

    def xf(self, r, n, g, m):                             # the FFN's read of the tokens of card g on card r
        if self.ffn:
            assert r == g
            return rows('xf', r, H * 2, n['l'] * OWN, n['l'] * OWN + lo(n['T'], r + 1) - lo(n['T'], r), m)
        return rows('xf', r, H * 2, n['t0'] + lo(n['T'], g), n['t0'] + lo(n['T'], g + 1), m)

    def vals(self, r, n, a, e, m):                        # what a card has in front of wo, rows a .. e of a lane: in the lane's place among the partials
        at = n['t0'] * LK16
        return (m, ('pk', r), at + a * GOB, at + e * GOB)

    def coll(self, n, w, which, b, tag, wb=-1):           # w: 'mix' or 'ffn' of block wb
        l, T, t0 = n['l'], n['T'], n['t0']
        ow, of = self.ffn and w == 'mix' and wb < NB and BLOCKS[wb][0] == 'M', self.ffn and w == 'ffn'
        home = self.ffn and which == 1
        sc = which == 2 and b < NB and BLOCKS[b][1] == 'E'
        for r in range(NG):
            self.rec(K(r), ('eP', r, l))
        for r in range(NG):
            a, e, s = lo(T, r), lo(T, r + 1), C(r, l)
            self.wait(s, ('eP', r, l))
            A = []
            if not w:
                if self.peers_ep:
                    for g in peers(r):
                        self.wait(s, ('eP', g, l))
                A.append(rows('ids', r, 4, t0 + a, t0 + e, 'r'))
            elif not of:
                rb = GOB if ow else self.part[1]
                src = (lambda g: self.vals(g, n, a, e, 'r')) if ow else (lambda g: self.parts(g, t0 + a, t0 + e, 'r'))
                A.append(src(r))
                for i, g in enumerate(peers(r)):
                    if self.drop != 'peers eP':
                        self.wait(s, ('eP', g, l))
                    d = l * self.lrecv + i * OWN * rb
                    x = (('recv', r), d, d + (e - a) * rb)
                    self.op(s, tag + ' pull partial', [src(g), ('w',) + x])
                    A.append(('r',) + x)
                if ow:
                    self.op(s, tag + ' wo of the own tokens', A + [self.sums(r, l, e - a, 'w')])
                    A = []
            if ow or of:
                A.append(self.sums(r, l, e - a, 'r'))
            A.append(('w', ('R', r), l * OWN * 3 * H * 4, (l * OWN + e - a) * 3 * H * 4))
            if which == 1:
                A.append(self.xf(r, n, r, 'w'))
            else:
                A.append(self.xm(r, n, b, a, e, 'w'))
                if sc:
                    A.append(rows('xs', r, H * 2, *((l * OWN, l * OWN + e - a) if self.byown else (t0 + a, t0 + e)), 'w'))
            self.op(s, tag + ' owner', A)
            self.rec(s, ('eS', r, l))
        for r in range(NG):
            s = C(r, l)
            for g in peers(r) if self.drop != 'peers eS' and not home else []:
                self.wait(s, ('eS', g, l))
            for g in peers(r) if not home else []:
                a, e = lo(T, g), lo(T, g + 1)
                if which == 1:
                    self.op(s, tag + ' pull xf', [self.xf(g, n, g, 'r'), self.xf(r, n, g, 'w')])
                else:
                    self.op(s, tag + ' pull xm', [self.xm(g, n, b, a, e, 'r'), self.xm(r, n, b, a, e, 'w')])
            if which == 2:
                self.rec(s, ('eM', r, l))
                x = X(r) if sc and self.solo else s
                for g in range(NG) if x != s and self.drop != 'cx eS' else []:
                    self.wait(x, ('eS', g, l))
                for g in peers(r) if sc and not self.byown else []:
                    a, e = lo(T, g), lo(T, g + 1)
                    self.op(x, tag + ' pull xs', [rows('xs', g, H * 2, t0 + a, t0 + e, 'r'), rows('xs', r, H * 2, t0 + a, t0 + e, 'w')])
            self.rec(X(r) if sc and self.solo else s, ('eD', r, l))
        own_rows = self.byown and which == 2 and b != NB
        last = t0 + T == self.rows
        if own_rows:
            self.packet(n, b, sc, tag)
        if own_rows and sc:
            self.held.append((n, tag))
            if last or not self.x2:
                for x in self.held:
                    self.packets_in(*x)
                self.held = []
            if last:
                self.plan_ahead(l, b, tag)
        self.index_next(l, tag)
        for r in range(NG) if which == 2 and b != NB and not own_rows else []:
            s, x = C(r, l), self.xm(r, n, b, 0, T, 'r')
            if self.mix8(b):
                self.op(s, tag + ' unx8', [x, rows('xb', r, H * 2, t0, t0 + T, 'w')])
                x = rows('xb', r, H * 2, t0, t0 + T, 'r')
            self.op(s, tag + ' decay beta, index key', [x, rows('db', r, DBR * 4, t0, t0 + T, 'w')])
            self.rec(s, ('eB', r, l))

    def ready(self, n):
        for r in range(NG):
            self.wait(K(r), ('eD', r, n['l']))

    def packet(self, n, b, sc, tag):
        l, T, t0 = n['l'], n['T'], n['t0']
        gd = b < NB and BLOCKS[b][0] == 'M'
        rb = (32 if gd else DBR) * 4
        part, own = (OWN * rb if gd else 0), lambda r: (l * OWN, l * OWN + lo(T, r + 1) - lo(T, r))
        mine = lambda g, r, m: (m, ('dq', g), l * OWN * DBR * 4 + r * part, l * OWN * DBR * 4 + r * part + (lo(T, g + 1) - lo(T, g)) * rb)   # what card g made of its tokens for card r
        db = lambda r, g: ('w', ('db', r), t0 * DBR * 4 + lo(T, g) * rb, t0 * DBR * 4 + lo(T, g + 1) * rb)
        for r in range(NG):
            s, x = X(r, l), self.xm(r, n, b, lo(T, r), lo(T, r + 1), 'r')
            if self.drop != 'own eS':
                self.wait(s, ('eS', r, l))
            if self.mix8(b):
                self.op(s, tag + ' unx8', [x, rows('xb', r, H * 2, *own(r), 'w')])
                x = rows('xb', r, H * 2, *own(r), 'r')
            self.op(s, tag + ' decay beta, index key', [x] + [mine(r, g, 'w') for g in (range(NG) if gd else [r])])
            self.rec(s, ('eO', r, l))
            if sc:
                self.op(s, tag + ' router', [rows('xs', r, H * 2, *own(r), 'r'), rows('rt', r, RTB, *own(r), 'w')])
                self.op(s, tag + ' top 10', [rows('rt', r, RTB, *own(r), 'r'), rows('pkt', r, PKB, t0 + lo(T, r), t0 + lo(T, r + 1), 'w')])
                self.rec(s, ('eR', r, l))
        for r in range(NG):
            s = C(r, l)
            self.wait(s, ('eO', r, l))
            self.op(s, tag + ' own decay rows', [mine(r, r, 'r'), db(r, r)])
            for g in peers(r):
                if self.drop != 'peers eO':
                    self.wait(s, ('eO', g, l))
                self.op(s, tag + ' pull decay rows', [mine(g, r, 'r'), db(r, g)])
            self.rec(s, ('eB', r, l))

    def packets_in(self, n, tag):
        l, T, t0 = n['l'], n['T'], n['t0']
        for r in range(NG):
            s = C(r, l)
            self.wait(s, ('eR', r, l))
            for g in peers(r):
                a, e = t0 + lo(T, g), t0 + lo(T, g + 1)
                if self.drop != 'peers eR':
                    self.wait(s, ('eR', g, l))
                self.op(s, tag + ' pull packets', [rows('pkt', g, PKB, a, e, 'r'), rows('pkt', r, PKB, a, e, 'w')])
            self.rec(s, ('eG', r, l))

    def plan_ahead(self, l, b, tag):                      # the experts' lists of the whole chunk, on the owner's stream of the last lane
        for r in range(NG):
            for i in range(l + 1):
                if self.drop != 'all eG' or i == l:
                    self.wait(X(r, l), ('eG', r, i))
            self.op(X(r, l), tag + ' plan', [rows('pkt', r, PKB, 0, self.rows, 'r'), ('w', ('plan', r), 0, 1)])
            self.rec(X(r, l), ('eK', r))
        self.planned = b

    def route_in(self, n, b, tag):
        l, t0, T = n['l'], n['t0'], n['T']
        two = lambda g, r, m: [rows('ry%d' % g, r, RTR[g] * 4, t0, t0 + T, m), rows('rz%d' % g, r, LATR * 2, t0, t0 + T, m)]
        P = X if self.solo else lambda r: C(r, l)
        for r in range(NG):
            self.op(X(r) if self.solo else K(r), tag + ' router', [rows('xs', r, H * 2, t0, t0 + T, 'r')] + two(r, r, 'w'))
            self.rec(X(r) if self.solo else K(r), ('eR', r, l))
        for r in range(NG):
            for g in peers(r):
                self.wait(P(r), ('eR', g, l))
                self.op(P(r), tag + ' pull router', two(g, g, 'r') + two(g, r, 'w'))
            self.rec(P(r), ('eG', r, l))

    def gdp(self, n, b, r, tag):
        T, t0, k, a, st = n['T'], n['t0'], K(r), Cut(), ('state%d' % b, r)
        Y, o, xo = a.get(T * YS * 4), a.get(T * GOR * 4), a.get(T * GOR * 2)
        z = a.get((n['pos'] % GC + T + GC - 1) // GC * GHC * PSW * 4)
        self.op(k, tag + ' GDP q k v', [self.xm(r, n, b, 0, T, 'r'), ar(r, Y, 'w')])
        self.wait(k, ('eB', r, n['l']))
        self.op(k, tag + ' GDP prep', [ar(r, Y, 'r'), rows('db', r, DBR * 4, t0, t0 + T, 'r'), ('r', st, 0, 4), ar(r, z, 'w')])
        self.op(k, tag + ' GDP scan', [ar(r, z, 'r'), ar(r, o, 'w'), ('w', st, 0, 4)])
        if b + 1 == NB and not self.tail[n['l']]:
            return
        if self.ffn:
            self.op(k, tag + ' GDP gate', [ar(r, Y, 'r'), ar(r, o, 'r'), self.vals(r, n, 0, T, 'w')])
            return
        self.op(k, tag + ' GDP gate', [ar(r, Y, 'r'), ar(r, o, 'r'), ar(r, xo, 'w')])
        self.op(k, tag + ' GDP wo', [ar(r, xo, 'r'), self.parts(r, t0, t0 + T, 'w')])

    def rows_done(self):
        for r in range(NG):
            self.rec(K(r), ('eC', r))

    def CF(self, r):
        return (r, 'history') if self.p2p else C(r, 0)

    def after_rows(self, r, s=None):
        s = s or self.CF(r)
        if self.own_ec:
            self.wait(s, ('eC', r))
        for g in peers(r):
            self.wait(s, ('eC', g))

    def kv_at(self, r, g, x):                             # byte of card g's row x among the K/V rows of the history on card r: the own ones first, then the peers'; a long context runs over those
        at = 0
        for c in ([r] if self.ram else []) + [c for c in range(NG) if c != r]:
            if c == g:
                return at + x * 528
            at += held(c, KW) * 528

    def kv_rows(self, r, b, a, z, tag):                   # K/V rows of the positions a .. z - 1: this card's own from host memory, for masks the peers'
        for g in ([r] if self.ram else []) + (peers(r) if self.pos < GATHER else []):
            x, y = held(g, a), held(g, z)
            if y > x:
                self.op(self.CF(r), tag + ' pull K V rows', [('r', ('kv%d' % b, g), x * 528, y * 528), ('w', ('rows', r), self.kv_at(r, g, x), self.kv_at(r, g, y))])

    def kv_in(self, r, b, pos, tag):
        self.kv_rows(r, b, 0, pos, tag)
        self.rec(self.CF(r), ('eV', r))

    def index_start(self, b, pos, end, slots, tag):
        if not self.p2p or not (self.byown or self.solo) or end <= KSEL:
            return False
        self.ix, self.slots = [b, 0, (pos + PAGE - 1) // PAGE, pos], list(slots)
        for r in range(NG):
            self.after_rows(r, (r, 'index'))
            if self.kvp:
                self.after_rows(r)
            if not self.ix[2]:
                self.rec((r, 'index'), ('eI', r))
                if self.kvp:
                    self.rec(self.CF(r), ('eV', r))
        if not slots:
            self.index_next(-1, tag)
        return True

    def index_next(self, l, tag):
        if not self.ix or not self.ix[2]:
            return
        b, a, left, pos = self.ix
        w, all_w = self.slots[0] if self.slots else 0, sum(self.slots)
        self.slots = self.slots[1:]
        n = left if l < 0 or all_w <= w else -(-left * w // all_w)
        if not n:
            return
        for r in range(NG):
            for g in range(NG) if l >= 0 else []:
                self.wait((r, 'index'), ('eD', g, l))
                if self.kvp:
                    self.wait(self.CF(r), ('eD', g, l))
        for r in range(NG):
            for g in peers(r):
                x, y = held(g, a * PAGE), min(held(g, (a + n) * PAGE), held(g, pos))
                # whole tiles of 4 rows arrive. What lies in them behind held() is read while its owner may write it: those rows are the chunk's own,
                # and every card writes them itself over what came
                self.op((r, 'index'), tag + ' pull index rows', [('r', ('ik%d' % b, g), x * 132, y * 132), ('w', ('rows%d1' % g, r), x * 132, (y + 3) // 4 * 4 * 132)])
            if self.kvp:
                self.kv_rows(r, b, min(a * PAGE, pos), min((a + n) * PAGE, pos), tag)
            if n == left:
                self.rec((r, 'index'), ('eI', r))
                if self.kvp:
                    self.rec(self.CF(r), ('eV', r))
        self.ix = [b, a + n, left - n, pos]

    def fetch(self, b, pos, end, tag, slots=()):
        self.have = dict(b=b, to=pos)
        self.rows_done()
        paced = self.index_start(b, pos, end, slots, tag)
        for r in range(NG):
            if paced and self.kvp:
                continue
            self.after_rows(r)
            if end > KSEL and not paced:
                for g in peers(r):
                    self.op(self.CF(r), tag + ' pull index rows', [('r', ('ik%d' % b, g), 0, held(g, pos) * 132), ('w', ('rows%d1' % g, r), 0, (held(g, pos) + 3) // 4 * 4 * 132)])
                self.rec(self.CF(r), ('eI', r))
            self.kv_in(r, b, pos, tag)

    def fetch_next(self, b, end, tag, nl):
        c0 = b - 1
        b = next((i for i in range(b, NB) if BLOCKS[i][0] == '*'), NB)
        if self.split and b < NB:
            v = [1] * nl if c0 < 0 else []                # slots_to()
            for x in range(max(c0, 0), b):
                f = BLOCKS[x][1]
                v += [1] * (1 if x == c0 else nl) + ([int(nl == 1 or f != 'E' or not self.x2)] * nl if f else [])
            v = v[:max(0, len(v) - nl)]
            self.fetch(b, self.pos, end, tag, v if sum(v) else [1] * len(v))

    def mqa(self, n, b, tag):
        l, T, t0, pos = n['l'], n['T'], n['t0'], n['pos']
        N, pos0 = pos + T, self.pos
        cp = (N + 1023) // 1024 * 1024
        words = cp // 32
        first = max(0, min(T, KSEL - pos))
        sel = first < T
        pack, masked = sel and pos >= max(GATHER, 2 * KSEL), pos0 < GATHER
        cut3 = sel and (N > SHARE_N or pack)
        sb = SPK if pack else words * 4
        def fr(g):
            t = first + lo(T - first, g) if cut3 else first
            return min(T, t + (pos + t) % PG) if pack and g else t   # pairs stay together
        to = lambda g: fr(g + 1) if cut3 else T
        assert N <= KW or pack
        Q, kv = [], lambda r: ('kv%d' % b, r)
        if self.split:
            if self.have['b'] != b or self.have['to'] != pos:
                self.fetch(b, pos, self.cend, tag)
            self.have['to'] = N
        self.index_next(-1, tag)
        # what a card writes of K/V and of the index: its cache, with the K/V rows in host memory a copy of these, and the copies of the peers' rows (K/V rows: only if tokens attend under masks)
        def cache(r, m, a, e, ix):
            if not self.split:
                return [(m, kv(r) if ix else ('v' + kv(r)[0], r), a, e)]
            rb = 132 if ix else 528
            out = [(m, ('ik%d' % b if ix else 'kv%d' % b, r), held(r, a) * rb, held(r, e) * rb)] if ix or not self.ram else []
            if ix:
                return out + [(m, ('rows%d1' % g, r), held(g, a) * rb, held(g, e) * rb) for g in peers(r)]
            return out + [(m, ('rows', r), self.kv_at(r, g, held(g, a)), self.kv_at(r, g, held(g, e))) for g in ([r] if self.ram else []) + (peers(r) if masked else [])]
        def history(r, a, e, cards):                      # what the attention reads of rows a..e: those of `cards`
            if not self.split:
                return [('r', ('v' + kv(r)[0], r), a, e)]
            return [('r', ('rows', r), self.kv_at(r, g, held(g, a)), self.kv_at(r, g, held(g, e))) if self.ram or g != r else ('r', kv(r), held(r, a) * 528, held(r, e) * 528) for g in cards]
        tg = min(T, max(0, GATHER - pos))
        ng, lc, gath = (T - tg + (pos + tg) % PG + PG - 1) // PG, (min(N, PG * KSEL) + 31) // 16 * 16, tg < T and sel
        mr = N if not gath else pos + tg if tg else 0
        def seg(r, g, i, rb, m, t0=0, t1=T):              # queries (i 0) or partial sums (1) of tokens t0 .. t1 - 1 on card r, for the heads of card g
            return ar(r, X[r][i], m, (T * NHQ0[g] + t0 * NHQ[g]) * rb, (t1 - t0) * NHQ[g] * rb) if self.split else ar(r, X[r][i], m)
        X = []                                            # of a card: queries, partial sums, both by the owner of the head; the peers' partial sums for its heads
        for r in range(NG):
            k, nh, a = K(r), NHQ[r], Cut()
            Y, yi, xi, xo = a.get(T * (nh * 256 + 512) * 4), a.get(T * 2048), a.get(T * H * 2), a.get(T * nh * 512)
            qs = a.get(T * max(H * 2, NHA * 512))         # in front, until the queries are written: the input of q, k, v
            X.append([qs])
            self.op(k, tag + ' MQA in', [self.xm(r, n, b, 0, T, 'r'), ar(r, qs, 'w', 0, T * H * 2), ar(r, xi, 'w')])
            self.op(k, tag + ' MQA q k v', [ar(r, qs, 'r', 0, T * H * 2), ar(r, Y, 'w')])
            ram = self.split and self.ram
            if ram and self.drop != 'k eE':
                self.wait(k, ('eE', r))
            self.op(k, tag + ' K V rows', [ar(r, Y, 'r')] + cache(r, 'w', pos, N, 0))
            if ram:
                self.rec(k, ('eN', r, l))
            if gath:
                self.op(k, tag + ' queries out', [ar(r, Y, 'r'), seg(r, r, 0, 512, 'w')])
                self.rec(k, ('eU', r, l))
            if ram:                                       # kv_out()
                x, y = held(r, pos), held(r, N)
                if self.drop != 'cf eN':
                    self.wait(self.CF(r), ('eN', r, l))
                self.op(self.CF(r), tag + ' K V rows out', [('r', ('rows', r), self.kv_at(r, r, x), self.kv_at(r, r, y)), ('w', ('kv%d' % b, r), x * 528, y * 528)])
                self.rec(self.CF(r), ('eE', r))
            Q.append([a, Y, yi, xi, xo])
        for r in range(NG) if gath and self.split else []:
            s = C(r, l)
            if self.drop != 'own eU':
                self.wait(s, ('eU', r, l))
            for g in peers(r):
                if self.drop != 'peers eU':
                    self.wait(s, ('eU', g, l))
                self.op(s, tag + ' pull queries', [seg(g, g, 0, 512, 'r'), seg(r, g, 0, 512, 'w')])
            self.rec(s, ('eW', r, l))
        for r in range(NG):
            k = K(r)
            a, Y, yi, xi, xo = Q[r]
            self.wait(k, ('eB', r, l))
            if self.split and self.tile and pos0 & 3:
                self.wait(k, ('eI', r))
            self.op(k, tag + ' index key', [rows('db', r, DBR * 4, t0, t0 + T, 'r')] + cache(r, 'w', pos, N, 1))
            mask = None if pack else a.get(T * words * 4)
            inn = a.get(T * SPK) if pack else None
            keep = a.copy()
            if sel:
                m = to(r) - fr(r)
                I = a.get(max(min(N, 1 << 17), 1 << 14) * 256 if pack else cp * 256)
                sc = a.get(m * 6144 * 8 + 16 * cp * 4 + 2 * cp if pack else min(1024, max(64, (64 << 20) // cp // 64 * 64)) * cp * 4)
                if self.split:
                    self.wait(k, ('eI', r))
                self.op(k, tag + ' index', [ar(r, xi, 'r'), ar(r, yi, 'w'), ar(r, I, 'w')] + [('r',) + x[1:] for x in cache(r, 'r', 0, N, 1)])
                if pack:                                  # select()
                    out = ('w', ('so%d' % l, r), 0, m * SPK) if cut3 else ar(r, inn, 'w')
                    self.op(k, tag + ' select', [ar(r, yi, 'r'), ar(r, I, 'r'), ar(r, sc, 'w'), out] + [('r',) + x[1:] for x in cache(r, 'r', 0, N, 1)])
                else:
                    self.op(k, tag + ' select', [ar(r, yi, 'r'), ar(r, I, 'r'), ar(r, sc, 'w'), ar(r, mask, 'w', fr(r) * words * 4, m * words * 4)])
            if first:
                self.op(k, tag + ' select first', [ar(r, mask, 'w', 0, first * words * 4)])
            if cut3 and not pack:
                self.op(k, tag + ' own selection out', [ar(r, mask, 'r', fr(r) * words * 4, (to(r) - fr(r)) * words * 4), ('w', ('so%d' % l, r), 0, (to(r) - fr(r)) * sb)])
            self.rec(k, ('eH', r, l))
            Q[r] = [keep, Y, None, xo, mask, inn]
        for r in range(NG) if cut3 else []:
            s = C(r, l)
            if self.own_eh:
                self.wait(s, ('eH', r, l))
            for i, g in enumerate(peers(r)):
                self.wait(s, ('eH', g, l))
                m = (to(g) - fr(g)) * sb
                self.op(s, tag + ' pull selection', [('r', ('so%d' % l, g), 0, m), ar(r, Q[r][5] if pack else Q[r][4], 'w', fr(g) * sb, m)])
                self.rec(s, ('eJ%d' % (i + 1), r, l))
        def work(r):                                      # Prefill::work, spans: the token ranges of the pieces
            if not (self.split and pack and cut3):
                return [[(tg, T)]]
            order = [(fr(g), to(g)) for g in [r] + peers(r) if fr(g) < to(g)]
            pairs = lambda a, z: (z - a + (pos + a) % PG + PG - 1) // PG
            total, own = sum(pairs(*x) for x in order), pairs(fr(r), to(r)) if fr(r) < to(r) else 0
            a = own // ROUND * ROUND
            cut = [a, a + (total - a) // ROUND // 2 * ROUND, total] if 0 < a < total else [total]
            out, g0 = [], 0
            for g1 in [x for i, x in enumerate(cut) if not i or x > cut[i - 1]]:
                piece, at = [], 0
                for (x, z) in order:
                    o, m = x - (pos + x) % PG, pairs(x, z)
                    f, t = max(g0, at), min(g1, at + m)
                    if f < t:
                        piece.append((max(x, o + (f - at) * PG), min(z, o + (t - at) * PG)))
                    at += m
                out.append(piece)
                g0 = g1
            assert sum(z - x for piece in out for (x, z) in piece) == T - tg
            return out
        W = [work(r) for r in range(NG)] if gath else []
        for r in range(NG):
            k = K(r)
            a, Y, _, xo, mask, inn = Q[r]
            if gath:
                X[r] += [a.get(T * (NHA if self.split else NHQ[r]) * PSB)] + [a.get(T * NHQ[r] * PSB) for _ in (peers(r) if self.split else [])]
            KK = a.get((mr + 31) // 32 * 32768) if mr else None
            ls = a.get(ng * (lc * 5 + 8) + 12) if gath else None
            parts, sel_in = self.split and pack and cut3, 1 if cut3 else NG
            def have_sel(j, i):
                if j >= i and self.drop != 'k eJ':
                    self.wait(k, ('eJ1' if self.drop == 'last eJ' else 'eJ%d' % j, r, l))
                return max(i, j + 1)
            if not parts:
                sel_in = have_sel(NG - 1, sel_in)
            have = not (self.split and pos and self.drop != 'k eV')
            if mr and not have:
                self.wait(k, ('eV', r))
            if mr:
                self.op(k, tag + ' K V fp16', history(r, 0, mr, range(NG)) + [ar(r, KK, 'w')])
                self.op(k, tag + ' attention, masks', [ar(r, mask, 'r'), ar(r, Y, 'r'), ar(r, KK, 'r'), ar(r, xo, 'w')])
            for x, piece in enumerate(W[r]) if gath else []:
                for (y, z) in piece:
                    if parts:
                        for j, g in enumerate(peers(r)):
                            if fr(g) <= y < to(g):
                                sel_in = have_sel(j + 1, sel_in)
                    src = [ar(r, mask, 'r')] if not pack else [('r', ('so%d' % l, r), 0, (to(r) - fr(r)) * SPK)] if parts and fr(r) <= y < to(r) else [ar(r, inn, 'r', y * SPK, (z - y) * SPK)] if parts else \
                        [('r', ('so%d' % l, r), 0, (to(r) - fr(r)) * SPK), ar(r, inn, 'r')]
                    self.op(k, tag + ' lists', src + [ar(r, ls, 'w')])
                if not x and self.split and self.drop != 'k eW':
                    self.wait(k, ('eW', r, l))
                if not x and not mr and not have:
                    self.wait(k, ('eV', r))
                self.op(k, tag + ' attention, own rows', history(r, 0, N, [r]) + [ar(r, ls, 'r'), ar(r, ls, 'w')] + [seg(r, g, 0, 512, 'r', y, z) for g in range(NG) for (y, z) in piece]
                        + [seg(r, g, 1, PSB, 'w', y, z) for g in range(NG) for (y, z) in piece])
                self.rec(k, ('eX%d' % x, r, l))
        if gath and self.split:
            for r in range(NG):
                s = C(r, l)
                if self.drop != 'own eH':
                    self.wait(s, ('eH', r, l))
                for x in range(3):
                    for i, g in enumerate(peers(r)):
                        if x >= len(W[g]):
                            continue
                        if self.drop != 'peers eX':
                            self.wait(s, ('eX%d' % (0 if self.drop == 'last eX' else x), g, l))
                        for (y, z) in W[g][x]:
                            self.op(s, tag + ' pull partial sums', [seg(g, r, 1, PSB, 'r', y, z), ar(r, X[r][2 + i], 'w', y * NHQ[r] * PSB, (z - y) * NHQ[r] * PSB)])
                self.rec(s, ('eY', r, l))
            for r in range(NG):
                for g in range(NG):
                    if self.drop != ('own eY' if g == r else 'peers eY'):
                        self.wait(K(r), ('eY', g, l))
        for r in range(NG) if gath else []:
            self.op(K(r), tag + ' sums', [seg(r, r, 1, PSB, 'r')] + [ar(r, x, 'r') for x in X[r][2:]] + [ar(r, Q[r][3], 'w')])
        for r in range(NG):
            self.op(K(r), tag + ' MQA wo', [ar(r, Q[r][3], 'r'), self.parts(r, t0, t0 + T, 'w')])

    def s1(self, n, b, tag):
        mix, ffn = BLOCKS[b]
        first = n['l'] == 0 and ffn == 'E' and not self.byown
        if first:
            for r in range(NG):
                self.wait(K(r), ('eM', r, 0))
        else:
            self.ready(n)
        if ffn == 'E' and (not first or self.solo) and not self.byown:
            self.route_in(n, b, tag)
        if mix == '*':
            self.mqa(n, b, tag)
        else:
            for r in range(NG):
                self.gdp(n, b, r, tag)
        if first and not self.solo:
            self.ready(n)
            self.route_in(n, b, tag)

    def bring(self, b, tag):                              # the likeliest experts of the next block with experts: w1's slices, then w2's
        b = next((i for i in range(b, NB) if BLOCKS[i][1] == 'E'), NB)
        if not self.cold or b == NB:
            return
        for r in range(NG):
            s = (r, 'ahead')
            if self.drop != 'ahead done':
                self.wait(s, ('done', r))
            for j in range(2):
                self.op(s, tag + ' experts ahead, w%d' % (j + 1), [('w', ('place', r), j, j + 1)])
                self.rec(s, ('in%d' % j, r))
        self.at = b

    def here(self, r, j):
        if self.drop != 'k in%d' % j:
            self.wait(K(r), ('in%d' % j, r))

    def s2(self, n, b, ln, tag):
        T, t0 = n['T'], n['t0']
        N = T * TOPK
        for r in range(NG):
            k = K(r)
            A = Cut().get((T * LAT if self.fast else T * LAT * 2) + N * (EX8 + 2 * LAT + 40 if self.fast else 2 * ER[r] + 4 * LAT + 36) + (12 * 512 * 128 if self.fast else 0))
            ahead = self.byown and self.planned == b and T == self.rows
            for q in ln if not ahead else []:
                self.wait(k, ('eG', r, q['l']))
            if ahead:
                self.wait(k, ('eK', r))
            self.op(k, tag + ' experts', ([rows('pkt', r, PKB, t0, t0 + T, 'r'), ('r', ('plan', r), 0, 1)] if self.byown else [rows('ry%d' % g, r, RTR[g] * 4, t0, t0 + T, 'r') for g in range(NG)] + [rows('rz%d' % g, r, LATR * 2, t0, t0 + T, 'r') for g in range(NG)])
                    + [ar(r, A, 'w')])
            if self.cold and self.at == b:
                for j in range(2):
                    self.here(r, j)
                    self.op(k, tag + ' experts w%d, from the place' % (j + 1), [('r', ('place', r), j, j + 1), ar(r, A, 'r'), ar(r, A, 'w')])
                self.rec(k, ('done', r))
            if not self.x2 and not self.ffn:
                self.op(k, tag + ' sum of the experts', [ar(r, A, 'r'), rows('lp', r, LAT * 4, t0, t0 + T, 'w')])
            for q in ln:
                if self.ffn:
                    self.op(k, tag + ' sum of the experts, a lane', [ar(r, A, 'r'), rows('lp', r, LT16, q['t0'], q['t0'] + q['T'], 'w')])
                elif self.x2:                             # lane by lane, for the three column owners
                    off = [(t0 * LAT + (g * T + q['t0'] - t0) * LATR) * 4 for g in range(NG)]
                    self.op(k, tag + ' sum of the experts, a lane', [ar(r, A, 'r')] + [('w', ('lp', r), x, x + q['T'] * LATR * 4) for x in off])
                self.rec(k, ('eL', r, q['l']))
        for q in ln:
            if self.ffn:
                self.latents_own(q, ln[0]['l'], tag)
            else:
                self.latents(q, t0 * LAT, T, ln[0]['l'], tag)
        if t0 + T == self.rows:
            self.bring(b + 1, tag)

    def latents_own(self, q, first, tag):
        l, t, Tq = q['l'], q['t0'], q['T']
        for r in range(NG):
            s, a, e = C(r, l), lo(Tq, r), lo(Tq, r + 1)
            self.wait(s, ('eL', r, l))
            if first != l:
                self.wait(s, ('eZ', r, first))
            A = [rows('lp', r, LT16, t + a, t + e, 'r')]
            for i, g in enumerate(peers(r)):
                if self.drop != 'peers eL':
                    self.wait(s, ('eL', g, l))
                x = (l * (NG - 1) + i) * OWN
                self.op(s, tag + ' pull latent sums', [rows('lp', g, LT16, t + a, t + e, 'r'), rows('lr', r, LT16, x, x + e - a, 'w')])
                A.append(rows('lr', r, LT16, x, x + e - a, 'r'))
            self.op(s, tag + ' latent sum', A + [rows('lx', r, LAT * 2, l * OWN, l * OWN + e - a, 'w'), rows('ss%d' % r, r, 4, l * OWN, l * OWN + e - a, 'w')])
            self.rec(s, ('eZ', r, l))

    def s3_own(self, n, b, tag):
        T, l, moe = n['T'], n['l'], BLOCKS[b][1] == 'E'
        if self.drop != 'k eD':
            self.ready(n)
        for r in range(NG):
            k, m = K(r), lo(T, r + 1) - lo(T, r)
            As = Cut().get(m * (4096 if moe else 12288) * 2)
            self.op(k, tag + ' w1', [self.xf(r, n, r, 'r'), ar(r, As, 'w')])
            A = [ar(r, As, 'r'), self.sums(r, l, m, 'w')]
            if moe:
                if self.drop != 'own eZ':
                    self.wait(k, ('eZ', r, l))
                A += [rows('lx', r, LAT * 2, l * OWN, l * OWN + m, 'r'), rows('ss%d' % r, r, 4, l * OWN, l * OWN + m, 'r')]
            self.op(k, tag + ' w2', A)

    def latents(self, q, base, T, first, tag):
        l, t, Tq = q['l'], q['t0'], q['T']
        t1 = t - base // LAT
        for r in range(NG):
            s = C(r, l)
            self.wait(s, ('eL', r, l))
            if first != l:
                self.wait(s, ('eZ', r, first))
            off = (base + (r * T + t1) * LATR) * 4
            A = [('r', ('lp', r), off, off + Tq * LATR * 4)]
            for i, g in enumerate(peers(r)):
                if self.drop != 'peers eL':
                    self.wait(s, ('eL', g, l))
                d = (t * (NG - 1) * LATR + i * Tq * LATR) * 4
                self.op(s, tag + ' pull latent sums', [('r', ('lp', g), off, off + Tq * LATR * 4), ('w', ('lr', r), d, d + Tq * LATR * 4)])
                A.append(('r', ('lr', r), d, d + Tq * LATR * 4))
            self.op(s, tag + ' latent sum', A + [rows('lx', r, LATR * 2, t, t + Tq, 'w')] + [rows('ss%d' % r, g, 4, t, t + Tq, 'w') for g in (range(NG) if self.x2 else [r])])
            self.rec(s, ('eQ', r, l))
            if self.x2:
                self.rec(s, ('eZ', r, l))
        if self.x2:
            return
        for r in range(NG):
            s = C(r, l)
            for g in peers(r):
                self.wait(s, ('eQ', g, l))
                self.op(s, tag + ' pull squares', [rows('ss%d' % g, g, 4, t, t + Tq, 'r'), rows('ss%d' % g, r, 4, t, t + Tq, 'w')])
            self.rec(s, ('eZ', r, l))

    def s3(self, n, b, tag):
        T, t0, moe = n['T'], n['t0'], BLOCKS[b][1] == 'E'
        if self.ffn:
            self.s3_own(n, b, tag)
            return
        self.ready(n)
        for r in range(NG):
            k = K(r)
            a = Cut()
            As = a.get(T * (ER[r] if moe else DFR) * 2)
            self.op(k, tag + ' w1', [rows('xf', r, H * 2, t0, t0 + T, 'r'), ar(r, As, 'w')])
            A = [ar(r, As, 'r'), self.parts(r, t0, t0 + T, 'w')]
            if moe:
                for g in range(NG) if self.x2 else [r]:
                    if self.drop != ('own eZ' if g == r else 'peers eZ'):
                        self.wait(k, ('eZ', g, n['l']))
                A += [rows('lx', r, LATR * 2, t0, t0 + T, 'r')] + [rows('ss%d' % g, r, 4, t0, t0 + T, 'r') for g in range(NG)]
            elif self.fast:                               # the fp32 sums of the first half, in the arena
                A.append(ar(r, a.get(T * H * 4), 'w'))
            self.op(k, tag + ' w2', A)

    def chunk(self, T, rest=0):                           # rest: rows that are sure to follow (Engine::prefill_more)
        ln, c = lanes(T, self.pos), self.chunks
        self.tail = {n['l']: self.mtp and (not self.split or n['pos'] + n['T'] > self.pos + T + rest - KSEL) for n in ln}   # set_tail()
        out = lambda n, b: b + 1 < NB or self.tail[n['l']]
        self.cend, self.rows, self.planned, self.at = self.pos + T, T, -1, -1
        self.solo, self.held = self.p2p and len(ln) == 1 and not self.byown, []
        for r in range(NG):
            self.op(K(r), 'c%d ids' % c, [rows('ids', r, 4, 0, T + 1, 'w')])
        self.fetch_next(0, self.pos + T, 'c%d start' % c, len(ln))
        self.bring(0, 'c%d start' % c)
        for n in ln:
            self.coll(n, False, 2, 0, 'c%d b0 L%d start' % (c, n['l']))
        for b in range(NB):
            f = BLOCKS[b][1]
            moe = f == 'E'
            whole = moe and self.fast and len(ln) > 1
            tag = lambda n: 'c%d b%d%s%s L%d' % (c, b, BLOCKS[b][0], f, n['l'])
            for n in ln:
                self.s1(n, b, tag(n))
                if BLOCKS[b][0] == '*' and n is ln[-1]:
                    self.fetch_next(b + 1, self.pos + T, tag(n), len(ln))
                if out(n, b):
                    self.coll(n, 'mix', 1 if f else 2, b if f else b + 1, tag(n) + ' after mixer', b)
            if f:
                if whole:
                    self.s2(dict(l=0, t0=0, T=T, pos=self.pos), b, ln, 'c%d b%d both' % (c, b))
                for n in ln:
                    if not out(n, b):
                        continue
                    if moe and not whole:
                        self.s2(n, b, [n], tag(n))
                    self.s3(n, b, tag(n))
                    self.coll(n, 'ffn', 2, b + 1, tag(n) + ' after FFN', b)
        for n in [n for n in ln if self.tail[n['l']]]:
            tag = 'c%d b%d MTP L%d' % (c, NB, n['l'])
            t0, t1 = n['t0'], n['t0'] + n['T']
            self.ready(n)
            for r in range(NG):
                x = Cut().get(n['T'] * MTC * 2)
                self.op(K(r), tag + ' in', [rows('ids', r, 4, t0 + 1, t1 + 1, 'r'), self.xm(r, n, NB, 0, n['T'], 'r'), ar(r, x, 'w')])
                self.op(K(r), tag + ' linear', [ar(r, x, 'r'), self.parts(r, t0, t1, 'w')])
            self.coll(n, 'mix', 2, NB + 1, tag + ' after linear', NB + 1)
        for n in [n for n in ln if self.tail[n['l']]]:
            tag = 'c%d b%d MTP L%d' % (c, NB, n['l'])
            self.ready(n)
            for r in range(NG):
                a = Cut()
                Y, xq = a.get(n['T'] * 2048), a.get(2 * n['T'] * H * 2)
                self.op(K(r), tag + ' K V', [self.xm(r, n, NB + 1, 0, n['T'], 'r'), ar(r, xq, 'w'), ar(r, Y, 'w')])
                self.wait(K(r), ('eB', r, n['l']))
                self.op(K(r), tag + ' rows', [ar(r, Y, 'r'), rows('db', r, DBR * 4, n['t0'], n['t0'] + n['T'], 'r'), ('w', ('kvm', r), n['pos'], n['pos'] + n['T'])])
        self.pos += T
        self.chunks += 1

    def unordered(self):
        """pairs of operations without an order between them: {(buffer, name, name): count}, total"""
        bad, total = collections.Counter(), 0
        for buf, acc in self.acc.items():
            live = []                                     # accesses that a later one could still collide with
            for (i, m, a, b) in acc:
                p, keep = self.pred[i], []
                for x in live:
                    j, m2, a2, b2 = x
                    if a < b2 and a2 < b and i != j and 'w' in (m, m2):
                        if not (p >> j) & 1:
                            total += 1
                            bad[(buf[0],) + tuple(re.sub(r'^c\d+ b\d+', 'b', self.info[z][1]) for z in (j, i))] += 1
                        elif m == 'w' and a <= a2 and b2 <= b:
                            continue                      # covered by an ordered write: whoever waits for that one waits for this too
                    keep.append(x)
                live = keep + [(i, m, a, b)]
        return bad, total


K = lambda r: (r, 'compute')
C = lambda r, l: (r, 'copy%d' % l)
X = lambda r, l=0: (r, 'owner%d' % l)                      # PfCard::cx
lo = lambda T, g: T * g // NG
TURN = [0] + list(range(NG - 1, 0, -1))                   # kv_split.h kv_turn
SPLIT = None                                              # an uneven split: the turn of every block of a page (kv_map in kv_split.h), None: the equal one


def held(g, n):                                           # rows of the first n positions on card g
    if not SPLIT:
        return n // RND * 32 + min(32, max(0, n % RND - 32 * TURN[g]))
    b = n // 32 % RND
    return (n // PAGE * SPLIT.count(TURN[g]) + SPLIT[:b].count(TURN[g])) * 32 + (n % 32 if SPLIT[b] == TURN[g] else 0)


def uneven(h):                                            # blocks by turn -> SPLIT
    v = []
    for b in range(RND):
        v.append(max((t for t in range(NG) if v.count(t) < h[t]), key=lambda t: (h[t] * (b + 1) - RND * v.count(t), -t)))
    return v


peers = lambda r: [(r + i) % NG for i in range(1, NG)]
rows = lambda buf, r, rb, a, b, m: (m, (buf, r), a * rb, b * rb)
ar = lambda r, x, m, off=0, ln=None: (m, ('arena', r), x[0] + off, x[1] if ln is None else x[0] + off + ln)


class Cut:                                                # PfCut
    def __init__(self, at=0):
        self.at = at

    def get(self, n):
        a = self.at
        self.at += (n + 255) // 256 * 256
        return (a, a + n)

    def copy(self):
        return Cut(self.at)


def lanes(T, pos):
    k = max((T + CAP - 1) // CAP, min(2, max(1, T // 1024)))
    a = ((T + k - 1) // k + PF - 1) // PF * PF
    if a > CAP or T < k * PF:
        a = ((T + k - 1) // k + GC - 1) // GC * GC
    into = pos % GC                                       # the lanes end at multiples of GC of the conversation
    cuts = [0] + [a * j - into for j in range(1, k) if a * j - into < T] + [T]
    assert all((pos + t) % GC == 0 for t in cuts[1:-1]) and all(0 < y - x <= CAP for x, y in zip(cuts, cuts[1:]))
    return [dict(l=i, t0=t, T=y - t, pos=pos + t) for i, (t, y) in enumerate(zip(cuts, cuts[1:]))]


def replay(chunks, pos, one=False, **kw):                 # one: the chunks are one prompt, not a prompt each
    x = Replay(**kw)
    x.pos = pos
    for i, T in enumerate(chunks):
        x.chunk(T, sum(chunks[i + 1:]) if one else 0)
    return x.unordered()


# position of the first chunk, chunks. A mask travels up to 33,280 rows, packed lists above; a context above KW runs over the places of the peers' rows
CASES = [(0, [8192, 100]), (8192, [8192, 8192, 5000]), (16384, [4000, 100, 2, 8192]), (32768, [8192, 1500, 604, 8192, 604]), (67584, [8192, 4096, 4000]),
         (16389, [603, 7, 8192, 1]), (33001, [605, 5000]), (81923, [2, 8192])]          # chunks from any position


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--print', action='store_true')
    ap.add_argument('--chunks')
    ap.add_argument('--pos', type=int, default=0)
    ap.add_argument('--mode', choices=['fast', 'original'], default='fast')
    ap.add_argument('--cards', type=int, choices=[1, 2, 3, 4], default=3, help='number of cards that is replayed (read above, with the constants)')
    a = ap.parse_args()
    src = order()
    if a.print:
        for f in FUNCS:
            print("    '%s': '%s'," % (f, '; '.join(src.get(f, []))))
        return 0
    own = OWN_EH in src['mqa']
    good = total = 0

    def verdict(ok, text):
        nonlocal good, total
        if NG == 1 and not ok and text.startswith('control'):   # one card: a wait for a peer orders nothing, and the forms with an owner or with rows split over cards do not exist. Said, not counted
            print('%-6s %s (one card: this wait orders nothing in the replay)' % ('none', text), flush=True)
            return
        good, total = good + ok, total + 1
        print('%-6s %s' % ('ok' if ok else 'FAILED', text), flush=True)

    if a.chunks:
        bad, n = replay([int(x) for x in a.chunks.split(',')], a.pos, fast=a.mode == 'fast', own_eh=own)
        verdict(not n, '%d unordered pairs' % n)
        for k, v in bad.most_common(12):
            print('        %5d  %s: %s | %s' % ((v,) + k))
        return 1 if n else 0
    for f in FUNCS:
        want = ORDER.get(f, '').split('; ')
        if src.get(f, []) != want:
            i = next((i for i, (x, y) in enumerate(zip(src.get(f, []), want)) if x != y), min(len(want), len(src.get(f, []))))
            verdict(False, 'order of steps in %s differs at call %d: source "%s", replay "%s"' % (f, i, (src.get(f, []) + ['end'])[i], (want + ['end'])[i]))
    if not total:
        verdict(True, 'order of steps: %d calls in %d functions as replayed' % (sum(map(len, src.values())), len(FUNCS)))
    for fast, mtp, split in ((True, False, False), (True, True, False), (False, False, False), (False, True, False), (True, True, True), (False, False, True)):
        for pos, chunks in CASES:
            bad, n = replay(chunks, pos, fast=fast, own_eh=own, mtp=mtp, split=split)
            verdict(not n, '%-8s from position %5d, chunks %s%s%s: %d unordered pairs' % ('fast' if fast else 'original', pos, chunks, ', MTP' if mtp else '', ', split cache' if split else '', n))
            for k, v in bad.most_common(3):
                print('        %5d  %s: %s | %s' % ((v,) + k))
    for pos, chunks in CASES:                             # M5_PF_X=3
        bad, n = replay(chunks, pos, fast=True, own_eh=own, mtp=True, split=True, owns=False)
        verdict(not n, 'fast     from position %5d, chunks %s, MTP, split cache, router rows from all cards: %d unordered pairs' % (pos, chunks, n))
    for pos, chunks in CASES:                             # M5_OWN_FFN=0: every card has a part of the feed-forward
        for p2p in (True, False):
            for ram in (True, False):
                bad, n = replay(chunks, pos, one=ram, fast=True, own_eh=own, mtp=True, split=True, ram=ram, p2p=p2p, ffn=False)
                verdict(not n, 'fast     from position %5d, chunks %s, MTP, split cache%s, feed-forward by all cards%s: %d unordered pairs' % (pos, chunks, ', K/V in host memory' if ram else '', '' if p2p else ', no P2P', n))
    for pos, chunks in CASES:                             # without P2P: no streams of their own for the history, no pieces, no chunk of one lane beside the mixer
        for owns in (True, False):
            bad, n = replay(chunks, pos, fast=True, own_eh=own, mtp=True, split=True, p2p=False, owns=owns)
            verdict(not n, 'fast     from position %5d, chunks %s, MTP, split cache, no P2P%s: %d unordered pairs' % (pos, chunks, '' if owns else ', router rows from all cards', n))
        for ffn in (True, False):                         # M5_XZC 2, 3
            bad, n = replay(chunks, pos, one=True, fast=True, own_eh=own, mtp=True, split=True, ram=True, p2p=False, xz=True, ffn=ffn)
            verdict(not n, 'fast     from position %5d, chunks %s of one prompt, MTP, K/V in host memory, no P2P, stores ahead%s: %d unordered pairs' % (pos, chunks, '' if ffn else ', feed-forward by all cards', n))
            for k, v in bad.most_common(3):
                print('        %5d  %s: %s | %s' % ((v,) + k))
        bad, n = replay(chunks, pos, fast=True, own_eh=own, mtp=True, split=True, ram=True, kvp=False)
        verdict(not n, 'fast     from position %5d, chunks %s, MTP, K/V in host memory, in one go: %d unordered pairs' % (pos, chunks, n))
        for p2p in (True, False):
            bad, n = replay(chunks, pos, one=True, fast=True, own_eh=own, mtp=True, split=True, ram=True, p2p=p2p)
            verdict(not n, 'fast     from position %5d, chunks %s of one prompt, MTP, K/V in host memory%s: %d unordered pairs' % (pos, chunks, '' if p2p else ', no P2P', n))
    global SPLIT
    SPLIT = uneven([43, 43, 10]) if NG == 3 else None     # M5_KV_SPLIT=4,1,4 (3 cards only)
    for pos, chunks in CASES if SPLIT else []:
        bad, n = replay(chunks, pos, fast=True, own_eh=own, mtp=True, split=True, ram=True)
        verdict(not n, 'fast     from position %5d, chunks %s, MTP, K/V in host memory, positions split 43 / 10 / 43: %d unordered pairs' % (pos, chunks, n))
    if SPLIT:
        n = replay([8192, 100], 0, own_eh=True, split=True, own_ec=False, ram=True, kvp=False)[1]
        verdict(n > 0, "control, uneven split without the own card's eC: %d unordered pairs" % n)
    SPLIT = None
    # the detector itself: each of two waits taken out must be noticed
    n = replay([8192, 1500], 16384, own_eh=False)[1]
    verdict(n > 0, "control, without the own card's eH: %d unordered pairs" % n)
    n = replay([8192, 100], 0, own_eh=True, peers_ep=False)[1]
    verdict(n > 0, "control, without the peers' eP at the start of a chunk: %d unordered pairs" % n)
    n = replay([605, 5000], 33001, own_eh=True, split=True, tile=False)[1]
    verdict(n > 0, "control, without the wait for a begun tile of index rows: %d unordered pairs" % n)
    n = replay([8192, 100], 0, own_eh=True, split=True, own_ec=False, kvp=False)[1]   # (pieces wait for collectives that say the same)
    verdict(n > 0, "control, split cache without the own card's eC: %d unordered pairs" % n)
    for ram in (False, True):
        n = replay([8192, 1500], 40960 if ram else 8192, own_eh=True, split=True, ram=ram, drop='k eV')[1]
        verdict(n > 0, "control, without the attention's wait for K/V rows%s: %d unordered pairs" % (', K/V in host memory' if ram else '', n))
    global GATHER
    for d in ('own eU', 'own eH', 'peers eU', 'k eW', 'k eJ', 'last eJ', 'peers eX', 'last eX', 'own eY', 'peers eY'):
        if d == 'last eJ' and NG == 2:                    # one peer: the first one's event is the last one's
            continue
        GATHER = 8192 if d in ('own eU', 'own eH') else SHARE_N       # behind a selection that the cards share the own card's eH says the same: here tokens above GATHER, chunk end below SHARE_N
        ok = not replay([4000, 4000], 6016, own_eh=True, split=True, ram=True)[1]
        n = replay([4000, 4000] if GATHER == 8192 else [8192, 604, 604], 6016 if GATHER == 8192 else 32768, own_eh=True, split=True, ram=True, drop=d)[1]
        verdict(ok and n > 0, "control, attention split by rows without the wait '%s': %d unordered pairs" % (d, n))
    GATHER = SHARE_N
    for d in ('k eE', 'cf eN'):               # K/V rows on their way to host memory
        n = replay([4000, 4000, 4000], 0, own_eh=True, split=True, ram=True, drop=d)[1]
        verdict(n > 0, "control, new K/V rows to host memory without the wait '%s': %d unordered pairs" % (d, n))
    for pos, chunks in CASES:                             # M5_PF_X without 64 to 256
        bad, n = replay(chunks, pos, fast=True, own_eh=own, mtp=True, split=True, ram=True, x2=False)
        verdict(not n, 'fast     from position %5d, chunks %s, MTP, K/V in host memory, copies as before M5_PF_X 64 to 256: %d unordered pairs' % (pos, chunks, n))
    for pos, chunks in CASES if NG == 2 else []:          # experts in host memory: only two cards copy them ahead of their layer
        for fast, p2p, ffn, xz in ((True, True, True, False), (True, True, False, False), (True, False, True, False), (True, False, False, False), (True, False, True, True), (True, False, False, True), (False, True, False, False), (False, False, False, False)):
            bad, n = replay(chunks, pos, one=True, fast=fast, own_eh=own, mtp=True, split=True, ram=True, p2p=p2p, cold=True, ffn=ffn, xz=xz)
            verdict(not n, '%-8s from position %5d, chunks %s of one prompt, MTP, K/V in host memory, experts ahead%s%s%s: %d unordered pairs' % ('fast' if fast else 'original', pos, chunks, ", the owner's feed-forward" if ffn else '', '' if p2p else ', no P2P', ', stores ahead' if xz else '', n))
            for k, v in bad.most_common(3):
                print('        %5d  %s: %s | %s' % ((v,) + k))
    for d in ('ahead done', 'k in0', 'k in1') if NG == 2 else []:
        for chunks in ([8192, 8192], [604, 604]):
            for ffn in (True, False):
                n = replay(chunks, 32768, own_eh=True, split=True, mtp=True, ram=True, cold=True, drop=d, ffn=ffn)[1]
                verdict(n > 0, "control, experts ahead%s without the wait '%s', chunks %s: %d unordered pairs" % (", the owner's feed-forward" if ffn else '', d, chunks, n))
    for d in ('own eZ', 'peers eZ'):                      # the squares of the latents come from the kernels of all cards
        for chunks in ([8192, 8192], [604, 604]):
            n = replay(chunks, 32768, own_eh=True, split=True, mtp=True, ram=True, drop=d, ffn=False)[1]
            verdict(n > 0, "control, without the wait '%s', chunks %s: %d unordered pairs" % (d, chunks, n))
    for d in ('cx eS', 'peers eL', 'peers eS', 'own eS', 'peers eO', 'peers eR', 'all eG'):
        n = replay([8192, 604, 604], 32768, own_eh=True, split=True, mtp=True, drop=d, owns=d in ('own eS', 'peers eO', 'peers eR', 'all eG'))[1]
        verdict(n > 0, "control, without the wait '%s': %d unordered pairs" % (d, n))
    for d in ('own eZ', 'k eD', 'peers eL', 'peers eP'):  # the owner's feed-forward
        for chunks in ([8192, 8192], [604, 604]):
            for p2p in (True, False):
                n = replay(chunks, 32768, own_eh=True, split=True, mtp=True, ram=True, drop=d, p2p=p2p)[1]
                verdict(n > 0, "control, the owner's feed-forward without the wait '%s', chunks %s%s: %d unordered pairs" % (d, chunks, '' if p2p else ', no P2P', n))
    for d in ('peers eL', 'peers eP', 'peers eS'):
        n = replay([8192, 604], 32768, own_eh=True, split=True, mtp=True, ram=True, drop=d, p2p=False, xz=True)[1]
        verdict(n > 0, "control, stores ahead without the wait '%s': %d unordered pairs" % (d, n))
    print('%d of %d ok' % (good, total))
    return 0 if good == total else 1


if __name__ == '__main__':
    sys.exit(main())
