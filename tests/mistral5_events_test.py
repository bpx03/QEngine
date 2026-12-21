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
Accesses inside one kernel are not covered. The one wait the replay takes from the source itself is the own card's eH (review 3, H1).
"""
import argparse
import collections
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src/models/mistral5/prefill.cuh')
NG, H, PF, GC, TOPK, LAT, LATR, KSEL, PG = 3, 3072, 128, 32, 10, 768, 256, 2048, 16
SPK, LK16, XD8, DBR, EX8, YS, PSW, GHC = (KSEL + 32) * 2, H * 2 + H // 32 * 2, H + 128, 132, 1408, 6144, 20512, 8
ER, NHQ, RTR = [1376, 1376, 1344], [6, 5, 5], [172, 172, 168]
GATHER = SHARE_N = 16384
KW = 36864                                                # the attention's window: the engine's is 132,096 (-DM5_KWIN=36864 builds this one); the order of the steps is the same
wide = lambda end: end > 2 * KW
CHUNK = 8192
CAP = min(CHUNK, (CHUNK // 2 + PF) // PF * PF)
OWN = CAP // NG + 1
BLOCKS = []                                               # [mixer, ffn] as make_blocks()
for ch in 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-':
    if ch in 'M*':
        BLOCKS.append([ch, ''])
    else:
        BLOCKS[-1][1] = ch
NB = len(BLOCKS)
FUNCS = ('coll', 'ready', 's1', 'route_in', 'gdp', 'rows_done', 'after_rows', 'kv_in', 'fetch', 'window', 'fetch_next', 'put', 'expand', 'mqa', 's2', 'latents', 's3', 'mtp_in', 'mtp_kv', 'start', 'run_chunk')
OWN_EH = 'wait p.cs[l] p.eH[l]'
ORDER = {                                                 # --print shows the source's
    'coll': ('record p.eP[l] k.s; wait p.cs[l] p.eP[l]; wait p.cs[l] c[g].eP[l]; wait p.cs[l] c[g].eP[l]; pull p.cs[l] d; k_pf_own on copy; '
        'record p.eS[l] p.cs[l]; wait p.cs[l] c[g].eS[l]; pull p.cs[l] p.xf+a; pull p.cs[l] xm8; pull p.cs[l] p.xm+a; record p.eM[l] p.cs[l]; '
        'pull p.cs[l] p.xs+a; record p.eD[l] p.cs[l]; k_pf_unx8 on copy; gemm; record p.eB[l] p.cs[l]'),
    'ready': ('wait k.s p.eD[n.l]'),
    's1': ('wait k.s p.eM[n.l]; ready; route_in; mqa; gdp; ready; route_in'),
    'route_in': ('gemm; record p.eR[l] k.s; wait p.cs[l] c[g].eR[l]; pull p.cs[l] p.ry[g]+(u64)n.t0*RTR[g]; pull p.cs[l] p.rz[g]+(u64)n.t0*LATR; '
        'record p.eG[l] p.cs[l]'),
    'gdp': ('dense8; gemm; gemm; wait k.s p.eB[n.l]; k_pf_prep; k_pf_scan; k_pf_hist; k_pf_gate; finish; finish'),
    'rows_done': ('record p.eC k.s'),
    'after_rows': ('wait c[r].cs[0] c[r].eC; wait c[r].cs[0] c[g].eC'),
    'kv_in': ('pull p.cs[0] q.kv[t]+from*o.kvb(); record p.eV[sl] p.cs[0]'),
    'fetch': ('rows_done; after_rows; pull p.cs[0] q.ik[t]; record p.eI p.cs[0]; kv_in'),
    'window': ('rows_done; after_rows; kv_in'),
    'fetch_next': ('fetch'),
    'put': ('k_pf_kv; k_pf_kv'),
    'expand': ('k_pf_kvx; k_pf_kvx'),
    'mqa': ('fetch; k_pf_mqa_in; wait k.s p.eB[l]; put; gemm; wait k.s p.eI; expand; k_pf_score; k_pf_select; k_pf_selpack; k_pf_select; '
        'cudaMemcpyAsync; record p.eH[l] k.s; wait p.cs[l] p.eH[l]; wait p.cs[l] c[g].eH[l]; pull p.cs[l] s.pack?q[r].in[i]+s.fr[g]*s.sb:(char*); '
        'record p.eJ[l] p.cs[l]; gemm; put; window; window; wait k.s p.eV[sl]; expand; window; wait k.s p.eJ[l]; k_pf_selunpack; k_pf_attn; '
        'k_pf_lists; k_pf_attn_g; k_pf_attn_g; finish'),
    's2': ('s2; wait k.s p.eG[q.l]; k_pf_route; k_pf_plan; experts8; gemm; gemm; k_pf_sum10; k_pf_sum10; record p.eL[q.l] k.s; latents'),
    'latents': ('wait p.cs[l] p.eL[l]; wait p.cs[l] p.eZ[first]; wait p.cs[l] c[g].eL[l]; pull p.cs[l] d; k_pf_lat on copy; record p.eQ[l] p.cs[l]; '
        'wait p.cs[l] c[g].eQ[l]; pull p.cs[l] p.ss[g]+n.t0; record p.eZ[l] p.cs[l]'),
    's3': ('ready; gemm; gemm; wait k.s p.eZ[n.l]; gemm; gemm; gemm; finish; wait k.s p.eZ[n.l]; finish'),
    'mtp_in': ('ready; k_pf_mtp_in; finish'),
    'mtp_kv': ('ready; k_pf_mqa_in; gemm; wait k.s p.eB[n.l]; put'),
    'start': ('cudaMemcpyAsync; cudaMemcpyAsync; cudaMemcpyAsync'),
    'run_chunk': ('fetch_next; coll; s1; fetch_next; coll; s2; s2; s3; coll; mtp_in; coll; mtp_kv'),
}


def order():
    """The calls of the source per function: wait STREAM EVENT, record EVENT STREAM, pull, kernel launches and the steps they call."""
    s = re.sub(r'//[^\n]*', '', open(SRC).read())
    out = {}
    heads = [(m.start(), m.group(1)) for m in re.finditer(r'^    (?=\S)(?:static )?(?:template <[^\n]*> )?[\w:<>\*& ]+ (\w+)\([^\n]*\{', s, re.M)]
    call = re.compile(r'cudaStreamWaitEvent\((?P<ws>[\w.\[\]]+), (?P<we>c\[\(r \+ i\) % NG\]\.\w+(?:\[\w+\])?|[\w.\[\]]+)|cudaEventRecord\((?P<re>[\w.\[\]]+), (?P<rs>[\w.\[\]]+)\)'
                      r'|(?P<pull>\bpull)\((?P<ps>[\w.\[\]]+), (?P<pd>(?:[^,()]|\([^()]*\))+)|(?P<k>k_pf_\w+)(?:<[\w, ]+>)?<<<(?P<ks>.*?)>>>|\b(?P<f>gemm8?|dense8|finish|experts8|cudaMemcpyAsync)(?:<[^;()]*?>)?\((?=\w)'
                      r'|\b(?P<c>coll|ready|s1|s2|s3|route_in|mqa|gdp|latents|start|mtp_in|mtp_kv|fetch|fetch_next|put|expand|rows_done|after_rows|kv_in|window)\((?=\w|PfLane|\))')
    for i, (at, name) in enumerate(heads):
        if name not in FUNCS:
            continue
        end = heads[i + 1][0] if i + 1 < len(heads) else len(s)
        body = s[s.index('{', at):end]
        seq = out.setdefault(name, [])
        for m in call.finditer(body):
            g = m.groupdict()
            if g['ws']:
                seq.append('wait %s %s' % (g['ws'], g['we'].replace('c[(r + i) % NG]', 'c[g]')))
            elif g['re']:
                seq.append('record %s %s' % (g['re'], g['rs']))
            elif g['pull']:
                seq.append('pull %s %s' % (g['ps'], re.sub(r'\s+', '', g['pd'])))
            else:
                seq.append((g['k'] or g['f'] or g['c']) + (' on copy' if 'cs[' in (g['ks'] or '') else ''))
    return out


class Replay:
    def __init__(self, fast=True, own_eh=True, peers_ep=True, mtp=False, split=False, own_ec=True):      # split: the K/V cache split over the cards; mtp: the MTP layer is loaded; blocks NB (head read) and NB + 1 (MTP layer)
        self.mtp, self.split, self.own_ec = mtp, split, own_ec
        self.fast, self.own_eh, self.peers_ep = fast, own_eh, peers_ep
        self.last, self.pred, self.ev, self.info = {}, [], {}, []
        self.acc = collections.defaultdict(list)
        self.pend = collections.defaultdict(list)
        self.part = ('pk', LK16) if fast else ('part', H * 4)
        self.pos = self.chunks = self.cend = 0
        self.have = dict(b=-1, to=0, w=[-1, -1], upto=[0, 0])

    # streams and events. An operation knows all operations that are done before it, as a bit set
    def op(self, st, name, rw):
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

    def mix8(self, b):
        return self.fast and b < NB and BLOCKS[b][0] == 'M'

    def xm(self, r, n, b, a, e, m):                       # rows a..e of a lane in either layout of xm
        base, rb = n['t0'] * H * 2, XD8 if self.mix8(b) else H * 2
        return (m, ('xm', r), base + a * rb, base + e * rb)

    def parts(self, r, a, b, m):
        return rows(self.part[0], r, self.part[1], a, b, m)

    def coll(self, n, w, which, b, tag):
        l, T, t0 = n['l'], n['T'], n['t0']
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
            else:
                A.append(self.parts(r, t0 + a, t0 + e, 'r'))
                for i, g in enumerate(peers(r)):
                    self.wait(s, ('eP', g, l))
                    d = (l * 2 + i) * OWN * H * 4
                    x = (('recv', r), d, d + (e - a) * self.part[1])
                    self.op(s, tag + ' pull partial', [self.parts(g, t0 + a, t0 + e, 'r'), ('w',) + x])
                    A.append(('r',) + x)
            A.append(('w', ('R', r), l * OWN * 3 * H * 4, (l * OWN + e - a) * 3 * H * 4))
            if which == 1:
                A.append(rows('xf', r, H * 2, t0 + a, t0 + e, 'w'))
            else:
                A.append(self.xm(r, n, b, a, e, 'w'))
                if sc:
                    A.append(rows('xs', r, H * 2, t0 + a, t0 + e, 'w'))
            self.op(s, tag + ' owner', A)
            self.rec(s, ('eS', r, l))
        for r in range(NG):
            s = C(r, l)
            for g in peers(r):
                self.wait(s, ('eS', g, l))
            for g in peers(r):
                a, e = lo(T, g), lo(T, g + 1)
                if which == 1:
                    self.op(s, tag + ' pull xf', [rows('xf', g, H * 2, t0 + a, t0 + e, 'r'), rows('xf', r, H * 2, t0 + a, t0 + e, 'w')])
                else:
                    self.op(s, tag + ' pull xm', [self.xm(g, n, b, a, e, 'r'), self.xm(r, n, b, a, e, 'w')])
            if which == 2:
                self.rec(s, ('eM', r, l))
                for g in peers(r) if sc else []:
                    a, e = lo(T, g), lo(T, g + 1)
                    self.op(s, tag + ' pull xs', [rows('xs', g, H * 2, t0 + a, t0 + e, 'r'), rows('xs', r, H * 2, t0 + a, t0 + e, 'w')])
            self.rec(s, ('eD', r, l))
        for r in range(NG) if which == 2 and b != NB else []:
            s, x = C(r, l), self.xm(r, n, b, 0, T, 'r')
            if self.mix8(b):
                self.op(s, tag + ' unx8', [x, rows('xb', r, H * 2, t0, t0 + T, 'w')])
                x = rows('xb', r, H * 2, t0, t0 + T, 'r')
            self.op(s, tag + ' decay beta, index key', [x, rows('db', r, DBR * 4, t0, t0 + T, 'w')])
            self.rec(s, ('eB', r, l))

    def ready(self, n):
        for r in range(NG):
            self.wait(K(r), ('eD', r, n['l']))

    def route_in(self, n, b, tag):
        l, t0, T = n['l'], n['t0'], n['T']
        two = lambda g, r, m: [rows('ry%d' % g, r, RTR[g] * 4, t0, t0 + T, m), rows('rz%d' % g, r, LATR * 2, t0, t0 + T, m)]
        for r in range(NG):
            self.op(K(r), tag + ' router', [rows('xs', r, H * 2, t0, t0 + T, 'r')] + two(r, r, 'w'))
            self.rec(K(r), ('eR', r, l))
        for r in range(NG):
            for g in peers(r):
                self.wait(C(r, l), ('eR', g, l))
                self.op(C(r, l), tag + ' pull router', two(g, g, 'r') + two(g, r, 'w'))
            self.rec(C(r, l), ('eG', r, l))

    def gdp(self, n, b, r, tag):
        T, t0, k, a, st = n['T'], n['t0'], K(r), Cut(), ('state%d' % b, r)
        Y, o, xo = a.get(T * YS * 4), a.get(T * 512 * 4), a.get(T * 1024)
        z = a.get((T + GC - 1) // GC * GHC * PSW * 4)
        self.op(k, tag + ' GDP q k v', [self.xm(r, n, b, 0, T, 'r'), ar(r, Y, 'w')])
        self.wait(k, ('eB', r, n['l']))
        self.op(k, tag + ' GDP prep', [ar(r, Y, 'r'), rows('db', r, DBR * 4, t0, t0 + T, 'r'), ('r', st, 0, 4), ar(r, z, 'w')])
        self.op(k, tag + ' GDP scan', [ar(r, z, 'r'), ar(r, o, 'w'), ('w', st, 0, 4)])
        if b + 1 == NB and not self.mtp:
            return
        self.op(k, tag + ' GDP gate', [ar(r, Y, 'r'), ar(r, o, 'r'), ar(r, xo, 'w')])
        self.op(k, tag + ' GDP wo', [ar(r, xo, 'r'), self.parts(r, t0, t0 + T, 'w')])

    def rows_done(self):
        for r in range(NG):
            self.rec(K(r), ('eC', r))

    def after_rows(self, r):
        s = C(r, 0)
        if self.own_ec:
            self.wait(s, ('eC', r))
        for g in peers(r):
            self.wait(s, ('eC', g))

    def kv_in(self, r, b, w, to, tag):                    # window w of the peers' K/V rows below `to` into its place
        s, w0 = C(r, 0), w // 2 * 2 * KW
        for g in peers(r):
            a, e, sh = held(g, w * KW), held(g, min(to, (w + 1) * KW)), held(g, w0)
            self.op(s, tag + ' pull K V rows', [('r', ('kv%d' % b, g), a * 528, e * 528), ('w', ('rows%d0' % g, r), (a - sh) * 528, (e - sh) * 528)])
        self.rec(s, ('eV', r, w & 1))

    def fetch(self, b, pos, end, tag):
        h = self.have = dict(b=b, to=pos, w=[-1, -1], upto=[0, 0])
        self.rows_done()
        for w in (0, 1):
            if not wide(end) or (w + 1) * KW <= pos:
                h['w'][w], h['upto'][w] = w, min(pos, (w + 1) * KW)
        for r in range(NG):
            self.after_rows(r)
            if end > KSEL:
                for g in peers(r):
                    self.op(C(r, 0), tag + ' pull index rows', [('r', ('ik%d' % b, g), 0, held(g, pos) * 132), ('w', ('rows%d1' % g, r), 0, held(g, pos) * 132)])
                self.rec(C(r, 0), ('eI', r))
            for w in (0, 1):
                if h['w'][w] == w and (not w or pos > KW):
                    self.kv_in(r, b, w, pos, tag)

    def window(self, b, w, N, tag):
        h, to = self.have, min(N, (w + 1) * KW)
        if h['w'][w & 1] == w and h['upto'][w & 1] >= to:
            return
        h['w'][w & 1], h['upto'][w & 1] = w, to
        self.rows_done()
        for r in range(NG):
            self.after_rows(r)
            self.kv_in(r, b, w, to, tag)

    def fetch_next(self, b, end, tag):
        b = next((i for i in range(b, NB) if BLOCKS[i][0] == '*'), NB)
        if self.split and b < NB:
            self.fetch(b, self.pos, end, tag)

    def mqa(self, n, b, tag):
        l, T, t0, pos = n['l'], n['T'], n['t0'], n['pos']
        N = pos + T
        cp = (N + 1023) // 1024 * 1024
        words = cp // 32
        first = max(0, min(T, KSEL - pos))
        sel = first < T
        cut3, pack, wd = sel and N > SHARE_N, words * 4 > SPK and pos >= GATHER, self.split and wide(self.cend)
        sb = SPK if pack else words * 4
        fr = lambda g: first + lo(T - first, g) if cut3 else first
        to = lambda g: first + lo(T - first, g + 1) if cut3 else T
        nw, cw = (N + KW - 1) // KW, min(cp, KW)
        ww = cw // 32 if pack else words
        assert nw == 1 or pack
        Q, kv = [], lambda r: ('kv%d' % b, r)
        if self.split:
            if self.have['b'] != b or self.have['to'] != pos:
                self.fetch(b, pos, self.cend, tag)
            self.have['to'] = N
        # what a card writes of K/V and of the index: its cache and, split, the copies of the peers' rows (K/V rows: not in a wide chunk)
        def cache(r, m, a, e, ix):
            if not self.split:
                return [(m, kv(r) if ix else ('v' + kv(r)[0], r), a, e)]
            rb = 132 if ix else 528
            return [(m, ('ik%d' % b if ix else 'kv%d' % b, r), held(r, a) * rb, held(r, e) * rb)] + [(m, ('rows%d%d' % (g, ix), r), held(g, a) * rb, held(g, e) * rb) for g in peers(r) if ix or not wd]
        def window_rows(r, w, a, e):                      # what the expansion of window w reads
            if not self.split:
                return [('r', ('v' + kv(r)[0], r), a, e)]
            w0 = w // 2 * 2 * KW
            return [('r', kv(r), held(r, a) * 528, held(r, e) * 528)] + [('r', ('rows%d0' % g, r), (held(g, a) - held(g, w0)) * 528, (held(g, e) - held(g, w0)) * 528) for g in peers(r)]
        for r in range(NG):
            k, nh, a = K(r), NHQ[r], Cut()
            Y, yi = a.get(T * (nh * 256 + 512) * 4), a.get(T * 2048)
            xq, xi, xo = a.get(T * H * 2), a.get(T * H * 2), a.get(T * nh * 512)
            self.op(k, tag + ' MQA in', [self.xm(r, n, b, 0, T, 'r'), ar(r, xq, 'w'), ar(r, xi, 'w')])
            self.wait(k, ('eB', r, l))
            self.op(k, tag + ' index key', [rows('db', r, DBR * 4, t0, t0 + T, 'r')] + cache(r, 'w', pos, N, 1))
            mask = None if pack else a.get(T * words * 4)
            inn = a.get(T * SPK) if pack else None
            keep = a.copy()
            if sel:
                I, sr = a.get(cp * 256), min(1024, max(64, (64 << 20) // cp // 64 * 64))
                sc = a.get(sr * cp * 4)
                ms = a.get(sr * words * 4) if pack else None
                if self.split:
                    self.wait(k, ('eI', r))
                self.op(k, tag + ' index', [ar(r, xi, 'r'), ar(r, yi, 'w'), ar(r, I, 'w')] + [('r',) + x[1:] for x in cache(r, 'r', 0, N, 1)])
                if pack:
                    out = ('w', ('so%d' % l, r), 0, (to(r) - fr(r)) * SPK) if cut3 else ar(r, inn, 'w')
                    self.op(k, tag + ' select', [ar(r, yi, 'r'), ar(r, I, 'r'), ar(r, sc, 'w'), ar(r, ms, 'w'), out])
                else:
                    self.op(k, tag + ' select', [ar(r, yi, 'r'), ar(r, I, 'r'), ar(r, sc, 'w'), ar(r, mask, 'w', fr(r) * words * 4, (to(r) - fr(r)) * words * 4)])
            if first:
                self.op(k, tag + ' select first', [ar(r, mask, 'w', 0, first * words * 4)])
            if cut3 and not pack:
                self.op(k, tag + ' own selection out', [ar(r, mask, 'r', fr(r) * words * 4, (to(r) - fr(r)) * words * 4), ('w', ('so%d' % l, r), 0, (to(r) - fr(r)) * sb)])
            self.rec(k, ('eH', r, l))
            Q.append([keep, Y, xq, xo, mask, inn])
        for r in range(NG) if cut3 else []:
            s = C(r, l)
            if self.own_eh:
                self.wait(s, ('eH', r, l))
            for g in peers(r):
                self.wait(s, ('eH', g, l))
                m = (to(g) - fr(g)) * sb
                self.op(s, tag + ' pull selection', [('r', ('so%d' % l, g), 0, m), ar(r, Q[r][5] if pack else Q[r][4], 'w', fr(g) * sb, m)])
            self.rec(s, ('eJ', r, l))
        tg = min(T, max(0, GATHER - pos))
        ng, lc, gath = (T - tg + PG - 1) // PG, (min(N, KW, PG * KSEL) + 63) // 32 * 32, tg < T and sel
        X = []
        for r in range(NG):
            k = K(r)
            a, Y, xq, xo, mask, inn = Q[r]
            self.op(k, tag + ' MQA q k v', [ar(r, xq, 'r'), ar(r, Y, 'w')])
            self.op(k, tag + ' K V rows', [ar(r, Y, 'r')] + cache(r, 'w', pos, N, 0))
            KK = a.get(cw * 512)
            V = a.get(cw * 512) if tg or not gath else None
            VR = a.get(cw * 512) if gath else None
            ls = a.get(ng * lc * 4 + ng * 4 + ng * lc * 2) if gath else None
            mw = a.get(T * ww * 4) if pack else mask
            st = a.get(ng * NHQ[r] * 32 * 132 * 4) if nw > 1 else None
            X.append((KK, V, VR, ls, mw, st))
        for w in range(nw):
            r0, r1 = w * KW, min(N, (w + 1) * KW)
            if wd:
                self.window(b, w, N, tag)
                if not w:
                    self.window(b, 1, N, tag)
            for r in range(NG):
                k, (KK, V, VR, ls, mw, st) = K(r), X[r]
                if self.split and r0 < pos + (T if wd else 0):
                    self.wait(k, ('eV', r, w & 1))
                self.op(k, tag + ' K V w%d' % w, window_rows(r, w, r0, r1) + [ar(r, KK, 'w')] + [ar(r, x, 'w') for x in (V, VR) if x])
            if wd and w + 2 < nw:
                self.window(b, w + 2, N, tag)
            for r in range(NG):
                k, (KK, V, VR, ls, mw, st) = K(r), X[r]
                Y, xo, inn = Q[r][1], Q[r][3], Q[r][5]
                if cut3 and not w:
                    self.wait(k, ('eJ', r, l))
                if pack:
                    self.op(k, tag + ' unpack selections', [('r', ('so%d' % l, r), 0, (to(r) - fr(r)) * SPK), ar(r, inn, 'r'), ar(r, mw, 'w')])
                more = [ar(r, x, 'r') for x in (V, VR, ls) if x] + ([ar(r, ls, 'w')] if ls else []) + ([ar(r, st, 'r'), ar(r, st, 'w')] if st else [])
                self.op(k, tag + ' attention', [ar(r, mw, 'r'), ar(r, Y, 'r'), ar(r, KK, 'r'), ar(r, xo, 'w')] + more)
        for r in range(NG):
            self.op(K(r), tag + ' MQA wo', [ar(r, Q[r][3], 'r'), self.parts(r, t0, t0 + T, 'w')])

    def s1(self, n, b, tag):
        mix, ffn = BLOCKS[b]
        first = n['l'] == 0 and ffn == 'E'
        if first:
            for r in range(NG):
                self.wait(K(r), ('eM', r, 0))
        else:
            self.ready(n)
        if ffn == 'E' and not first:
            self.route_in(n, b, tag)
        if mix == '*':
            self.mqa(n, b, tag)
        else:
            for r in range(NG):
                self.gdp(n, b, r, tag)
        if first:
            self.ready(n)
            self.route_in(n, b, tag)

    def s2(self, n, b, ln, tag):
        T, t0 = n['T'], n['t0']
        N = T * TOPK
        for r in range(NG):
            k = K(r)
            A = Cut().get((T * LAT if self.fast else T * LAT * 2) + N * (EX8 + 2 * LAT + 36 if self.fast else 2 * ER[r] + 4 * LAT + 36))
            for q in ln:
                self.wait(k, ('eG', r, q['l']))
            self.op(k, tag + ' experts', [rows('ry%d' % g, r, RTR[g] * 4, t0, t0 + T, 'r') for g in range(NG)] + [rows('rz%d' % g, r, LATR * 2, t0, t0 + T, 'r') for g in range(NG)]
                    + [ar(r, A, 'w'), rows('lp', r, LAT * 4, t0, t0 + T, 'w')])
            for q in ln:
                self.rec(k, ('eL', r, q['l']))
        for q in ln:
            self.latents(q, t0 * LAT, T, ln[0]['l'], tag)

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
                self.wait(s, ('eL', g, l))
                d = (t * 2 * LATR + i * Tq * LATR) * 4
                self.op(s, tag + ' pull latent sums', [('r', ('lp', g), off, off + Tq * LATR * 4), ('w', ('lr', r), d, d + Tq * LATR * 4)])
                A.append(('r', ('lr', r), d, d + Tq * LATR * 4))
            self.op(s, tag + ' latent sum', A + [rows('lx', r, LATR * 2, t, t + Tq, 'w'), rows('ss%d' % r, r, 4, t, t + Tq, 'w')])
            self.rec(s, ('eQ', r, l))
        for r in range(NG):
            s = C(r, l)
            for g in peers(r):
                self.wait(s, ('eQ', g, l))
                self.op(s, tag + ' pull squares', [rows('ss%d' % g, g, 4, t, t + Tq, 'r'), rows('ss%d' % g, r, 4, t, t + Tq, 'w')])
            self.rec(s, ('eZ', r, l))

    def s3(self, n, b, tag):
        T, t0, moe = n['T'], n['t0'], BLOCKS[b][1] == 'E'
        self.ready(n)
        for r in range(NG):
            k = K(r)
            As = Cut().get(T * (ER[r] if moe else 4096) * 2)
            self.op(k, tag + ' w1', [rows('xf', r, H * 2, t0, t0 + T, 'r'), ar(r, As, 'w')])
            A = [ar(r, As, 'r'), self.parts(r, t0, t0 + T, 'w')]
            if moe:
                self.wait(k, ('eZ', r, n['l']))
                A += [rows('lx', r, LATR * 2, t0, t0 + T, 'r')] + [rows('ss%d' % g, r, 4, t0, t0 + T, 'r') for g in range(NG)]
            self.op(k, tag + ' w2', A)

    def chunk(self, T):
        ln, c, last = lanes(T, self.pos), self.chunks, NB if self.mtp else NB - 1
        self.cend = self.pos + T
        for r in range(NG):
            self.op(K(r), 'c%d ids' % c, [rows('ids', r, 4, 0, T + 1, 'w')])
        self.fetch_next(0, self.pos + T, 'c%d start' % c)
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
                    self.fetch_next(b + 1, self.pos + T, tag(n))
                if b < last:
                    self.coll(n, True, 1 if f else 2, b if f else b + 1, tag(n) + ' after mixer')
            if b < last and f:
                if whole:
                    self.s2(dict(l=0, t0=0, T=T, pos=self.pos), b, ln, 'c%d b%d both' % (c, b))
                for n in ln:
                    if moe and not whole:
                        self.s2(n, b, [n], tag(n))
                    self.s3(n, b, tag(n))
                    self.coll(n, True, 2, b + 1, tag(n) + ' after FFN')
        for n in ln if self.mtp else []:
            tag = 'c%d b%d MTP L%d' % (c, NB, n['l'])
            t0, t1 = n['t0'], n['t0'] + n['T']
            self.ready(n)
            for r in range(NG):
                x = Cut().get(n['T'] * 4096)
                self.op(K(r), tag + ' in', [rows('ids', r, 4, t0 + 1, t1 + 1, 'r'), self.xm(r, n, NB, 0, n['T'], 'r'), ar(r, x, 'w')])
                self.op(K(r), tag + ' linear', [ar(r, x, 'r'), self.parts(r, t0, t1, 'w')])
            self.coll(n, True, 2, NB + 1, tag + ' after linear')
        for n in ln if self.mtp else []:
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
lo = lambda T, g: T * g // NG
TURN = [0, 2, 1]                                          # kv_split.h
SPLIT = None                                              # an uneven split: the turn of every block of a page (kv_map in kv_split.h), None: the equal one


def held(g, n):                                           # rows of the first n positions on card g
    if not SPLIT:
        return n // 96 * 32 + min(32, max(0, n % 96 - 32 * TURN[g]))
    b = n // 32 % 96
    return (n // 3072 * SPLIT.count(TURN[g]) + SPLIT[:b].count(TURN[g])) * 32 + (n % 32 if SPLIT[b] == TURN[g] else 0)


def uneven(h):                                            # blocks by turn -> SPLIT
    v = []
    for b in range(96):
        v.append(max((t for t in range(NG) if v.count(t) < h[t]), key=lambda t: (h[t] * (b + 1) - 96 * v.count(t), -t)))
    return v


peers = lambda r: [(r + 1) % NG, (r + 2) % NG]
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
    return [dict(l=i, t0=t, T=min(a, T - t), pos=pos + t) for i, t in enumerate(range(0, T, a))]


def replay(chunks, pos, **kw):
    x = Replay(**kw)
    x.pos = pos
    for T in chunks:
        x.chunk(T)
    return x.unordered()


# position of the first chunk, chunks. A mask travels up to 33,280 rows, packed lists above; more than two windows (KW) make a chunk wide
CASES = [(0, [8192, 100]), (8192, [8192, 8192, 5000]), (16384, [4000, 100, 2, 8192]), (32768, [8192, 1500]), (67584, [8192, 4096, 4000])]   # the last: windows, wide chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--print', action='store_true')
    ap.add_argument('--chunks')
    ap.add_argument('--pos', type=int, default=0)
    ap.add_argument('--mode', choices=['fast', 'original'], default='fast')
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
    global SPLIT
    SPLIT = uneven([43, 43, 10])                          # M5_KV_SPLIT=4,1,4
    for pos, chunks in CASES:
        bad, n = replay(chunks, pos, fast=True, own_eh=own, mtp=True, split=True)
        verdict(not n, 'fast     from position %5d, chunks %s, MTP, positions split 43 / 10 / 43: %d unordered pairs' % (pos, chunks, n))
    n = replay([8192, 100], 0, own_eh=True, split=True, own_ec=False)[1]
    verdict(n > 0, "control, uneven split without the own card's eC: %d unordered pairs" % n)
    SPLIT = None
    # the detector itself: each of two waits taken out must be noticed
    n = replay([8192, 1500], 16384, own_eh=False)[1]
    verdict(n > 0, "control, without the own card's eH: %d unordered pairs" % n)
    n = replay([8192, 100], 0, own_eh=True, peers_ep=False)[1]
    verdict(n > 0, "control, without the peers' eP at the start of a chunk: %d unordered pairs" % n)
    n = replay([8192, 100], 0, own_eh=True, split=True, own_ec=False)[1]
    verdict(n > 0, "control, split cache without the own card's eC: %d unordered pairs" % n)
    print('%d of %d ok' % (good, total))
    return 0 if good == total else 1


if __name__ == '__main__':
    sys.exit(main())
