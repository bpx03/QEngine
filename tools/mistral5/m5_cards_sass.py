#!/usr/bin/env python3
"""The kernels of the one library against those of a build that was made for one number of cards (2.7.2 and before: build_mistral5, _1, _2, _4), kernel by kernel.

  m5_cards_sass.py OLD.so N NEW.so [--arch sm_86] [--list] [--diff NAME]

OLD.so: the library for N cards alone. The names differ (the new ones have the number of cards as a namespace, cards3::, or as a template argument), so they are brought to one form first; for the rest see
tools/qe/sass.py. Compared per kernel: instructions, and registers / shared memory of -res-usage. A kernel counts as
  same      equal text
  params    equal but for the places of kernel parameters (c[0x0][0x160] and up): a member of a parameter struct has moved
  consts    as params, and the places of module constants or globals (c[0x3], c[0x4])
  regs      the same instructions with other register names or in another order inside the kernel
  differs   anything else
CPU only (cuobjdump)."""
import argparse
from collections import Counter
import os
import pickle
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ARGS_C = {"k_pf_gemm", "k_pf_exp1", "k_pf_exp2", "k_pf_own", "k_pf_own_st", "k_pf_lat", "k_pf_lat_own", "k_pf_route", "k_pf_sum10", "k_pf_prep", "k_pf_scan", "k_pf_hist", "k_pf_gate",
          "k_pf_mtp_in", "k_pf_kv", "k_pf_kvx", "k_pf_lists", "k_pf_merge", "k_pf_rest", "k_pf_attn_s", "k_promote"}   # the first template argument is the number of cards
ADDR = re.compile(r'^\s*/\*[0-9a-f]{4,}\*/\s*')
ENC = re.compile(r'/\*\s*0x[0-9a-f]+\s*\*/')
PARAM = re.compile(r'c\[0x0\]\[((?:U?R\d+(?:\.\w+)*\+)?)(0x[0-9a-f]+)\]')
CONST = re.compile(r'c\[0x[34]\]\[((?:U?R\d+(?:\.\w+)*\+)?)0x[0-9a-f]+\]')
LABEL = re.compile(r'(`\(\.L_\w+\)|\.L_\w+|\b(?:BRA|BSSY|BRX|CALL\S*|JMP|PBK|SSY)\b.*?)0x[0-9a-f]+')
REG = re.compile(r'\b(U?P|U?R)(\d+)\b')


def split_args(s):
    out, d, a = [], 0, 0
    for i, ch in enumerate(s):
        d += ch in "<(" and 1 or (ch in ">)" and -1 or 0)
        if ch == "," and d == 0:
            out.append(s[a:i].strip()); a = i + 1
    return out + [s[a:].strip()] if s.strip() else []


def name(dem, n=0):
    """The kernel's name and template arguments in the old form."""
    dem = re.sub(r'\bm5::(cards\d::)?', '', dem)
    m = re.search(r'\b(k_\w+)', dem)
    if not m:
        return dem
    k, rest = m.group(1), dem[m.end():]
    args = []
    if rest.startswith("<"):
        d = 0
        for i, ch in enumerate(rest):
            d += ch == "<" and 1 or (ch == ">" and -1 or 0)
            if d == 0:
                args = split_args(rest[1:i]); break
    if k in ARGS_C and args:
        if args[0].startswith("(int)") and (k not in ("k_pf_scan",) or len(args) > 1):
            old_only_int = {"k_pf_gemm": 5, "k_pf_exp1": 4, "k_pf_exp2": 4}.get(k)
            if old_only_int is None or len(args) > old_only_int:
                args = args[1:]
    if args == ["(int)0"] and k not in ("k_pf_score",):
        args = []
    if k == "k_pf_plan" and args:                        # <HITS>: two cards count the picks; the other instance is the other numbers'
        args = [] if ("1" in args[0].replace("(bool)", "")) == (n == 2) else args
    return k + ("<" + ", ".join(args) + ">" if args else "")


def dump(so, arch, want, n=0):
    t = subprocess.run(["cuobjdump", "-sass", "-arch", arch, so], capture_output=True, text=True, check=True).stdout
    raw = {}
    cur = None
    for l in t.split("\n"):
        m = re.match(r'\s*Function : (\S+)', l)
        if m:
            cur = raw[m.group(1)] = []; continue              # (a small kernel that every engine_cardsN.cu launches is there once an object: the same code)
        if cur is None or not ADDR.match(l) and not re.match(r'\s*\.L_', l):
            continue
        l = ENC.sub("", ADDR.sub("", l)).strip()
        if l:
            cur.append(l)
    names = list(raw)
    dem = subprocess.run(["cu++filt"], input="\n".join(names), capture_output=True, text=True, check=True).stdout.split("\n")
    out = {}
    for m, d in zip(names, dem):
        if want and not want(d):
            continue
        out[m] = (name(d, n), raw[m])
    return out


def usage(so, arch):
    t = subprocess.run(["cuobjdump", "-res-usage", "-arch", arch, so], capture_output=True, text=True)
    r = {}
    cur = None
    for l in (t.stdout + t.stderr).split("\n"):
        m = re.search(r'Function (\S+?):', l)
        if m:
            cur = m.group(1); continue
        if cur and "REG:" in l:
            r[cur] = re.sub(r'\s*(CONSTANT\[\d+\]:\d+|GLOBAL:\d+)\s*', ' ', l).strip()
            cur = None
    return r


def fix(L, how):
    out = []
    for l in L:
        if how >= 1:
            l = PARAM.sub(lambda m: f"c[0x0][{m.group(1)}P]" if int(m.group(2), 16) >= 0x160 or m.group(1) else m.group(0), l)
        if how >= 2:
            l = CONST.sub(r"c[\1G]", l)
        out.append(l)
    return out


SUM = re.compile(r'^((?:@!?U?P\S* )?)(U?IADD3(?:\.X)?|U?IADD|FADD|FMUL|IMUL)( [^,]*, )(.*?)( ;)$')


def shape(L):
    """The instructions without register names, .reuse marks and branch distances, sums with their operands in one order; in any order."""
    out = []
    for l in fix(L, 2):
        l = REG.sub(r"\1", LABEL.sub(r"\1", re.sub(r"\.reuse", "", l))).replace("IMAD.U32 ", "IMAD ")
        m = SUM.match(l)
        out.append(m.group(1) + m.group(2) + m.group(3) + ", ".join(sorted(m.group(4).split(", "))) + m.group(5) if m else l)
    return sorted(out)


FLOAT = re.compile(r"^(?:@!?U?P\S* )?((?:FADD|FMUL|FFMA|FMNMX|MUFU|FSETP|FSET|FCMP|F2F|F2I|I2F|HADD2|HMUL2|HFMA2|HMNMX2|FRND|FSWZADD|DADD|DMUL|DFMA)[\w.]*)")


def floats(L):
    """How often each floating-point instruction stands there."""
    return Counter(m.group(1) for m in map(FLOAT.match, L) if m)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("old"); ap.add_argument("n", type=int); ap.add_argument("new")
    ap.add_argument("--arch", default="sm_86"); ap.add_argument("--list", action="store_true"); ap.add_argument("--diff", action="append", help="unified diff of the first kernel whose name holds this (again: another one)"); ap.add_argument("--multiset", action="store_true", help="--diff: instructions that only one of the two has, whatever their order"); ap.add_argument("--cache", help="folder for the dumps of a library, by its path and time")
    a = ap.parse_args()
    def cards(d):   # kernels of another number of cards out
        m = re.search(r'\bcards(\d)::', d)
        if m:
            return int(m.group(1)) == a.n
        k = re.search(r'\b(k_\w+)<\(int\)(\d+)', d)
        return not (k and k.group(1) in ARGS_C and int(k.group(2)) not in (0, a.n))
    def kept(f, so, tag, *more):
        c = a.cache and os.path.join(a.cache, f"{f.__name__}_{tag}_{a.arch}_" + os.path.realpath(so).replace("/", "_") + f"_{os.stat(so).st_mtime_ns}.pkl")
        if c and os.path.exists(c):
            return pickle.load(open(c, "rb"))
        r = f(so, a.arch, *more)
        if c:
            os.makedirs(a.cache, exist_ok=True); pickle.dump(r, open(c, "wb"))
        return r
    with ThreadPoolExecutor(4) as ex:
        fo, fn, uo, un = ex.submit(kept, dump, a.old, "all", None), ex.submit(kept, dump, a.new, a.n, cards, a.n), ex.submit(kept, usage, a.old, "all"), ex.submit(kept, usage, a.new, "all")
        old, new, uo, un = fo.result(), fn.result(), uo.result(), un.result()
    O = {}; N = {}
    for D, S, u in ((old, O, uo), (new, N, un)):
        for m, (k, L) in D.items():
            if k in S:
                print("twice:", k)
            S[k] = (L, u.get(m, "?"))
    res = {"same": [], "params": [], "consts": [], "regs": [], "differs": []}
    for k in sorted(set(O) & set(N)):
        x, y = O[k], N[k]
        kind = "differs"
        for i, w in enumerate(("same", "params", "consts")):
            if fix(x[0], i) == fix(y[0], i):
                kind = w; break
        if kind == "differs" and shape(x[0]) == shape(y[0]):
            kind = "regs"
        if x[1] != y[1] and kind != "differs":
            kind = "differs"
        res[kind].append(k)
    if a.diff:
        import difflib
        for w in a.diff:
            for k in sorted(set(O) & set(N)):
                if w in k and k in res["differs"]:
                    print("=====", k[:200], "\n old", O[k][1], "\n new", N[k][1])
                    print("\n".join(list(difflib.unified_diff(shape(O[k][0]), shape(N[k][0]), "old", "new", lineterm="", n=0) if a.multiset else difflib.unified_diff(fix(O[k][0], 2), fix(N[k][0], 2), "old", "new", lineterm="", n=1))[:60]))
                    break
        return 0
    tot = len(O)
    print(f"{a.n} cards: {tot} kernels in the old library, {len(N)} here for this number; both: {len(set(O) & set(N))}")
    for k, v in res.items():
        print(f"  {k}: {len(v)} of {tot}")
    print("  only old:", sorted(set(O) - set(N))[:40]); print("  only new:", sorted(set(N) - set(O))[:40])
    for k in res["differs"]:
        print(f"  D {k[:200]}  {len(O[k][0])} -> {len(N[k][0])} lines | floating point {'the same' if floats(O[k][0]) == floats(N[k][0]) else 'DIFFERS'} | {O[k][1]} | {N[k][1]}")
    if a.list:
        for w in ("params", "consts", "regs"):
            for k in res[w]:
                print(" ", w, k[:200])
    return 1 if res["differs"] or set(O) ^ set(N) else 0


if __name__ == "__main__":
    sys.exit(main())
