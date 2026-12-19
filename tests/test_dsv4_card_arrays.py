"""DSV4: no array indexed by a card may have a literal size (CPU, no build).

The engine ran on exactly three cards for a long time; an array `x[3]` indexed by a card, or a loop `< 3` over the cards,
reads past its end (or skips a card) with four. Every such array is sized by MAXCARDS (src/models/dsv4/engine_plan.h), every
such loop runs to the card count. The scan looks for, in the host code of src/models/dsv4:
  1. `name[2]` / `name[3]` declared, and `name[...]` (that dimension) indexed by a card expression: a `.card`, `.dev`,
     gs_card(...), or a loop variable whose loop runs over the cards;
  2. an array of 2, 3 or 4 filled through a counter (`name[n++]`) inside a loop over the cards (a list of peers);
  3. a loop with the literal bound 2 or 3 whose variable indexes a per-card member (cards, ash, d_ls, ev_probe, ...);
  4. a device or card number, or cards.size(), compared with a literal 3 (a choice made for 3 cards names the count NC).
Second check: every exchange kernel (the pushes and the pulls that poll for another card's words) runs on its card's one main
stream. So whatever a card owes the others has finished before it starts to wait, and a waiting kernel can never hold up a kernel
the others wait for, whatever hardware queue or order the GPU picks. A pull on a side stream would break that. Not checked here:
what a push depends on (the side stream st2 must be joined first), and the waits for the CPU lane.
python3 tests/test_dsv4_card_arrays.py  (or pytest)
"""
import glob
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "models", "dsv4")
# the link lane: a debug path for three cards, off with any other count (lk_load)
SKIP = {"tier_link.h", "tier_link_engine.h"}
CARDS = r"(?:E->)?cards\.size\(\)|\bNC\b|\bNCq\b|\bnc\b|\blastq?\b|\bMAXCARDS\b"
CARD_EXPR = re.compile(r"\bcard\b|\bdev\b|\bgs_card\(|\bW\.card\b")
DECL = re.compile(r"(?<![\w.>\]])(\w+)((?:\[[^\[\]]+\])+)\s*(?:=|;|,|\))")
FOR = re.compile(r"for \((?:int|size_t) (\w+) = [^;]*; ([^;]*);")


LIT = re.compile(r"(?:\b(?:d|dev|card)|[.>](?:dev|card)) < 3\b|cards\.size\(\) (?:==|!=|>|<=) 3\b")


def strip(s):
    s = re.sub(r"//[^\n]*", "", s)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', s)


def functions(src):
    """Top-level chunks (brace depth 0 to 0), with the offset of their first line."""
    depth, start, line, out = 0, 0, 1, []
    sl = 1
    for i, ch in enumerate(src):
        if ch == "\n":
            line += 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            if depth == 0:
                out.append((sl, src[start:i + 1]))
                start, sl = i + 1, line
    out.append((sl, src[start:]))
    return out


def decls(text):
    """name -> set of dimensions with a literal 2 or 3 (declarations only: a type name stands before the name)."""
    d = {}
    for m in DECL.finditer(text):
        before = text[max(0, m.start() - 160):m.start()]
        stmt = re.split(r"[;{}()]", before)[-1]
        if not before.rstrip().endswith("}") and not re.match(r"\s*(?:static |const |volatile |constexpr |thread_local )*[\w:]+(?:<[^;]*>)?[\s*&]+(?:[^=]*,\s*\*?|(?:.*= [^,]*),\s*\*?)?$", stmt) \
                or re.match(r"\s*(?:return|else|delete)\b", stmt):
            continue
        for i, dim in enumerate(re.findall(r"\[([^\[\]]+)\]", m.group(2))):
            if dim.strip() in ("2", "3", "4"):   # (4: only for rule 2; many real fours are the K/V sources)
                d.setdefault(m.group(1), set()).add((i, dim.strip()))
    return d


def index_of(text, name):
    """(position, [index expressions]) of every use name[..][..]."""
    for m in re.finditer(r"\b%s\[" % re.escape(name), text):
        i, idx = m.end() - 1, []
        while i < len(text) and text[i] == "[":
            depth, j = 0, i
            while j < len(text):
                depth += (text[j] == "[") - (text[j] == "]")
                if depth == 0:
                    break
                j += 1
            idx.append(text[i + 1:j])
            i = j + 1
        yield m.start(), idx


def loop_head(text, pos):
    i = text.index("(", pos)
    depth = 0
    while True:
        depth += (text[i] == "(") - (text[i] == ")")
        i += 1
        if depth == 0:
            return text[pos:i]


def loop_body(text, pos):
    """The statement a `for (` at pos runs: its block, or up to the `;` (nested loops included)."""
    i = text.index("(", pos)
    depth = 0
    while True:
        depth += (text[i] == "(") - (text[i] == ")")
        i += 1
        if depth == 0:
            break
    j, depth = i, 0
    while j < len(text):
        depth += (text[j] in "{(") - (text[j] in "})")
        if depth == 0 and (text[j] == ";" or text[j] == "}"):
            break
        j += 1
    return text[i:j + 1]


def scan(files):
    """files: {name: source}. Returns the list of violations."""
    src = {f: strip(s) for f, s in files.items()}
    shared = {}   # members and file-level arrays: visible in every file
    for s in src.values():
        for _, c in functions(s):
            head = c.split("{")[0]   # (of a function: its signature and the file-level lines before it)
            if re.search(r"\b(?:struct|class|namespace)\b[^;()]*$", head):
                head = c   # a type (or a whole namespace): its members
            for n, dims in decls(head).items():
                shared.setdefault(n, set()).update(dims)
    bad = []
    for f, s in src.items():
        for l0, c in functions(s):
            local = decls(c)
            loops = [(m.start(), m.group(1), m.group(2)) for m in FOR.finditer(c)]
            inside = [(m.start(), m.start() + len(loop_head(c, m.start())) + len(loop_body(c, m.start())))
                      for m in FOR.finditer(c) if re.search(CARDS, m.group(2))]

            def over_cards(pos, var):
                last = [x for x in loops if x[0] < pos and x[1] == var]
                return bool(last) and re.search(CARDS, last[-1][2]) is not None

            names = dict(shared)
            for n, dims in local.items():
                names[n] = dims
            for n, dims in names.items():
                for pos, idx in index_of(c, n):
                    for dim, size in dims:
                        if dim >= len(idx):
                            continue
                        e = idx[dim].strip()
                        if re.fullmatch(r"\w+\+\+", e):
                            at = max((m.start() for m in re.finditer(r"\b%s\[[234]\]" % re.escape(n), c[:pos])), default=-1)
                            if any(p0 < pos <= p1 and at < p0 for p0, p1 in inside):   # (declared inside the loop: per card)
                                bad.append("%s:%d: %s[%s] fills an array of a literal size in a loop over the cards"
                                           % (f, l0 + c.count("\n", 0, pos), n, e))
                            continue
                        if size != "4" and (CARD_EXPR.search(e) or any(over_cards(pos, v) for v in re.findall(r"\b[a-z]\w*\b", e))):
                            bad.append("%s:%d: %s[...] has a literal size and is indexed by a card: [%s]"
                                       % (f, l0 + c.count("\n", 0, pos), n, e))
            for pos, var, cond in loops:
                if not re.fullmatch(r"%s < [23](?: && .*)?" % var, cond.strip()):
                    continue
                body = loop_body(c, pos)
                if re.search(r"\b(?:cards|ash|d_ls|d_dls|head_k|head_qk|ev_probe|ev_hd|ex|pend)\[%s\]" % var, body):
                    bad.append("%s:%d: loop '%s' over the cards has a literal bound" % (f, l0 + c.count("\n", 0, pos), cond.strip()))
            for m in LIT.finditer(c):
                bad.append("%s:%d: '%s' compares a card number or the card count with a literal" % (f, l0 + c.count("\n", 0, m.start()), m.group(0)))
    return sorted(set(bad))


def sources():
    out = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "*"))):
        if p.endswith((".cuh", ".h", ".cu", ".cpp")) and os.path.basename(p) not in SKIP:
            out[os.path.basename(p)] = open(p, encoding="utf-8").read()
    return out


def test_no_literal_card_arrays():
    src = sources()
    assert len(src) > 30, "source directory not found"
    bad = scan(src)
    assert not bad, "\n".join(bad)


def exchange_kernels(src):
    """The kernels of kernels/exchange.cuh that store or wait for exchange words (directly or through ll_gate)."""
    parts = re.split(r"(?=__global__ )", re.sub(r"//[^\n]*", "", src))[1:]
    return sorted({re.search(r"(k_\w+)\(", p).group(1) for p in parts if re.search(r"ll_wait|ll_store|st\.volatile", p)})


MAIN = {"c.st", "k.st", "pk.st"}


def off_stream(files):
    """(launches found, those not on the main stream). Not scanned: the start-up test (load.cuh)."""
    n, bad = 0, []
    names = exchange_kernels(open(os.path.join(ROOT, "kernels", "exchange.cuh"), encoding="utf-8").read())
    assert len(names) >= 11, names
    launch = re.compile(r"\b(%s)\s*(?:<[^<>]*>)?\s*<<<(.*?)>>>" % "|".join(sorted(names, key=len, reverse=True)), re.S)
    for f, s in files.items():
        if f == "load.cuh" or "kernels" in f:
            continue
        s = strip(s)
        for m in launch.finditer(s):
            n += 1
            st = m.group(2).split(",")[-1].strip()
            if st == "st":   # a local name of the main stream: the last declaration before the launch
                fn = s.rfind("\n}", 0, m.start())   # (of the same function)
                d = re.findall(r"cudaStream_t st = ([\w.]+);", s[max(fn, 0):m.start()])
                st = d[-1] if d else st
            if st not in MAIN:
                bad.append("%s: %s runs on %s" % (f, m.group(1), st))
    return n, bad


def test_exchanges_on_the_main_stream():
    n, bad = off_stream(sources())
    assert n >= 13, "only %d exchange launches found" % n
    assert not bad, "\n".join(bad)
    s = "cudaStream_t st = c.st2; k_xpull<<<4, 128, 0, st>>>(g); k_xpush<<<1, 1, 0, c.st>>>(g); k_ypull_n<2><<<R * TOPK, 256, 0, c.cp>>>(a);"
    assert off_stream({"x.cuh": s}) == (3, ["x.cuh: k_xpull runs on c.st2", "x.cuh: k_ypull_n runs on c.cp"])


def test_the_scan_finds_them():
    s = """struct Layer { int card; struct A { int g; } ash[3]; float* ok[MAXCARDS] = {}; float* w[3] = {}; };
static double g_mb[3][11] = {};
static void f(Engine* E, Layer& W) {
    int hk[3], nh = 0;
    for (int k = 0; k < (int)E->cards.size(); k++) hk[k] = 1;
    for (int j = 0; j < 3; j++) E->cards[j].run();
    const int Nm[3] = {1, 2, 3};
    for (int q = 0; q < 3; q++) use(Nm[q], W.w[q], W.ok[W.card]);
    use(W.ash[W.card], g_mb[c.dev][2]);
    uint4* dst[2] = {};
    int nd = 0, srcs[4] = {2, 8, 14, 20};
    for (int j = 0; j < (int)E->cards.size(); j++)
        if (j != W.card) dst[nd++] = E->cards[j].rx4;
    for (int s = 0; s < 4; s++) use(srcs[s]);
    if (c.dev < 3) use(0);
    if (E->cards.size() == 3) use(1);
}
"""
    bad = "\n".join(scan({"x.cuh": s}))
    for want in ("x.cuh:5: hk", "x.cuh:6: loop 'j < 3'", "x.cuh:9: ash", "x.cuh:9: g_mb", "x.cuh:13: dst[nd++]",
                 "x.cuh:15: '.dev < 3'", "x.cuh:16: 'cards.size() == 3'"):
        assert want in bad, (want, bad)
    assert "srcs" not in bad, bad
    assert "Nm" not in bad and " w[" not in bad and " ok[" not in bad, bad


if __name__ == "__main__":
    test_the_scan_finds_them()
    test_no_literal_card_arrays()
    test_exchanges_on_the_main_stream()
    print("test_dsv4_card_arrays: passed")
