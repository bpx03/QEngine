"""The public calibration set of qengine-convert --mode quality.

`fetch(dir)` downloads a fixed list of public files from huggingface.co (datasets, pinned commits, no gated or
login-only repositories) into a new directory and records their sha256 (`sources.json`); `build(raw, tokenizer, out)`
turns them into token sequences with the source model's own tokenizer:

| pool        | share | from (huggingface.co datasets, file)                                     | form                           |
|-------------|------:|--------------------------------------------------------------------------|--------------------------------|
| web_ja      |  0.10 | allenai/c4 multilingual validation shard 0, ja                            | half plain, half a chat turn   |
| web_zh      |  0.10 | the same, zh                                                             |   asking for a summary         |
| web_other   |  0.20 | the same, en de fr es pl ru ko                                           |                                |
| chat        |  0.14 | OpenAssistant/oasst2 ready trees (the best-ranked reply path, all langs) | chat                           |
| code_chat   |  0.05 | sahil2801/CodeAlpaca-20k                                                  | chat                           |
| code_oss    |  0.14 | ise-uiuc/Magicoder-OSS-Instruct-75K (many languages)                     | chat                           |
| src_python  |  0.06 | codeparrot/codeparrot-clean-valid (Python files)                         | plain                          |
| tool_calls  |  0.09 | NousResearch/hermes-function-calling-v1 func-calling-singleturn          | chat with system prompt        |
| structured  |  0.04 | the same, json-mode-agentic                                              | chat with system prompt        |
| math        |  0.08 | TIGER-Lab/MathInstruct                                                   | chat                           |

Every file is pinned by commit, size and sha256 in FILES: fetch checks both before a download is kept, build checks
every file it reads against FILES (not against what fetch wrote down). Sequences are cut to --maxlen tokens (long
documents in consecutive pieces), duplicates dropped, and any sequence that shares a 12-gram with an evaluation set is
dropped while the quotas fill (so the budget is still met): always the report's chat probes (built in, tokenized here
with the same tokenizer), plus every --exclude case file (the report's --kl-cases), so the calibration never sees the
text it is judged on. The record lists what was excluded by sha256; convert and report warn when an evaluation set is
not in it. Chat turns use the Qwen chat markup (<|im_start|>role ... <|im_end|>).
The order of the sequences is a seeded shuffle; `--part k/n` keeps every n-th sequence from k (disjoint parts of one
set, for a calibration-noise check). The record (`<out>.json` beside the token file) lists the files, their sha256,
the tokens per pool and the 12-gram drops. Downloaded text is data: it is parsed as JSON only, never executed.
"""
import gzip
import hashlib
import json
import os
import random
import urllib.request

UA = {"User-Agent": "qengine-convert-calib/1.0"}
HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
C4 = ("allenai/c4", "1588ec454efa1a09f29cd18ddd04fe05fc8653a2")
C4_FILES = {"ja": "c4-ja-validation.tfrecord-00000-of-00008.json.gz", "zh": "c4-zh-validation.tfrecord-00000-of-00002.json.gz",
            "en": "c4-en-validation.tfrecord-00000-of-00128.json.gz", "de": "c4-de-validation.tfrecord-00000-of-00016.json.gz",
            "fr": "c4-fr-validation.tfrecord-00000-of-00016.json.gz", "es": "c4-es-validation.tfrecord-00000-of-00016.json.gz",
            "pl": "c4-pl-validation.tfrecord-00000-of-00004.json.gz", "ru": "c4-ru-validation.tfrecord-00000-of-00032.json.gz",
            "ko": "c4-ko-validation.tfrecord-00000-of-00001.json.gz"}
# the C4 shards' pinned bytes and sha256 (review M3)
C4_PIN = {"ja": (39720179, "9891d068f288c4211e8d4b4187b66ce1a711983052c6e3745292cec1be951d26"),
          "zh": (35731759, "02321f34e441c1b6101778b998578b4060892ba4f56c6f27dcf626673e45761e"),
          "en": (31106479, "c8901d4f3ea2dfb3cb305b010d9d567a6c5ed60f46f86a1e9f0ee5790aa5f24f"),
          "de": (33813905, "96d7950fb105c2ca965ad1515328da68575ff46fdcf0c68b616834f6d5f9a6be"),
          "fr": (27424596, "94083189714d285cbf9989151f624189e49fe983364447998525f3cc7b67e1c9"),
          "es": (39007383, "76aa59d91f45449786b26b84730264592f38a7012652dfb72b26d3449c3e067f"),
          "pl": (45513863, "36f3e4fc0de11e19dc6cd4a3766a79ce2daf565b1780077209780b084bcdb2b2"),
          "ru": (43480668, "b09488cd225cc3188ccb733f9ed73c1acf90dc158b36db04d706522a72dba7a0"),
          "ko": (38940234, "7e2e9e9a7f1c2eb08c1d91743798595754e73686ede464532c197d4aefaa78d3")}
# (name, repo, commit, file in the repo, bytes, sha256)
FILES = [(f"c4_{lang}", C4[0], C4[1], "multilingual/" + fn) + C4_PIN[lang] for lang, fn in C4_FILES.items()] + [
    ("oasst2", "OpenAssistant/oasst2", "179dd21fc55192153d94adb0e0ce8f69e222bf75",
     "2023-11-05_oasst2_ready.trees.jsonl.gz", 54370156,
     "7a886a16ccfc1173c4f00a6897523e3c95b2785a86ee44a18a98f4f2807ee29b"),
    ("code_alpaca", "sahil2801/CodeAlpaca-20k", "152bb5e9a29651266b018106053980070a0521a1", "code_alpaca_20k.json",
     8057896, "58d136bb7ea8e4b7c5b6ef08831da905d0abfafeb56f8fa519083089dd6a210e"),
    ("magicoder", "ise-uiuc/Magicoder-OSS-Instruct-75K", "5f839b1f368a76b161028bb9edff055db34022b2",
     "data-oss_instruct-decontaminated.jsonl", 203201169,
     "f988f14d3516a9f958eeea310f63903727c6d3463bc9cb435288b6ca4bb09cf9"),
    ("codeparrot", "codeparrot/codeparrot-clean-valid", "4db92d2ec0c1b4c41eeb439cfae16854511d9dcd",
     "file-000000000054.json.gz", 142180683, "7f8c20a737c9084779bcdb853325ad4774d0db52c74aa2a63fd658d6787eb35b"),
    ("hermes_fc", "NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
     "func-calling-singleturn.json", 17793686, "fb2df9fe3f295dfd65b223c2dbf04d6b90006357d737f8f8927749f0bea09527"),
    ("hermes_json", "NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
     "json-mode-agentic.json", 5019263, "7343a1ce0b3c1e894978fc15bb79c695a925f835c91a81786bf59e7379eb5da2"),
    ("math_instruct", "TIGER-Lab/MathInstruct", "b4fdc323a7be1379c9c7c0b67b1de72dfee2111a", "MathInstruct.json",
     212488891, "15b8be9824c31d619078f43baf67f7243c53f475ae4de5f8346b6d3ea9c269dd"),
]
QUOTA = {"web_ja": .10, "web_zh": .10, "web_other": .20, "chat": .14, "code_chat": .05, "code_oss": .14,
         "src_python": .06, "tool_calls": .09, "structured": .04, "math": .08}
ASK = {"ja": "次の記事を要約してください。", "zh": "请总结下面的文章。", "ko": "다음 글을 요약해 주세요.",
       "ru": "Кратко изложи эту статью.", "de": "Fasse den folgenden Artikel zusammen.",
       "fr": "Résume l'article suivant.", "es": "Resume el siguiente artículo.", "pl": "Streść poniższy artykuł.",
       "en": "Summarize the following article."}
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
GRAM = 12
MAX_POOL_DOCS = 20000  # documents read per file at most (the quotas need far fewer)


def local_name(name, file):
    return f"{name}__{os.path.basename(file)}"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _pinned(p, size, sha):
    """None when the file at p has the pinned size and sha256, else what differs"""
    n = os.path.getsize(p)
    if n != size:
        return f"{n} bytes, the pinned file has {size}"
    h = sha_file(p)
    if h != sha:
        return f"sha256 {h[:16]}.., the pinned file has {sha[:16]}.."
    return None


def fetch(out, log=print, opener=None):
    """download FILES into out (a new or empty directory, or one holding exactly an earlier fetch of these files);
    every file must have its pinned size and sha256 before it is kept (review M3); returns the sources record (also
    written to out/sources.json)"""
    opener = opener or urllib.request.urlopen
    os.makedirs(out, exist_ok=True)
    want = {local_name(x[0], x[3]) for x in FILES} | {"sources.json"}
    extra = sorted(set(os.listdir(out)) - want - {x + ".part" for x in want})
    if extra:
        raise ValueError(f"{out} holds other files ({', '.join(extra[:3])}): fetch needs a new, empty directory")
    rec = []
    for name, repo, rev, file, size, sha in FILES:
        p = os.path.join(out, local_name(name, file))
        url = HF.format(repo=repo, rev=rev, file=file)
        if not os.path.exists(p):
            log(f"fetch {repo}@{rev[:8]} {file}")
            with opener(urllib.request.Request(url, headers=UA), timeout=120) as r, open(p + ".part", "wb") as f:
                for b in iter(lambda: r.read(1 << 20), b""):
                    f.write(b)
            bad = _pinned(p + ".part", size, sha)
            if bad:
                os.remove(p + ".part")
                raise ValueError(f"{url}: {bad} (not kept: a proxy, a mirror or the hub served another file)")
            os.replace(p + ".part", p)
        else:
            bad = _pinned(p, size, sha)
            if bad:
                raise ValueError(f"{p}: {bad} (an older or damaged file: fetch into a new directory)")
        rec.append({"name": name, "repo": repo, "revision": rev, "file": file, "url": url, "bytes": size,
                    "sha256": sha})
    with open(os.path.join(out, "sources.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec


# ---------------------------------------------------------------- readers (JSON only)
def _lines(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= MAX_POOL_DOCS:
                return
            line = line.strip()
            if line:
                yield json.loads(line)


def _json_list(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)[:MAX_POOL_DOCS]


def _best_path(node):
    """oasst2 tree: the prompt and, at each step, the best-ranked reply (rank 0, else the first)"""
    out = []
    while node:
        role = "user" if node.get("role") == "prompter" else "assistant"
        out.append((role, node.get("text") or ""))
        reps = [r for r in node.get("replies") or [] if r.get("text")]
        if not reps:
            break
        reps.sort(key=lambda r: (r.get("rank") is None, r.get("rank") or 0))
        node = reps[0]
    return out


def _hermes(conv):
    m = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}
    return [(m.get(t.get("from"), "user"), t.get("value") or "") for t in conv if t.get("value")]


def _path(raw, name):
    f = next(x for x in FILES if x[0] == name)
    return os.path.join(raw, local_name(name, f[3]))


# ---------------------------------------------------------------- evaluation overlap (review M4)
def probe_sha():
    """the identity of the report's built-in chat probes (their text): an exclude entry with this sha256 means the
    probes were excluded"""
    from .report import PROBES
    return hashlib.sha256(json.dumps(PROBES).encode()).hexdigest()


def probe_cases(tok):
    """the report's chat probes as exclusion cases: the user message and the reply, each tokenized plainly"""
    from .report import PROBES
    out = []
    for cid, user, reply in PROBES:
        for j, t in enumerate((user, reply)):
            out.append({"id": f"{cid}_{j}", "token_ids": tok.encode(t, add_special_tokens=False).ids})
    return out


def _exclude_cases(p):
    """the cases of an --exclude file: a JSON list or {"cases": [...]}, each with integer token_ids (review N3)"""
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    cs = d.get("cases") if isinstance(d, dict) else d
    if not isinstance(cs, list) or not all(isinstance(c, dict) and isinstance(c.get("token_ids"), list) and
                                           all(type(i) is int for i in c["token_ids"]) for c in cs):
        raise ValueError(f"--exclude {p}: not a case file (a JSON list or {{\"cases\": [...]}} of cases with integer "
                         "token_ids, tokenized with the same tokenizer)")
    return cs


def overlap_note(rec, kl_sha=None):
    """None when the calibration record shows the report's probes (and kl_sha, a KL case file's sha256, when given)
    as excluded, else a warning text (convert and report print it)"""
    if not rec:
        return ("the calibration file has no record (not made by qengine-convert calib build): its overlap with the "
                "evaluation sets is unknown")
    shas = {e.get("sha256") for e in rec.get("exclude") or []}
    miss = []
    if probe_sha() not in shas:
        miss.append("the report's chat probes")
    if kl_sha and kl_sha not in shas:
        miss.append("this KL case file")
    if not miss:
        return None
    return (f"the calibration set was built without excluding {' and '.join(miss)} (calib build --exclude): the "
            "report's KL may be optimistic where they share text")


def pools_text(raw):
    """{pool: [document]} where a document is ("plain", text) or ("chat", [(role, text), ...])"""
    P = {k: [] for k in QUOTA}
    for lang in C4_FILES:
        k = "web_ja" if lang == "ja" else "web_zh" if lang == "zh" else "web_other"
        for i, d in enumerate(_lines(_path(raw, f"c4_{lang}"))):
            t = (d.get("text") or "").strip()
            if len(t) < 1500:
                continue
            t = t[:5000]
            P[k].append(("chat", [("user", ASK[lang] + "\n\n" + t)]) if i % 2 else ("plain", t))
    for tr in _lines(_path(raw, "oasst2")):
        turns = _best_path(tr.get("prompt"))
        if len(turns) >= 2:
            P["chat"].append(("chat", turns))
    for d in _json_list(_path(raw, "code_alpaca")):
        q = (d.get("instruction") or "") + ("\n\n" + d["input"] if d.get("input") else "")
        P["code_chat"].append(("chat", [("user", q), ("assistant", d.get("output") or "")]))
    for d in _lines(_path(raw, "magicoder")):
        P["code_oss"].append(("chat", [("user", d.get("problem") or ""), ("assistant", d.get("solution") or "")]))
    for d in _lines(_path(raw, "codeparrot")):
        c = d.get("content") or ""
        if 1500 <= len(c) <= 60000:
            P["src_python"].append(("plain", f"# {d.get('repo_name', '')}/{d.get('path', '')}\n" + c))
    for nm, k in (("hermes_fc", "tool_calls"), ("hermes_json", "structured")):
        for d in _json_list(_path(raw, nm)):
            turns = _hermes(d.get("conversations") or [])
            if len(turns) >= 2:
                P[k].append(("chat", turns))
    for d in _json_list(_path(raw, "math_instruct")):
        P["math"].append(("chat", [("user", d.get("instruction") or ""), ("assistant", d.get("output") or "")]))
    return P


def encode(tok, doc):
    """token ids of a document with the chat markup (as tools/q35_gptq.py: role line, text, end, newline)"""
    kind, x = doc
    if kind == "plain":
        return tok.encode(x, add_special_tokens=False).ids
    s = "".join(f"{IM_START}{role}\n{text}{IM_END}\n" for role, text in x)
    return tok.encode(s, add_special_tokens=False).ids


def grams(cases, n=GRAM):
    g = set()
    for c in cases:
        t = c["token_ids"]
        g.update(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
    return g


def build(raw, tokenizer, out, budget=300000, maxlen=2048, seed=0, exclude=(), part=None, log=print,
          default_exclude=True):
    """the token set: [{"id", "src", "token_ids"}] -> out (JSON); record -> out minus .json plus .record.json.
    default_exclude: also drop sequences sharing a 12-gram with the report's chat probes (review M4)"""
    from tokenizers import Tokenizer
    try:
        tok = Tokenizer.from_file(tokenizer)
    except Exception as ex:  # noqa: BLE001  (the tokenizers library raises a bare Exception; review N3)
        raise ValueError(f"--tokenizer {tokenizer}: not a readable tokenizer.json ({ex})") from None
    for m in (IM_START, IM_END):
        if tok.token_to_id(m) is None:
            raise ValueError(f"{tokenizer}: no {m} token (the chat markup of the Qwen family)")
    srcs = []
    for name, repo, rev, file, size, sha in FILES:  # (review M3: against the pinned list, not sources.json)
        p = os.path.join(raw, local_name(name, file))
        if not os.path.isfile(p):
            raise ValueError(f"{p}: missing (qengine-convert calib fetch --out {raw})")
        bad = _pinned(p, size, sha)
        if bad:
            raise ValueError(f"{p}: {bad}: not the pinned file (re-fetch into a new directory)")
        srcs.append({"name": name, "repo": repo, "revision": rev, "file": file,
                     "url": HF.format(repo=repo, rev=rev, file=file), "bytes": size, "sha256": sha})
    ex, exrec = [], []
    for p in exclude:
        ex += _exclude_cases(p)
        exrec.append({"file": os.path.basename(p), "sha256": sha_file(p)})
    if default_exclude:
        ex += probe_cases(tok)
        exrec.append({"file": "the report's chat probes (built in)", "sha256": probe_sha()})
    rg = grams(ex)
    rnd = random.Random(seed)
    P = pools_text(raw)
    for k in P:
        rnd.shuffle(P[k])
    seqs, used, dropped, seen = [], {k: 0 for k in QUOTA}, {}, set()
    for k, f in QUOTA.items():  # (review N5: duplicates and 12-gram drops before a piece counts, so the quotas fill)
        for doc in P[k]:
            if used[k] >= f * budget:
                break
            ids = encode(tok, doc)
            for j in range(0, len(ids), maxlen):
                piece = ids[j:j + maxlen]
                if len(piece) < 64 or used[k] >= f * budget:
                    break
                h = hashlib.sha256(json.dumps(piece).encode()).digest()
                if h in seen:
                    continue
                seen.add(h)
                if rg and any(tuple(piece[i:i + GRAM]) in rg for i in range(len(piece) - GRAM + 1)):
                    dropped[k] = dropped.get(k, 0) + 1
                    continue
                seqs.append((k, piece))
                used[k] += len(piece)
    short = {k: int(f * budget - used[k]) for k, f in QUOTA.items() if used[k] < f * budget}
    keep = seqs
    rnd.shuffle(keep)
    if part:
        a, n = part
        keep = keep[a::n]
    cases = [{"id": f"{k}_{i}", "src": k, "token_ids": s} for i, (k, s) in enumerate(keep)]
    per = {}
    for k, s in keep:
        per[k] = per.get(k, 0) + len(s)
    tmp = out + ".part"
    with open(tmp, "w") as f:
        json.dump(cases, f)
    os.replace(tmp, out)
    rec = {"what": "qengine-convert public calibration set (tools/qformats/calib.py)", "sequences": len(cases),
           "tokens": sum(per.values()), "tokens_per_pool": per, "quota": QUOTA, "budget": budget, "maxlen": maxlen,
           "seed": seed, "part": list(part) if part else None, "files": srcs,
           "tokenizer_sha256": sha_file(tokenizer), "exclude": exrec,
           "dropped_12gram": dropped, "quota_shortfall_tokens": short, "cases_sha256": sha_file(out)}
    with open(record_path(out), "w") as f:
        json.dump(rec, f, indent=1)
    log(f"calibration set {out}: {rec['sequences']} sequences, {rec['tokens']} tokens; 12-gram drops {dropped}"
        + (f"; pools short of their quota (tokens): {short}" if short else ""))
    return rec


def record_path(out):
    return (out[:-5] if out.endswith(".json") else out) + ".record.json"


__all__ = ["FILES", "QUOTA", "fetch", "build", "encode", "grams", "record_path", "sha_file", "probe_sha", "probe_cases",
           "overlap_note"]
