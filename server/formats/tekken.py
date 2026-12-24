"""Tokenizer of a Mistral tekken.json (the vendor's tokenizer file; those checkpoints have no tokenizer.json): the same
byte-level BPE as a `tokenizers` JSON, so everything that takes one (Markers, Detok, llguidance) works unchanged.

tekken.json: `config` (the pre-tokenizer's pattern, the vocabulary size, the number of special tokens, the version),
`vocab` (rank -> bytes, base64) and `special_tokens` (rank -> control token). Id of a special token = its rank; id of a
vocabulary entry = its rank + the number of special tokens. A pair merges when its bytes are an entry, the lowest rank
first: every split of an entry into two entries becomes a merge, in rank order.

Control tokens come only from the added tokens. Text of a request never becomes one: content_markers.Markers encodes it
with the added tokens switched off (the vendor's library encodes text without special tokens too).
"""
import base64
import hashlib
import json
import os

FILE = "tekken.json"
BUILD = 1  # of the conversion below: a change makes a new cache file


def _alphabet():
    """byte -> the character of the GPT-2 byte-level alphabet (core/detok.py reads it back)"""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    out = {b: chr(b) for b in keep}
    out.update({b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in out)})
    return out


def tokenizer_dict(tk):
    """The `tokenizers` JSON (as a dict) of a parsed tekken.json."""
    cfg = tk["config"]
    n_sp, size = int(cfg["default_num_special_tokens"]), int(cfg["default_vocab_size"])
    special = {int(t["rank"]): t["token_str"] for t in tk.get("special_tokens") or ()}
    for i in range(n_sp):  # (the vendor's library fills the gaps the same way)
        special.setdefault(i, f"<SPECIAL_{i}>")
    if len(special) != n_sp or len(set(special.values())) != n_sp:
        raise ValueError(f"{FILE}: the special tokens are not {n_sp} different ones")
    rank = {}
    for i, t in enumerate(tk["vocab"][:size - n_sp]):
        b = base64.b64decode(t["token_bytes"])
        if t["rank"] != i or (i < 256 and b != bytes([i])):
            raise ValueError(f"{FILE}: unexpected vocabulary entry {i}")
        rank[b] = i
    if len(rank) != size - n_sp:
        raise ValueError(f"{FILE}: {len(rank)} different vocabulary entries, expected {size - n_sp}")
    ab = _alphabet()
    text = {b: "".join(map(ab.__getitem__, b)) for b in rank}
    vocab = {special[i]: i for i in range(n_sp)}
    for b, r in rank.items():
        if text[b] in vocab:  # (one name for two ids: a tokenizers vocabulary cannot hold it)
            raise ValueError(f"{FILE}: vocabulary entry {r} has the name of a special token ({text[b]!r})")
        vocab[text[b]] = r + n_sp
    merges = []
    for b in rank:  # (in rank order)
        parts = [(rank[b[:k]], rank[b[k:]], k) for k in range(1, len(b)) if b[:k] in rank and b[k:] in rank]
        merges += [[text[b[:k]], text[b[k:]]] for _, _, k in sorted(parts)]
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    return {
        "version": "1.0", "truncation": None, "padding": None, "normalizer": None, "post_processor": None,
        "added_tokens": [{"id": i, "content": special[i], "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i in range(n_sp)],
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": cfg["pattern"]}, "behavior": "Isolated", "invert": False}, level]},
        "decoder": level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": merges},
    }


def tokenizer_json(path, cache_dir=None):
    """(the tokenizers JSON text, a note for the start-up line) of a tekken.json; kept in the cache directory, since the
    conversion takes seconds. A cache that cannot be read or written is no error."""
    with open(path, "rb") as f:
        raw = f.read()
    key = hashlib.sha256(raw).hexdigest()[:16]
    cache_dir = cache_dir or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
                                          "qengine", "tekken")
    cp = os.path.join(cache_dir, f"tokenizer-{key}-{BUILD}.json")
    try:
        with open(cp, encoding="utf-8") as f:
            text = f.read()
        if text.endswith("}"):
            return text, f"{path} (converted, cached)"
    except (OSError, UnicodeDecodeError):
        pass
    text = json.dumps(tokenizer_dict(json.loads(raw)), ensure_ascii=False)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{cp}.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, cp)
    except OSError as ex:
        print(f"tokenizer cache not written: {ex}", flush=True)
    return text, f"{path} (converted)"
