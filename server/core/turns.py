"""Prefix reuse of generated replies: keys of assistant turns (canonical tool-call arguments, QE_TURN_KEY_CANON),
the same reply sent back, and compact disk persistence of generated reply token IDs alongside --disk-cache."""
import array
import hashlib
import json
import os
import re
import struct
import sys

from formats.tools import _canon_json, _tool_props, open_tag_nogt


WS = re.compile(r"\s+")


_TC_BLOCK = re.compile(r"(<tool_call>)(.*?)(</tool_call>)", re.S)
_TC_XML = re.compile(r"\s*<function=([^>\n]+)>(.*)</function>\s*", re.S)
_TC_XML_P = re.compile(r"\s*<parameter=([^>\n]+)>(.*?)</parameter>", re.S)
_TC_GLM_P = re.compile(r"\s*<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


def _canon_value(v):
    """A parameter value as rendered text: a JSON object / array with its keys sorted (the client re-serialized it),
    anything else (strings, numbers, true / True, text that is not JSON) exactly as written"""
    try:
        x = json.loads(v)
    except Exception:
        return v
    return json.dumps(_canon_json(x), ensure_ascii=False) if isinstance(x, (dict, list)) else v


def _canon_params(pairs, body, pat):
    """[(key, value)] sorted by key (stable), or None when the pairs do not cover the whole body (not a clean parse)"""
    if "".join(m.group(0) for m in pat.finditer(body)).strip() != body.strip():
        return None
    return sorted(((k.strip(), _canon_value(v)) for k, v in pairs), key=lambda kv: kv[0])


def _canon_call(body):
    """One <tool_call> body with its argument keys in a canonical order (issue #101), None when it does not parse.
    Forms: JSON ({"name", "arguments"}), Qwen XML (<function=..><parameter=..>), GLM (name<arg_key>..<arg_value>..)."""
    b = body.strip()
    if b.startswith("{"):
        try:
            x = json.loads(b)
        except Exception:
            return None
        if isinstance(x, dict) and isinstance(x.get("arguments"), str):
            try:
                x = dict(x, arguments=json.loads(x["arguments"]))
            except Exception:
                return None
        return json.dumps(_canon_json(x), ensure_ascii=False)
    head = open_tag_nogt(body)
    if head:  # [tc-open-repair] (the client got this call and sends it back with a whole tag)
        body = f"<function={head[0]}>{head[1]}"
    m = _TC_XML.fullmatch(body)
    if m:
        ps = _canon_params(_TC_XML_P.findall(m.group(2)), m.group(2), _TC_XML_P)
        return None if ps is None else (f"<function={m.group(1).strip()}>" +
                                        "".join(f"<parameter={k}>{v}</parameter>" for k, v in ps) + "</function>")
    name, sep, rest = body.partition("<arg_key>")
    if sep and "<" not in name:
        rest = sep + rest
        ps = _canon_params(_TC_GLM_P.findall(rest), rest, _TC_GLM_P)
        return None if ps is None else (name.strip() +
                                        "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in ps))
    return None


def canon_turn(text):
    """[i101-turnkey] An assistant turn's text with each tool call's arguments in a canonical order: a client that
    re-serializes `arguments` with its keys in another order sends back the same turn. Values are kept as written
    (a changed value, or "True" vs true, still differs). The text unchanged when any call does not parse."""
    if "<tool_call>" not in text:
        return text
    out, bad = [], False

    def sub(m):
        nonlocal bad
        c = _canon_call(m.group(2))
        if c is None:
            bad = True
            return m.group(0)
        return m.group(1) + c + m.group(3)
    out = _TC_BLOCK.sub(sub, text)
    return text if bad else out


def _same(a, b):
    """The same JSON value: keys in any order, 5.0 is 5 (JavaScript writes it so), true is not 1"""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return a is b if isinstance(a, bool) or isinstance(b, bool) else a == b


def same_reply(a, b, tools):
    """The reply a the model wrote and b the client sent (ChatFormat.reply_content): the same reasoning, text and calls. An
    argument that only one of them has does not count when it holds the default of the tool's schema (Claude Code sends Edit
    with "replace_all": false)."""
    if a[:2] != b[:2] or [c["name"] for c in a[2]] != [c["name"] for c in b[2]]:
        return False
    props = None
    for x, y in zip(a[2], b[2]):
        p, q = x["arguments"], y["arguments"]
        if not all(_same(p[k], q[k]) for k in p.keys() & q.keys()):
            return False
        for k in p.keys() ^ q.keys():
            props = _tool_props(tools) if props is None else props
            sch = (props.get(x["name"]) or {}).get(k)
            if not isinstance(sch, dict) or "default" not in sch or not _same(sch["default"], p[k] if k in p else q[k]):
                return False
    return True


def turn_key(text):
    """The key of an assistant turn's generated ids (Generator.remember_turn / encode): the turn's text without
    whitespace, tool-call arguments in a canonical key order (canon_turn; QE_TURN_KEY_CANON=0: the text as sent)"""
    if TURN_KEY_CANON:
        text = canon_turn(text)
    return hashlib.blake2b(WS.sub("", text).encode(), digest_size=16).digest()


TURN_KEY_CANON = os.environ.get("QE_TURN_KEY_CANON", "1") != "0"

# ----------------------------------------------------------------------------- disk persistence of generated reply IDs
# Compact, tokenizer-scoped binary cache saved inside --disk-cache so restarts reproduce non-canonical BPE splits
# (Generator.replies / Generator.gen_turns) and hit persisted KV archives instead of re-prefilling from scratch.
# Format (little-endian):
#   8B magic "QEREP001" | 1B mode (1=replies, 2=gen_turns) | 3B pad | 4B payload_len | 16B blake2b(payload) | payload
# Mode 1 payload: uint32 n_entries, then LRU->MRU: 16B key | uint16 n_replies | n_replies * (uint32 n_tok | n_tok*4B int32)
# Mode 2 payload: uint32 n_entries, then LRU->MRU: 16B key | uint32 n_tok | n_tok*4B int32
_REP_MAGIC = b"QEREP001"
_REP_HDR = struct.Struct("<8sB3xI16s")
_REP_MODE_REPLIES = 1
_REP_MODE_GENTURNS = 2


def reply_cache_path(disk_dir, family, seg_cut, seg_mark, tok_json):
    """Tokenizer- and format-scoped hidden filename inside --disk-cache (ignored by .m5k/.qfk/.hy4k scanners)."""
    if not disk_dir:
        return ""
    h = hashlib.blake2b(digest_size=8)
    h.update(f"{family}\0{seg_cut or ''}\0{seg_mark or ''}\0".encode("utf-8", "replace"))
    h.update((tok_json or "").encode("utf-8", "replace"))
    return os.path.join(disk_dir, f".qe_replies_{h.hexdigest()}.bin")


def _arr_to_le_bytes(arr):
    if sys.byteorder == "little" and arr.itemsize == 4:
        return arr.tobytes()
    out = array.array("i", arr)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def _le_bytes_to_arr(buf, off, n):
    end = off + 4 * n
    arr = array.array("i")
    arr.frombytes(buf[off:end])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr, end


def save_reply_ids(path, entries, segmented, max_bytes):
    """Atomically write generated reply token IDs to `path`, bounded by `max_bytes` (keeping MRU entries).
    `entries`: list of (16B key, [array('i'), ...]) if segmented else list of (16B key, array('i')), in LRU->MRU order.
    Returns (n_entries, n_tokens, file_bytes)."""
    if not path or max_bytes <= _REP_HDR.size + 4:
        return 0, 0, 0
    mode = _REP_MODE_REPLIES if segmented else _REP_MODE_GENTURNS
    budget = int(max_bytes) - _REP_HDR.size - 4
    picked = []
    used = 0
    total_toks = 0
    # Walk newest -> oldest (MRU first) so the most recent conversations always survive the size cap.
    for key, val in reversed(entries):
        if not isinstance(key, (bytes, bytearray)) or len(key) != 16:
            continue
        if segmented:
            # Keep newest replies under this prompt key up to uint16 max
            recs = [a for a in val if len(a) > 0][-0xFFFF:]
            if not recs:
                continue
            sz = 16 + 2 + sum(4 + 4 * len(a) for a in recs)
            if used + sz > budget:
                # If a single prompt key has many replies, still fit its newest replies if possible
                if used + 16 + 2 + 4 + 4 * len(recs[-1]) <= budget:
                    fit = []
                    sub = 16 + 2
                    for a in reversed(recs):
                        if used + sub + 4 + 4 * len(a) > budget:
                            break
                        fit.append(a)
                        sub += 4 + 4 * len(a)
                    if fit:
                        fit.reverse()
                        picked.append((bytes(key), fit))
                        used += sub
                        total_toks += sum(len(a) for a in fit)
                if picked:
                    break
                continue
            picked.append((bytes(key), recs))
            used += sz
            total_toks += sum(len(a) for a in recs)
        else:
            if not len(val):
                continue
            sz = 16 + 4 + 4 * len(val)
            if used + sz > budget:
                if picked:
                    break
                continue
            picked.append((bytes(key), val))
            used += sz
            total_toks += len(val)
    picked.reverse()  # restore LRU -> MRU order
    parts = [struct.pack("<I", len(picked))]
    if segmented:
        for key, recs in picked:
            parts.append(key)
            parts.append(struct.pack("<H", len(recs)))
            for a in recs:
                parts.append(struct.pack("<I", len(a)))
                parts.append(_arr_to_le_bytes(a))
    else:
        for key, a in picked:
            parts.append(key)
            parts.append(struct.pack("<I", len(a)))
            parts.append(_arr_to_le_bytes(a))
    payload = b"".join(parts)
    digest = hashlib.blake2b(payload, digest_size=16).digest()
    hdr = _REP_HDR.pack(_REP_MAGIC, mode, len(payload), digest)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.part.{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(hdr)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return len(picked), total_toks, len(hdr) + len(payload)


def load_reply_ids(path, segmented, max_bytes, vocab_size=0):
    """Load and validate generated reply token IDs from `path` (bounded by `max_bytes`, keeping MRU entries).
    Returns (entries_list_lru_to_mru, total_tokens) or ([], 0) if missing. Raises ValueError on corruption."""
    if not path or max_bytes <= _REP_HDR.size + 4 or not os.path.exists(path):
        return [], 0
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < _REP_HDR.size:
        raise ValueError("truncated header")
    magic, mode, plen, digest = _REP_HDR.unpack_from(raw, 0)
    if magic != _REP_MAGIC:
        raise ValueError("bad magic")
    want_mode = _REP_MODE_REPLIES if segmented else _REP_MODE_GENTURNS
    if mode != want_mode:
        raise ValueError(f"mode mismatch ({mode} != {want_mode})")
    if _REP_HDR.size + plen != len(raw) or plen < 4:
        raise ValueError("truncated payload")
    payload = memoryview(raw)[_REP_HDR.size:]
    if hashlib.blake2b(payload, digest_size=16).digest() != digest:
        raise ValueError("checksum mismatch")
    (n_entries,) = struct.unpack_from("<I", payload, 0)
    off = 4
    entries = []
    max_toks = max(1, int(max_bytes) // 4)
    for _ in range(n_entries):
        if off + 16 > plen:
            raise ValueError("truncated key")
        key = bytes(payload[off:off + 16])
        off += 16
        if segmented:
            if off + 2 > plen:
                raise ValueError("truncated reply count")
            (nr,) = struct.unpack_from("<H", payload, off)
            off += 2
            recs = []
            for _ in range(nr):
                if off + 4 > plen:
                    raise ValueError("truncated token count")
                (nt,) = struct.unpack_from("<I", payload, off)
                off += 4
                if nt == 0 or off + 4 * nt > plen:
                    raise ValueError("invalid token slice")
                arr, off = _le_bytes_to_arr(payload, off, nt)
                if vocab_size > 0 and any(t < 0 or t >= vocab_size for t in arr):
                    raise ValueError("token id out of vocab range")
                recs.append(arr)
            if recs:
                entries.append((key, recs))
        else:
            if off + 4 > plen:
                raise ValueError("truncated token count")
            (nt,) = struct.unpack_from("<I", payload, off)
            off += 4
            if nt == 0 or off + 4 * nt > plen:
                raise ValueError("invalid token slice")
            arr, off = _le_bytes_to_arr(payload, off, nt)
            if vocab_size > 0 and any(t < 0 or t >= vocab_size for t in arr):
                raise ValueError("token id out of vocab range")
            entries.append((key, arr))
    if off != plen:
        raise ValueError("trailing bytes in payload")
    # Enforce max_bytes cap on load too (e.g. if user lowered --disk-replies-mb between restarts), keeping MRU tail.
    budget = int(max_bytes) - _REP_HDR.size - 4
    kept = []
    used = 0
    total_toks = 0
    for key, val in reversed(entries):
        if segmented:
            sz = 16 + 2 + sum(4 + 4 * len(a) for a in val)
            nt = sum(len(a) for a in val)
        else:
            sz = 16 + 4 + 4 * len(val)
            nt = len(val)
        if used + sz > budget or total_toks + nt > max_toks:
            if kept:
                break
            continue
        kept.append((key, val))
        used += sz
        total_toks += nt
    kept.reverse()
    return kept, total_toks
