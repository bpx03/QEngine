"""Incremental detokenizer (marked tag tokens, never half a character) and OpenAI logprobs entries."""
from content_markers import escape_out, out_marks


# GPT-2 byte-level alphabet of the tokenizers we serve (ByteLevel decoder): token text -> the token's own bytes
_BYTES = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_BYTE_OF = {chr(b): b for b in _BYTES}
_BYTE_OF.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in _BYTES)})


class LpText(str):
    """Reply text that carries the logprobs entries (attribute lp) of its tokens to the HTTP side."""


def token_bytes(tok, t):
    """The UTF-8 bytes of one token (a token may hold part of a character)."""
    s = tok.id_to_token(int(t)) or ""
    return bytes(_BYTE_OF[c] for c in s) if all(c in _BYTE_OF for c in s) else s.encode()


def logprob_entry(tok, logits, t, top):
    """OpenAI logprobs entry of token t: raw logits of the target model through log-softmax over the whole vocabulary,
    before temperature, top-p / top-k / min-p and penalties. -9999.0 (OpenAI's value): a token the head does not reach."""
    import numpy as np
    x = logits.astype(np.float64)
    bad = ~np.isfinite(x)
    if bad.any():  # (the 27B has no guard on the head's input) never NaN in the JSON: those tokens count as unreachable
        print(f"WARNING logprobs: {int(bad.sum())} non-finite logits at token {t}", flush=True)
        x[bad] = -np.inf
    m = x.max()
    lp = x - (m + np.log(np.exp(x - m).sum())) if np.isfinite(m) else np.full_like(x, -np.inf)

    def one(i):
        b = token_bytes(tok, i)
        return {"token": b.decode("utf-8", "replace"), "logprob": max(float(lp[i]), -9999.0), "bytes": list(b)}

    tops = []
    if top > 0:
        ids = np.argpartition(-x, top - 1)[:top]
        tops = [one(i) for i in ids[np.argsort(-x[ids], kind="stable")]]
    return dict(one(t), top_logprobs=tops)


def logprob_entry_top(tok, top_rows, t, top):
    """[q4-logprobs-batch] logprob_entry from a batched step's device reduction of the same raw logits: the merged top
    candidates (ids, vals, descending) and lse = log sum exp over the whole vocabulary (logprob = value - lse, as the
    log-softmax above). The emitted token is always among them (greedy and sampled rows pick from the top 64)."""
    import numpy as np
    ids, vals, lse = top_rows

    def one(i, v):
        b = token_bytes(tok, i)
        return {"token": b.decode("utf-8", "replace"), "logprob": max(float(float(v) - lse), -9999.0), "bytes": list(b)}

    hit = np.nonzero(ids == t)[0] if len(ids) else []
    if len(hit):
        e = one(int(t), vals[hit[0]])
    else:  # (not expected: a token outside the 64 best of every card)
        print(f"WARNING logprobs: token {t} not among the step's top candidates: logprob -9999", flush=True)
        e = one(int(t), -np.inf)
    e["top_logprobs"] = [one(int(ids[i]), vals[i]) for i in range(min(top, len(ids)))] if top > 0 else []
    return e


class Detok:
    """Incremental detokenization that never emits half of a multi-byte character. marks: {token id:
    text} for the reply parser's tags (server/content_markers.py): those tokens come out with their `<`
    replaced by OUT_MARK (same length), so a tag written as plain text is never taken for the token
    (default: the tokenizer's tag tokens; {} = plain decode)."""

    def __init__(self, tok, marks=None):
        self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0
        self.marks = out_marks(tok) if marks is None else marks

    def _dec(self, ids):
        mk = self.marks
        if not mk:  # (marks off: still escaped, parse_tool_calls keys on OUT_MARK, review L10)
            return escape_out(self.tok.decode(ids, skip_special_tokens=False))
        if not any(t in mk for t in ids):  # (a U+FDD1 the model wrote: escaped, only the tag tokens are marked, L5)
            return escape_out(self.tok.decode(ids, skip_special_tokens=False))
        out, run = [], []
        for t in ids:
            if t in mk:
                if run:
                    out.append(escape_out(self.tok.decode(run, skip_special_tokens=False)))
                    run = []
                out.append(mk[t])
            else:
                run.append(t)
        if run:
            out.append(escape_out(self.tok.decode(run, skip_special_tokens=False)))
        return "".join(out)

    def push(self, ids):
        self.ids += ids
        prev = self._dec(self.ids[self.prefix:self.read])
        cur = self._dec(self.ids[self.prefix:])
        if cur.endswith("�"):
            return ""
        out = cur[len(prev):]
        self.prefix, self.read = max(0, len(self.ids) - 6), len(self.ids)
        return out

    def flush(self):
        """The end of the reply: what push still holds back for a character that will not complete now, without that
        partial character (a step can end anywhere, so complete text may sit in front of it)."""
        prev = self._dec(self.ids[self.prefix:self.read])
        cur = self._dec(self.ids[self.prefix:]).rstrip("�")
        self.prefix, self.read = max(0, len(self.ids) - 6), len(self.ids)
        return cur[len(prev):]
