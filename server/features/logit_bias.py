"""OpenAI `logit_bias`: a map token id -> bias (-100 .. 100) added to the model's logits for every token the reply
generates, reasoning included. -100 bans the token, 100 in effect forces it.

The request's map is checked on the HTTP thread (parse: OpenAI's 400s) and becomes two sorted arrays once per request; the
engine turns them into a dense per-card table at the start of the reply (qe_logit_bias), so a step costs the same for one
id and for a whole script. `--logit-bias-file` / QE_LOGIT_BIAS_FILE: a server-wide default in the same form; a request's
map overrides it token by token (0 lifts a default).

What wins over a bias: grammar masks (response_format, a forced tool call header) and forced tokens (the thinking budget's
close). A banned end token or </think> stays banned: the reply then ends at max_tokens or the context, the reasoning at its
budget. Engines: Engine.bias_mode ("full": Qwen4 / Flash-Next; "ban": the 27B takes the -100 entries; "": none)."""
import json
import math

import numpy as np

BAN = -100.0
LIMIT = 100


class LogitBiasError(ValueError):
    """A bad logit_bias (HTTP 400, or the start of the server for a bad default file). code: OpenAI's error code."""

    def __init__(self, msg, param="logit_bias", code=None):
        super().__init__(msg)
        self.param, self.code = param, code


def _kind(v):
    return ("null" if v is None else "a boolean" if isinstance(v, bool) else "an integer" if isinstance(v, int) else
            "a decimal" if isinstance(v, float) else "a string" if isinstance(v, str) else
            "an array" if isinstance(v, list) else "an object")


def parse(obj, vocab):
    """{token id: bias} of a logit_bias object (None: {}), LogitBiasError for anything OpenAI refuses. vocab: ids below it."""
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise LogitBiasError(f"Invalid type for 'logit_bias': expected an object, but got {_kind(obj)} instead.",
                             code="invalid_type")
    out = {}
    for k, v in obj.items():
        if not (isinstance(k, str) and k.isascii() and k.isdigit()):
            raise LogitBiasError(f"Invalid key in 'logit_bias': {str(k)[:64]}. You should only be submitting "
                                 "non-negative integers.", code="invalid_key")
        # (the length first: int() of a very long digit string is slow or refused)
        t = int(k) if len(k) <= 12 else vocab
        if t >= vocab:
            raise LogitBiasError(f"Invalid key in 'logit_bias': {k[:64]}. Maximum value is {vocab - 1}.", code="invalid_key")
        if type(v) in (int, float) and -LIMIT <= v <= LIMIT:
            out[t] = float(v)
            continue
        name = f"logit_bias[{t}]"
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise LogitBiasError(f"Invalid type for '{name}': expected a decimal, but got {_kind(v)} instead.", name,
                                 "invalid_type")
        if isinstance(v, float) and math.isnan(v):
            raise LogitBiasError(f"Invalid type for '{name}': expected a decimal, but got NaN instead.", name, "invalid_type")
        if v < -LIMIT:
            raise LogitBiasError(f"Invalid '{name}': decimal below minimum value. Expected a value >= {-LIMIT}, but got "
                                 f"{str(v)[:32]} instead.", name, "decimal_below_min_value")
        else:
            raise LogitBiasError(f"Invalid '{name}': decimal above maximum value. Expected a value <= {LIMIT}, but got "
                                 f"{str(v)[:32]} instead.", name, "decimal_above_max_value")
    return out


class BiasMap:
    """The bias of one reply as the engine takes it: ids (int32, ascending) and vals (float32), no zeros."""

    def __init__(self, d):
        self.ids = np.array(sorted(t for t, v in d.items() if v), np.int32)
        self.vals = np.array([d[int(t)] for t in self.ids], np.float32)

    def __len__(self):
        return len(self.ids)

    def banned(self):
        """The ids at -100 (an engine that can only ban)."""
        return self.ids[self.vals <= BAN]


class Default:
    """The server-wide map (empty without a file) and how a request's map goes on top of it."""

    def __init__(self, path=None, vocab=0):
        self.path, self.map = path or None, {}
        if self.path:
            try:
                with open(self.path, encoding="utf-8") as f:
                    self.map = parse(json.load(f), vocab)
            except (OSError, ValueError) as ex:  # (LogitBiasError and a JSON error are ValueErrors)
                raise LogitBiasError(f"--logit-bias-file / QE_LOGIT_BIAS_FILE {self.path}: {ex}") from None
        self.bias = BiasMap(self.map) if self.map else None  # (one object, sent with every reply)

    def of(self, req):
        """The BiasMap of a request with the parsed map `req` (None: nothing to apply)."""
        if not req:
            return self.bias
        b = BiasMap({**self.map, **req})
        return b if len(b) else None


def of_request(default, obj, vocab):
    """The BiasMap of a request's logit_bias field on top of the server default (None: nothing to apply)."""
    return default.of(parse(obj, vocab))


def banner(default, mode, name):
    """Start-up lines of a server default ([] without one)."""
    b = default.bias
    if b is None:
        return []
    n, k = len(b), len(b.banned())
    if not mode:
        return [f"[settings] --logit-bias-file {default.path} has no effect for {name} (logit_bias is not supported)"]
    ln = [f"logit_bias: server default from {default.path}: {n} tokens, {k} of them banned (-100); a request's map "
          "overrides it per token"]
    if mode == "ban" and k < n:
        ln.append(f"[settings] --logit-bias-file: {n - k} of {n} values have no effect for {name} (only -100 = ban is applied)")
    return ln
