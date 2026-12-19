"""CPU test of OpenAI logit_bias (server/features/logit_bias.py) on the mock engine: parsing and OpenAI's 400s, the arrays the
engine gets, the server default file (--logit-bias-file) and its per-token override, both APIs, streamed and not, a large
map, the next request without one, logprobs; the ban-only engines (27B: qe_ban_tokens), also together with grammar masks;
an engine without any of it ignores the field with one log line. No GPU.

  python tests/test_logit_bias.py             # Flash-Next model directory (tokenizer / template)
  QE_MOCK_MODEL=<dir> python tests/test_logit_bias.py
"""
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the mock test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv

MODEL = os.environ.get("QE_MOCK_MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "Qwen3.8-Flash-Next-QE-INT4"))
TMP = tempfile.mkdtemp(prefix="qe_logitbias_")
os.environ["QE_DIAG_LOG"] = os.path.join(TMP, "diag.log")
os.environ["QE_WARMUP"] = "0"

import numpy as np  # noqa: E402

import app  # noqa: E402
import engine as engine_mod  # noqa: E402
from features import logit_bias as lb  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

V = 248320
MSGS = [{"role": "user", "content": "Sag etwas."}]
REPLY = "Gut.\n</think>\n\nDas Haus 需求 ist alt.<|im_end|>"


def units():
    assert lb.parse(None, V) == {} and lb.parse({}, V) == {}
    assert lb.parse({"0": -100, str(V - 1): 100, "7": 0.5, "8": 0}, V) == {0: -100.0, V - 1: 100.0, 7: 0.5, 8: 0.0}
    bad = [([1], "expected an object, but got an array", "logit_bias", "invalid_type"),
           ("x", "expected an object, but got a string", "logit_bias", "invalid_type"),
           (True, "expected an object, but got a boolean", "logit_bias", "invalid_type"),
           ({"hello": 1}, "Invalid key in 'logit_bias': hello. You should only be submitting non-negative integers.",
            "logit_bias", "invalid_key"),
           ({"-1": 1}, "non-negative integers", "logit_bias", "invalid_key"), ({"1.5": 1}, "non-negative", "logit_bias", "invalid_key"),
           ({"": 1}, "non-negative", "logit_bias", "invalid_key"), ({"\u0663": 1}, "non-negative", "logit_bias", "invalid_key"),
           ({" 5": 1}, "non-negative", "logit_bias", "invalid_key"),
           ({str(V): 1}, f"Invalid key in 'logit_bias': {V}. Maximum value is {V - 1}.", "logit_bias", "invalid_key"),
           ({"9" * 5000: 1}, "Maximum value is", "logit_bias", "invalid_key"),
           ({"5": 101}, "Invalid 'logit_bias[5]': decimal above maximum value. Expected a value <= 100, but got 101 instead.",
            "logit_bias[5]", "decimal_above_max_value"),
           ({"5": -100.5}, "decimal below minimum value. Expected a value >= -100, but got -100.5 instead.", "logit_bias[5]",
            "decimal_below_min_value"),
           ({"5": math.inf}, "above maximum", "logit_bias[5]", "decimal_above_max_value"),
           ({"5": math.nan}, "NaN", "logit_bias[5]", "invalid_type"),
           ({"5": "1"}, "expected a decimal, but got a string", "logit_bias[5]", "invalid_type"),
           ({"5": None}, "got null", "logit_bias[5]", "invalid_type"), ({"5": True}, "got a boolean", "logit_bias[5]", "invalid_type")]
    for obj, want, param, code in bad:
        try:
            lb.parse(obj, V)
            raise AssertionError(f"accepted {str(obj)[:60]}")
        except lb.LogitBiasError as ex:
            assert want in str(ex) and ex.param == param and ex.code == code and len(str(ex)) < 300, (str(ex), ex.param, ex.code)
    b = lb.BiasMap({9: -100.0, 3: 1.5, 4: 0.0})
    assert b.ids.tolist() == [3, 9] and b.vals.tolist() == [1.5, -100.0] and b.banned().tolist() == [9] and len(b) == 2
    assert b.ids.dtype == np.int32 and b.vals.dtype == np.float32
    d = lb.Default()
    assert d.of({}) is None and d.of({5: 0.0}) is None and d.of({5: 1.0}).ids.tolist() == [5] and lb.banner(d, "full", "m") == []
    p = os.path.join(TMP, "def.json")
    with open(p, "w") as f:
        json.dump({"5": -100, "6": 2}, f)
    d = lb.Default(p, V)
    assert d.of({}) is d.bias and d.of({5: 0.0}).ids.tolist() == [6] and d.of({5: 1.0, 7: -100.0}).vals.tolist() == [1.0, 2.0, -100.0]
    assert "has no effect for m" in lb.banner(d, "", "m")[0] and len(lb.banner(d, "ban", "m")) == 2 and len(lb.banner(d, "full", "m")) == 1
    for text in ("{", '{"5": 200}', "[]", f'{{"{V}": 1}}'):
        with open(p, "w") as f:
            f.write(text)
        for path in (p, p + ".missing"):
            try:
                lb.Default(path, V)
                raise AssertionError(text)
            except lb.LogitBiasError as ex:
                assert path in str(ex)
    print(f"  parsing: {len(bad)} of {len(bad)} bad maps refused, limits, default file and override ok")


def build(flags, name):
    so = os.path.join(TMP, name)
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", *flags, "-o", so, os.path.join(HERE, "mock_engine.c")])
    return so


def server(so, reply, tag, *extra):
    log, script = os.path.join(TMP, f"log_{tag}.txt"), os.path.join(TMP, f"script_{tag}.txt")
    args = app.parse_args(["--model", MODEL, "--engine-lib", so, "--metrics-port", "0",
                           "--stats-file", os.path.join(TMP, f"stats_{tag}.json"), *extra])
    tok = args.profile.tokenizer()[0]
    with open(script, "w") as f:
        f.write(",".join(map(str, tok.encode(reply, add_special_tokens=False).ids)) + "\n")
    os.environ["QE_MOCK_SCRIPT"], os.environ["QE_MOCK_LOG"] = script, log
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        gen = app.Generator(args)
    c = TestClient(app.build_app(gen, args))

    def lines(kinds):
        return [ln.split() for ln in open(log) if ln[0] in kinds] if os.path.exists(log) else []

    def chat(**kw):
        return c.post("/v1/chat/completions", json={"model": args.served_name, "messages": MSGS, "temperature": 0, **kw})

    def anth(**kw):
        return c.post("/v1/messages", json={"model": args.served_name, "messages": MSGS, "temperature": 0, "max_tokens": 64, **kw})
    return gen, tok, lines, chat, anth, out.getvalue()


def text(r):
    assert r.status_code == 200, r.text
    return r.json()["choices"][0]["message"]["content"]


def full(so):
    gen, tok, lines, chat, anth, boot = server(so, REPLY, "full")
    han = [t for t in tok.encode(REPLY, add_special_tokens=False).ids if any("\u4e00" <= ch <= "\u9fff" for ch in tok.decode([t]))]
    assert han and gen.engine.bias_mode == "full"
    ban = {str(t): -100 for t in han}
    plain = text(chat())
    assert "需求" in plain and lines("J") == []  # no field: the engine call is never made
    got = text(chat(logit_bias=ban))
    assert "需求" not in got and got == plain.replace("需求", ""), got
    assert lines("J")[-1][1] == str(len(set(han)))
    assert text(chat()) == plain and len(lines("J")) == 1  # the next request: none again
    r = chat(logit_bias=ban, stream=True)
    s = "".join(ch["delta"].get("content") or "" for ln in r.text.split("\n\n") if ln.startswith("data: {")
                for ch in json.loads(ln[6:])["choices"])
    assert "需求" not in s and "Haus" in s, s
    chat(logit_bias={"12": 1.5, "7": -3, "9": 0})
    assert lines("J")[-1] == ["J", "2", "7:-3", "12:1.5"], lines("J")[-1]  # ascending, zeros left out
    n = len(lines("J"))
    assert text(chat(logit_bias={})) == plain and text(chat(logit_bias=None)) == plain and len(lines("J")) == n
    big = {str(t): -100 for t in range(0, 200000, 2) if t not in tok.encode(REPLY, add_special_tokens=False).ids}
    assert text(chat(logit_bias=big)) == plain and lines("J")[-1][1] == str(len(big))
    p = len(lines("P"))
    for m, param in (({str(V): 1}, "logit_bias"), ({"5": 101}, "logit_bias[5]"), ([], "logit_bias"), ({"x": 1}, "logit_bias")):
        r = chat(logit_bias=m)
        e = r.json()["error"]
        assert r.status_code == 400 and e["type"] == "invalid_request_error" and e["param"] == param and e["code"], r.text
    assert len(lines("P")) == p  # (refused before any start)
    os.environ["QE_MOCK_BIAS_REFUSE"] = "1"
    r = chat(logit_bias=ban)
    del os.environ["QE_MOCK_BIAS_REFUSE"]
    assert r.status_code == 500 and "logit_bias" in r.text and text(chat()) == plain  # never served without its bias
    print(f"  engine with qe_logit_bias: bans, values, stream, {len(big)} ids, 400s, refusal, next request clean ok")
    # the server default: every request, both APIs; a request overrides per token
    f = os.path.join(TMP, "han.json")
    with open(f, "w") as fh:
        json.dump(dict(ban, **{"7": 2}), fh)
    gen, tok, lines, chat, anth, boot = server(so, REPLY, "def", "--logit-bias-file", f)
    assert "server default from" in boot, boot
    assert "需求" not in text(chat()) and lines("J")[-1][1] == str(len(set(han)) + 1)
    r = anth().json()
    assert "需求" not in json.dumps(r, ensure_ascii=False) and "Haus" in json.dumps(r, ensure_ascii=False), r
    assert text(chat(logit_bias={t: 0 for t in ban})) == plain and lines("J")[-1] == ["J", "1", "7:2"]
    chat(logit_bias={"7": -5, "8": 1})
    assert lines("J")[-1][1] == str(len(set(han)) + 2)
    bad = os.path.join(TMP, "bad.json")
    with open(bad, "w") as fh:
        fh.write('{"5": 1000}')
    try:
        server(so, REPLY, "bad", "--logit-bias-file", bad)
        raise AssertionError("a bad default file started")
    except engine_mod.EngineRefused as ex:
        assert bad in str(ex) and "maximum" in str(ex)
    from core import replica  # (the workers run in another directory: an absolute path, also from the variable)
    cwd = os.getcwd()
    os.chdir(TMP)
    try:
        for argv, env in ((['--logit-bias-file', 'han.json'], None), ([], 'han.json')):
            if env:
                os.environ['QE_LOGIT_BIAS_FILE'] = env
            a = app.parse_args(['--model', MODEL, '--engine-lib', so, *argv])
            w = replica.worker_argv(argv, 0, '/s', a, 2)
            assert [w[i + 1] for i, x in enumerate(w) if x == '--logit-bias-file'][-1] == os.path.realpath(f), w
    finally:
        os.chdir(cwd)
        os.environ.pop('QE_LOGIT_BIAS_FILE', None)
    print("  server default file: both APIs, per-token override, a bad file refuses the start")


def logprobs(so):
    """a biased logprobs reply never leaves the full rows for the batched top-64 reduction"""
    gen, tok, lines, chat, anth, boot = server(so, REPLY, "lp")
    r = chat(logprobs=True, top_logprobs=2, logit_bias={"7": -100})
    assert r.status_code == 200 and r.json()["choices"][0]["logprobs"]["content"], r.text
    calls = []
    j = types.SimpleNamespace(lp=0, finished=False, grammar=None, tcb=None, tc=None, bias=object(), slot=0,
                              gen=types.SimpleNamespace(engine=types.SimpleNamespace(logits_batched=lambda s: calls.append(s) or True)))
    import core.job as job_mod
    assert job_mod.Job.lpb_switch(j) is False and calls == [] and j.lpb is False
    j.bias = None
    assert job_mod.Job.lpb_switch(j) is True and calls == [0]
    print("  logprobs with a bias: full rows")


class FakeLib:
    """qe_ban_tokens / qe_constrain / masks of a ban-only engine library"""

    def __init__(self):
        self.ban, self.con = [], []
        self.mask = np.full((8, (V + 31) // 32), 0xFFFFFFFF, np.uint32)
        self.sio = np.zeros(32, np.int32)

    def qe_ban_tokens(self, h, slot, arr, n):
        self.ban.append(sorted(arr[i] for i in range(n)))

    def qe_constrain(self, h, slot, on):
        self.con.append(on)

    def qe_vocab(self, h):
        return V

    def qe_release(self, h, slot):
        pass


def ban_mode(so):
    """27B: the -100 entries through qe_ban_tokens, together with the tool ban and the grammar masks"""
    e = engine_mod.Engine.__new__(engine_mod.Engine)
    L = e.lib = FakeLib()
    e.h, e.fns, e._bb, e._active, e._pending = None, {"qe_ban_tokens", "qe_vocab"}, {}, set(), {}
    e._masks, e._sio = {0: L.mask}, {0: L.sio}
    assert e.bias_mode == "ban"
    assert e.set_logit_bias(0, lb.BiasMap({5: -100.0, 6: 3.0, 70: -100.0})) and L.ban[-1] == [5, 70]
    e.ban_tokens(0, [900])
    assert L.ban[-1] == [5, 70, 900]
    e.ban_tokens(0, [])
    assert L.ban[-1] == [5, 70]  # (the tool ban lifted: the bias stays)
    L.mask[1] = 0
    L.mask[1][70 >> 5] = 1 << (70 & 31)  # row 1 allows only a banned token: it stays
    L.sio[16] = 1
    e.constrain(0, True)
    assert L.ban[-1] == [] and L.con == [1]  # constrained: the ban moves into the masks
    allowed = lambda r, t: bool(L.mask[r][t >> 5] >> np.uint32(t & 31) & 1)  # noqa: E731
    assert not allowed(0, 5) and not allowed(0, 70) and allowed(0, 6) and allowed(0, V - 1) and allowed(1, 70)
    assert allowed(2, 5)  # (a row the step does not use)
    e.constrain(0, False)
    assert L.ban[-1] == [5, 70] and L.con == [1, 0]
    e.release(0)
    assert e._bb == {}
    assert e.set_logit_bias(0, lb.BiasMap({6: 3.0})) and e._bb == {}  # (no ban in it: nothing to do)
    # through the server
    gen, tok, lines, chat, anth, boot = server(so, REPLY, "ban")
    im_end = tok.token_to_id("<|im_end|>")
    os.environ["QE_MOCK_MASK"] = str(im_end)
    han = tok.encode("需求", add_special_tokens=False).ids
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = text(chat(logit_bias={**{str(t): -100 for t in tok.encode(REPLY, add_special_tokens=False).ids
                                     if any("\u4e00" <= ch <= "\u9fff" for ch in tok.decode([t]))}, str(han[0]): -100, "7": 2}))
    assert "需求" not in r and r.startswith("Das Haus") and int(lines("B")[0][1]) >= 1, (r, lines("B"))
    assert "'logit_bias values' is not supported" in out.getvalue() and "'logit_bias' is not" not in out.getvalue(), out.getvalue()
    del os.environ["QE_MOCK_MASK"]
    print("  ban-only engine: bans with the tool ban and under grammar masks, other values logged")


def none(so):
    gen, tok, lines, chat, anth, boot = server(so, REPLY, "none")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        a, b, c = text(chat()), text(chat(logit_bias={"5": -100})), chat(logit_bias={"x": 1})
    assert a == b and c.status_code == 200 and out.getvalue().count("'logit_bias' is not supported") == 1, out.getvalue()
    print("  engine without it: ignored, one log line")


if __name__ == "__main__":
    units()
    full(build(["-DMOCK_GRAMMAR", "-DMOCK_BIAS"], "bias.so"))
    logprobs(os.path.join(TMP, "bias.so"))
    ban_mode(build(["-DMOCK_GRAMMAR", "-DMOCK_BAN"], "ban.so"))
    none(build(["-DMOCK_GRAMMAR"], "plain.so"))
    print("logit_bias: all ok")
    sys.stdout.flush()
    os._exit(0)  # (the mock servers' daemon threads)
