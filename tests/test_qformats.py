"""CPU unit tests of tools/qformats (the quantization-format layer) on synthetic tensors: no GPU, no checkpoint, a few
seconds. python3 tests/test_qformats.py (numpy; the save_file byte-layout case also runs safetensors.torch when torch
and safetensors are installed)."""
import base64
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from qformats import families, sources, st, targets  # noqa: E402
from qformats.sources import Refused  # noqa: E402

RNG = np.random.default_rng(0)
FAILS, SKIPS, PASSES = [], [], []
# QE_REQUIRE=peft (or QE_REQUIRE_PEFT=1): a case skipped for lack of torch / peft fails instead (byo_r3_review M7)
REQUIRE = set(filter(None, os.environ.get("QE_REQUIRE", "").split(","))) | (
    {"peft"} if os.environ.get("QE_REQUIRE_PEFT") == "1" else set())


class Skip(Exception):
    """a case that cannot run here (missing optional package): counted and printed as SKIP, never as a pass"""

    def __init__(self, reason, need):
        super().__init__(reason)
        self.need = need


def case(fn):
    try:
        fn()
        PASSES.append(fn.__name__)
        print(f"ok   {fn.__name__}")
    except Skip as ex:
        if ex.need in REQUIRE:
            FAILS.append(fn.__name__)
            print(f"FAIL {fn.__name__}: required ({ex.need}) but skipped: {ex}")
        else:
            SKIPS.append(f"{fn.__name__} ({ex})")
            print(f"SKIP {fn.__name__}: {ex}")
    except Exception as ex:  # noqa: BLE001
        FAILS.append(fn.__name__)
        print(f"FAIL {fn.__name__}: {type(ex).__name__}: {ex}")
    return fn


def refused(fn, needle):
    try:
        fn()
    except Refused as ex:
        assert needle.lower() in str(ex).lower(), f"refusal without {needle!r}: {ex}"
        return
    raise AssertionError(f"not refused ({needle})")


# ---------------------------------------------------------------- synthetic packs
def gptq_tensors(N, K, g=128, zero=8, scale_dtype=np.float16, neg=True, rng=None):
    """auto_gptq v1 tensors of codes q in [-8, 7]: (tensors, q [N, K], scales [K/g, N] as float32)"""
    RNG_ = rng if rng is not None else RNG
    q = RNG_.integers(-8, 8, size=(N, K), dtype=np.int64)
    u = (q + zero) & 15
    ut = u.T.reshape(K // 8, 8, N)  # [K/8, 8, N]: nibble j of word r = k 8r + j
    qw = np.zeros((K // 8, N), dtype=np.uint32)
    for j in range(8):
        qw |= (ut[:, j, :].astype(np.uint32) << np.uint32(4 * j))
    zs = np.full((K // g, N), zero - 1, dtype=np.uint32)  # v1: stored zero - 1
    qz = np.zeros((K // g, N // 8), dtype=np.uint32)
    for j in range(8):
        qz |= zs[:, j::8] << np.uint32(4 * j)
    s = (RNG_.random((K // g, N)) * 0.01 + 0.001) * (np.where(RNG_.random((K // g, N)) < 0.5, -1, 1) if neg else 1)
    s = s.astype(scale_dtype)
    return {"qweight": qw.view(np.int32), "qzeros": qz.view(np.int32), "scales": s}, q, s.astype(np.float32)


def ct_tensors(N, K, bits=4, g=128, neg=False):
    lim = (1 << (bits - 1))
    q = RNG.integers(-lim + (bits == 8), lim, size=(N, K), dtype=np.int64)
    u = (q + lim).astype(np.uint8)
    packed = sources.pack_rows(u, bits)
    s = (RNG.random((N, K // g)) * 0.01 + 0.001) * (np.where(RNG.random((N, K // g)) < 0.5, -1, 1) if neg else 1)
    sb = st.f32_to_bf16(s.astype(np.float32))
    return {"weight_packed": packed, "weight_scale": (sb, "BF16"), "weight_shape": np.array([N, K], dtype=np.int64)}, q, sb


def write_src(d, tensors, cfg=None, fn="model.safetensors", qcfg=None):
    os.makedirs(d, exist_ok=True)
    st.save_file(tensors, os.path.join(d, fn))
    if cfg is not None:
        c = dict(cfg)
        if qcfg is not None:
            c["quantization_config"] = qcfg
        json.dump(c, open(os.path.join(d, "config.json"), "w"))


GPTQ_CFG = {"quant_method": "auto-round", "packing_format": "auto_round:auto_gptq", "bits": 4, "group_size": 128,
            "sym": True}
CT_CFG = {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {"group_0": {
    "targets": ["Linear"], "format": "pack-quantized", "weights": {"num_bits": 4, "type": "int", "symmetric": True,
                                                                    "strategy": "group", "group_size": 128}}},
    "ignore": ["lm_head"]}


# ---------------------------------------------------------------- st
@case
def save_file_matches_library():
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError:
        print("     (torch / safetensors not installed: layout checked against the recorded rule only)")
        return
    ts = {"b.i64": torch.arange(3), "a.f32": torch.ones(2, 3), "z.bf16": torch.ones(4, dtype=torch.bfloat16),
          "c.f16": torch.ones(5, dtype=torch.float16), "d.i32": torch.zeros(2, 2, dtype=torch.int32),
          "e.i8": torch.zeros(3, dtype=torch.int8), "f.u8": torch.zeros(7, dtype=torch.uint8),
          "g.f64": torch.zeros(1, dtype=torch.float64), "h.bool": torch.zeros(2, dtype=torch.bool),
          "scalar": torch.tensor(1.5), "é": torch.zeros(1)}
    with tempfile.TemporaryDirectory() as td:
        save_file(ts, os.path.join(td, "a"))
        npd = {}
        for k, v in ts.items():
            npd[k] = (v.view(torch.int16).numpy().view(np.uint16), "BF16") if v.dtype == torch.bfloat16 else v.numpy()
        st.save_file(npd, os.path.join(td, "b"))
        assert open(os.path.join(td, "a"), "rb").read() == open(os.path.join(td, "b"), "rb").read()


@case
def reader_rejects_bad_offsets():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.safetensors")
        st.save_file({"a": np.zeros(4, dtype=np.float32)}, p)
        b = bytearray(open(p, "rb").read())
        h = b[8:8 + int.from_bytes(b[:8], "little")].decode().replace("[0,16]", "[0,64]")
        open(p, "wb").write(len(h).to_bytes(8, "little") + h.encode() + b[8 + len(h):])
        try:
            st.Source(p)
        except st.FormatError:
            return
        raise AssertionError("bad offsets accepted")


@case
def bf16_round_nearest_even():
    x = np.array([1.0, 1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, -2.5, 3.0e38, 1e-40], dtype=np.float32)
    b = st.f32_to_bf16(x)
    back = st.bf16_to_f32(b)
    assert back[0] == 1.0 and back[1] == 1.0 and back[2] == 1.0 + 2 ** -6 and back[3] == -2.5, back


# ---------------------------------------------------------------- readers
@case
def gptq_v1_exact_with_negative_scales():
    with tempfile.TemporaryDirectory() as td:
        t, q, s = gptq_tensors(64, 256)
        write_src(td, {"m." + k: v for k, v in t.items()})
        S = st.Source(td)
        ql = sources.read_gptq_v1(S, "m")
        assert ql.N == 64 and ql.K == 256 and ql.group == 128 and ql.scale_dtype == "F16"
        assert np.array_equal(ql.words(), t["qweight"].T)
        assert sources.exact_check(ql)[0]
        ref = q.astype(np.float32) * np.repeat(s.T, 128, axis=1)
        assert np.array_equal(ql.dequant(), ref)
        out, rep = targets.qengine_int4(ql, "BF16")
        assert rep["scale_rel_max"] <= 2 ** -8 and (st.bf16_to_f32(out[".weight_scale"][0]) < 0).any()
        ok, det = targets.verify_linear(ql, out, "BF16")
        assert ok, det
        out16, rep16 = targets.qengine_int4(ql, "F16")
        assert rep16["scale_rel_max"] == 0 and targets.verify_linear(ql, out16, "F16") == (True, "bit-exact")


@case
def gptq_refusals():
    with tempfile.TemporaryDirectory() as td:
        t, _, _ = gptq_tensors(64, 256)
        asym = dict(t, qzeros=(t["qzeros"].view(np.uint32) ^ np.uint32(1)).view(np.int32))
        v2 = dict(t, qzeros=np.full_like(t["qzeros"], np.uint32(0x88888888).view(np.int32)))
        perm = RNG.permutation(256).astype(np.int32)
        t64, _, _ = gptq_tensors(64, 256, g=64)
        awq = {"qweight": np.zeros((256, 8), np.int32), "qzeros": np.zeros((2, 8), np.int32),
               "scales": np.zeros((2, 64), np.float16)}
        write_src(td, {**{"a." + k: v for k, v in asym.items()}, **{"b." + k: v for k, v in v2.items()},
                       **{"c." + k: v for k, v in t.items()}, "c.g_idx": perm // 128 if False else perm % 2,
                       **{"d." + k: v for k, v in t64.items()}, **{"e." + k: v for k, v in awq.items()},
                       **{"f." + k: v for k, v in t.items()}, "f.g_idx": (np.arange(256) // 128).astype(np.int32)})
        S = st.Source(td)
        refused(lambda: sources.read_gptq_v1(S, "a"), "asymmetric")
        refused(lambda: sources.read_gptq_v1(S, "b"), "v2")
        refused(lambda: sources.read_gptq_v1(S, "c"), "act-order")
        refused(lambda: sources.read_gptq_v1(S, "d"), "group size 64")
        refused(lambda: sources.read_gptq_v1(S, "e"), "AWQ")
        assert sources.read_gptq_v1(S, "f").group == 128  # static groups: g_idx = k // 128 is accepted
        # the dequant-only mode (convert_flash_next.py's dense path) takes asymmetric zeros and group 64
        d = sources.read_gptq_v1(S, "d", None, dequant_only=True)
        assert d.group == 64 and d.source_dequant().shape == (64, 256)


@case
def dequant_only_matches_old_formula():
    # the formula tools/convert_flash_next.py used before the layer (torch), here in numpy int64 / float32
    t, _, _ = gptq_tensors(32, 512, g=64, zero=5)
    with tempfile.TemporaryDirectory() as td:
        write_src(td, {"m." + k: v for k, v in t.items()})
        got = sources.read_gptq_v1(st.Source(td), "m", None, dequant_only=True).source_dequant()
    qw, qz, sc = t["qweight"], t["qzeros"], t["scales"]
    Kp, N = qw.shape
    gs = Kp * 8 // sc.shape[0]
    q = qw.astype(np.int64) & 0xFFFFFFFF
    sh = np.arange(8, dtype=np.int64) * 4
    u = ((q[:, None, :] >> sh[None, :, None]) & 15).reshape(Kp * 8, N)
    z = qz.astype(np.int64) & 0xFFFFFFFF
    zu = ((z[:, :, None] >> sh) & 15).reshape(z.shape[0], z.shape[1] * 8) + 1
    old = ((u - np.repeat(zu, gs, axis=0)).astype(np.float32) * np.repeat(sc.astype(np.float32), gs, axis=0)).T
    assert np.array_equal(got.view(np.uint32), np.ascontiguousarray(old).view(np.uint32))


@case
def ct_pack_int4_int8_single_and_sharded():
    with tempfile.TemporaryDirectory() as td:
        t4, q4, s4 = ct_tensors(32, 256, 4, neg=True)
        t8, q8, s8 = ct_tensors(32, 256, 8)
        a = {"x." + k: v for k, v in t4.items()}
        b = {"y." + k: v for k, v in t8.items()}
        write_src(td, a, fn="model-00001-of-00002.safetensors")
        write_src(td, b, fn="model-00002-of-00002.safetensors")
        json.dump({"weight_map": {**{k: "model-00001-of-00002.safetensors" for k in a},
                                  **{k: "model-00002-of-00002.safetensors" for k in b}}},
                  open(os.path.join(td, "model.safetensors.index.json"), "w"))
        S = st.Source(td)
        x, y = sources.read_ct_pack(S, "x"), sources.read_ct_pack(S, "y")
        assert (x.bits, y.bits) == (4, 8) and sources.exact_check(x)[0] and sources.exact_check(y)[0]
        assert np.array_equal(x.dequant(), q4.astype(np.float32) * np.repeat(st.bf16_to_f32(s4), 128, axis=1))
        for ql, fn in ((x, targets.qengine_int4), (y, targets.qengine_int8)):
            out, rep = fn(ql)
            assert rep["scale_rel_max"] == 0 and targets.verify_linear(ql, out, "BF16") == (True, "bit-exact")


@case
def ct_refusals():
    with tempfile.TemporaryDirectory() as td:
        t, _, _ = ct_tensors(32, 256)
        g32 = {"weight_packed": t["weight_packed"], "weight_scale": np.zeros((32, 8), np.float16)}
        write_src(td, {**{"a." + k: v for k, v in t.items()}, "a.weight_zero_point": np.zeros((32, 2), np.int32),
                       "b.weight_packed": np.zeros((32, 128), np.uint8), "b.weight_scale": np.zeros((32, 16), np.uint8),
                       **{"c." + k: v for k, v in g32.items()},
                       **{"d." + k: v for k, v in t.items()}, "d.weight_g_idx": RNG.permutation(256).astype(np.int32),
                       **{"e." + k: v for k, v in t.items()}, "e.weight_scale_2": np.ones(1, np.float32)})
        S = st.Source(td)
        refused(lambda: sources.read_ct_pack(S, "a"), "asymmetric")
        refused(lambda: sources.read_ct_pack(S, "b"), "NVFP4")
        refused(lambda: sources.read_ct_pack(S, "c", {"bits": 4}), "group size 32")
        refused(lambda: sources.read_ct_pack(S, "d"), "act-order")
        refused(lambda: sources.read_ct_pack(S, "e"), "ModelOpt")


@case
def method_refusals():
    ok = {"gptq_v1": [GPTQ_CFG, {"quant_method": "gptq", "checkpoint_format": "gptq", "bits": 4}],
          "ct_pack": [CT_CFG]}
    for kind, cs in ok.items():
        for c in cs:
            assert sources.method_of(c)[0] == kind, c
    bad = [({"quant_method": "awq"}, "AWQ"), ({"quant_method": "gptq", "checkpoint_format": "gptq_v2"}, "v2"),
           ({"quant_method": "compressed-tensors", "format": "float-quantized"}, "FP8"),
           ({"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}, "NVFP4"),
           ({"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}, "MXFP"),
           ({"quant_method": "modelopt"}, "ModelOpt"), ({"quant_method": "mxfp4"}, "MXFP"),
           ({"quant_method": "auto-round", "packing_format": "auto_round:auto_awq"}, "AWQ"),
           ({"quant_method": "auto-round", "packing_format": "auto_round:auto_gptq", "data_type": "nv_fp"}, "NVFP4"),
           ({"quant_method": "bitsandbytes"}, "bitsandbytes")]
    for c, needle in bad:
        refused(lambda c=c: sources.method_of(c), needle)


@case
def resolver_rules():
    q = dict(GPTQ_CFG, block_name_to_quantize="model.language_model.layers,mtp.layers",
             extra_config={".*in_proj_a.*": {"bits": 16}, "layers.3.mlp.down_proj": {"bits": 8},
                           "model.language_model.layers.5.mlp.up_proj": {"bits": 2}})
    R = sources.Resolver(q, "gptq_v1")
    assert R.module("model.language_model.layers.0.linear_attn.in_proj_a")["bits"] == 16
    assert R.module("model.language_model.layers.3.mlp.down_proj")["bits"] == 8
    assert R.module("model.language_model.layers.5.mlp.up_proj")["bits"] == 2
    assert R.module("model.language_model.layers.5.mlp.gate_proj")["bits"] == 4
    assert R.module("lm_head")["bits"] == 16
    C = sources.Resolver(dict(CT_CFG, ignore=["lm_head", "re:.*in_proj_b$"]), "ct_pack")
    assert C.module("lm_head")["bits"] == 16 and C.module("x.linear_attn.in_proj_b")["bits"] == 16
    assert C.module("x.mlp.up_proj")["bits"] == 4


# ---------------------------------------------------------------- 27B adapter (tiny config with the engine's rules)
TINY = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "text_config": {
    "model_type": "qwen3_5_text", "hidden_size": 256, "intermediate_size": 256, "vocab_size": 256, "num_hidden_layers": 2,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256, "linear_num_key_heads": 1,
    "linear_num_value_heads": 2, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
    "layer_types": ["linear_attention", "full_attention"], "attn_output_gate": True, "rms_norm_eps": 1e-6,
    "eos_token_id": 1, "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25}}}
SHAPES = {"linear_attn.in_proj_qkv": (512, 256), "linear_attn.in_proj_z": (256, 256), "linear_attn.out_proj": (256, 256),
          "self_attn.q_proj": (1024, 256), "self_attn.k_proj": (256, 256), "self_attn.v_proj": (256, 256),
          "self_attn.o_proj": (256, 512), "mlp.gate_proj": (256, 256), "mlp.up_proj": (256, 256),
          "mlp.down_proj": (256, 256)}


def tiny_src(d, skip16=None, mtp_q=True, rng=None):
    P = "model.language_model."
    ts = {"lm_head.weight": (np.zeros((256, 256), np.uint16), "BF16"),
          P + "embed_tokens.weight": (np.zeros((256, 256), np.uint16), "BF16"),
          P + "norm.weight": np.ones(256, np.float32)}  # F32 on purpose: converted to bf16 and logged
    for L, kind in enumerate(TINY["text_config"]["layer_types"]):
        for m, (N, K) in SHAPES.items():
            if (m.startswith("self_attn") and kind != "full_attention") or (m.startswith("linear_attn") and kind == "full_attention"):
                continue
            name = f"{P}layers.{L}.{m}"
            if name == skip16:
                ts[name + ".weight"] = (np.zeros((N, K), np.uint16), "BF16")
                continue
            t, _, _ = gptq_tensors(N, K, rng=rng)
            ts.update({f"{name}.{k}": v for k, v in t.items()})
        ts[f"{P}layers.{L}.input_layernorm.weight"] = (np.zeros(256, np.uint16), "BF16")
    if mtp_q:  # a quantized MTP layer: dequantized to bf16 into model_mtp.safetensors
        t, _, _ = gptq_tensors(256, 256, rng=rng)
        ts.update({f"mtp.layers.0.mlp.down_proj.{k}": v for k, v in t.items()})
        ts["mtp.fc.weight"] = (np.zeros((256, 512), np.uint16), "BF16")
    write_src(d, ts, TINY, qcfg=GPTQ_CFG)


@case
def import_27b_tiny():
    with tempfile.TemporaryDirectory() as td:
        src, out, ref = (os.path.join(td, x) for x in ("src", "out", "ref"))
        tiny_src(src)
        os.makedirs(ref)
        json.dump(TINY, open(os.path.join(ref, "config.json"), "w"))
        st.save_file({"mtp.layers.0.mlp.down_proj.weight": (np.zeros((256, 256), np.uint16), "BF16"),
                      "mtp.fc.weight": (np.zeros((256, 512), np.uint16), "BF16")},
                     os.path.join(ref, "model_mtp_ft.safetensors"))
        np.arange(256, dtype=np.int32)[::-1].copy().tofile(os.path.join(ref, "token_rank.bin"))
        st.save_file({"model.language_model.layers.1.self_attn.k_scale": (st.f32_to_bf16(np.ones(1, np.float32)), "BF16"),
                      "model.language_model.layers.1.self_attn.v_scale": (st.f32_to_bf16(np.ones(1, np.float32)), "BF16")},
                     os.path.join(ref, "model.safetensors"))
        rec = families.import_27b(src, out, kv_from=ref, extras_from=ref, verify=-1)
        O = st.Source(os.path.join(out, "model.safetensors"))
        assert O.dtype("model.language_model.layers.0.mlp.gate_proj.weight_packed") == "I32"
        assert O.dtype("model.language_model.layers.0.mlp.gate_proj.weight_scale") == "BF16"
        assert O.dtype("model.language_model.norm.weight") == "BF16"
        assert "model.language_model.layers.1.self_attn.k_scale" in O
        assert len(rec["verified"]) == 13 and all(v["target_readback"].startswith("codes exact") for v in rec["verified"])
        # [import-mtp-packed] the quantized MTP down_proj (4-bit sym g128) stays packed: codes as stored, BF16 scales
        assert rec["dequantized_to_bf16"] == {} and list(rec["mtp_packed"]) == ["mtp.layers.0.mlp.down_proj"]
        assert rec["mtp_packed"]["mtp.layers.0.mlp.down_proj"]["target_readback"].startswith("codes exact")
        assert "model.language_model.norm.weight" in rec["dtype_converted_to_bf16"]
        # (the fine-tuned head is compared by the logical name / shape: it still fits)
        assert rec["extras"]["mtp_ft"].startswith("used") and rec["extras"]["token_rank"].startswith("used")
        assert rec["extras"]["lsa_map"].startswith("not compatible")
        M = st.Source(os.path.join(out, "model_mtp.safetensors"))
        assert "mtp.layers.0.mlp.down_proj.weight" not in M
        assert M.dtype("mtp.layers.0.mlp.down_proj.weight_packed") == "I32"
        assert M.shape("mtp.layers.0.mlp.down_proj.weight_packed") == (256, 32)
        assert M.dtype("mtp.layers.0.mlp.down_proj.weight_scale") == "BF16"
        assert [int(x) for x in M.get("mtp.layers.0.mlp.down_proj.weight_shape")] == [256, 256]
        assert M.dtype("mtp.fc.weight") == "BF16"
        cfg = json.load(open(os.path.join(out, "config.json")))
        assert cfg["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] == 4
        res = families.check_27b(out, src, -1)
        assert len(res) == 14 and all(r[1] for r in res) and res[-1][0] == "mtp.layers.0.mlp.down_proj"


@case
def import_27b_ct_end_to_end_and_out_rules():
    P = "model.language_model."
    with tempfile.TemporaryDirectory() as td:
        src, out = os.path.join(td, "src"), os.path.join(td, "out")
        ts = {"lm_head.weight": (np.zeros((256, 256), np.uint16), "BF16"),
              P + "embed_tokens.weight": (np.zeros((256, 256), np.uint16), "BF16"),
              P + "layers.0.linear_attn.A_log": np.zeros(2, np.float32)}  # F32 the engine reads as F32: kept
        for L, kind in enumerate(TINY["text_config"]["layer_types"]):
            for m, (N, K) in SHAPES.items():
                if (m.startswith("self_attn") and kind != "full_attention") or (m.startswith("linear_attn") and kind == "full_attention"):
                    continue
                t, _, _ = ct_tensors(N, K, neg=True)
                ts.update({f"{P}layers.{L}.{m}.{k}": v for k, v in t.items()})
        write_src(src, ts, TINY, qcfg=CT_CFG)
        rec = families.import_27b(src, out, verify=-1)
        assert all(v["target_readback"] == "bit-exact" for v in rec["verified"]) and len(rec["verified"]) == 13
        O = st.Source(os.path.join(out, "model.safetensors"))
        assert O.dtype(P + "layers.0.linear_attn.A_log") == "F32"
        for n in O.where:  # safetensors order: every tensor aligned to its element size
            assert O.info[n]["data_offsets"][0] % st.ESIZE[O.dtype(n)] == 0, n
        assert rec["use_release_assets"] == {"mtp_ft": False, "token_rank": False}
        refused(lambda: families.import_27b(src, out), "not empty")
        families.import_27b(src, out, force=True)


@case
def reader_rejects_hostile_headers():
    def hdr(h):
        b = json.dumps(h).encode()
        return len(b).to_bytes(8, "little") + b
    with tempfile.TemporaryDirectory() as td:
        cases = {"overflow": {"a": {"dtype": "U8", "shape": [2 ** 32, 2 ** 32], "data_offsets": [0, 0]}},
                 "bool": {"a": {"dtype": "U8", "shape": [True], "data_offsets": [0, 1]}},
                 "overlap": {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                             "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}},
                 "dtype": {"a": {"dtype": "F4", "shape": [2], "data_offsets": [0, 1]}}}
        for k, h in cases.items():
            p = os.path.join(td, k + ".safetensors")
            open(p, "wb").write(hdr(h) + b"\0" * 8)
            try:
                st.Source(p)
            except st.FormatError:
                continue
            raise AssertionError(f"{k} accepted")
        d = os.path.join(td, "ix")
        os.makedirs(d)
        json.dump({"weight_map": {"x": ".."}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
        try:
            st.Source(d)
        except st.FormatError:
            pass
        else:
            raise AssertionError("index '..' accepted")


@case
def dequant_only_refuses_v2_zeros():
    t, _, _ = gptq_tensors(32, 256)
    t = dict(t, qzeros=np.full_like(t["qzeros"], np.uint32(0x88888888).view(np.int32)))
    with tempfile.TemporaryDirectory() as td:
        write_src(td, {"m." + k: v for k, v in t.items()})
        refused(lambda: sources.read_gptq_v1(st.Source(td), "m", None, dequant_only=True), "v2")


@case
def import_27b_refuses_16bit_module():
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        tiny_src(src, skip16="model.language_model.layers.0.mlp.up_proj")
        refused(lambda: families.plan_27b(src), "model.language_model.layers.0.mlp.up_proj (BF16)")


@case
def import_27b_refuses_moe_config():
    with tempfile.TemporaryDirectory() as td:
        c = json.loads(json.dumps(TINY))
        c["text_config"]["num_experts"] = 8
        c["text_config"]["model_type"] = "qwen3_5_moe_text"
        write_src(td, {"x": np.zeros(1, np.float32)}, c, qcfg=GPTQ_CFG)
        refused(lambda: families.plan_27b(td), "MoE")


@case
def flash_next_adapter_refuses_16bit_expert():
    with tempfile.TemporaryDirectory() as td:
        F = families.QwenFlashNext()
        t, _, _ = gptq_tensors(64, 256)
        write_src(td, {f"{F.P}layers.0.mlp.experts.0.gate_proj.weight": np.zeros((4, 128), np.float16),
                       **{f"{F.P}layers.0.mlp.experts.1.gate_proj.{k}": v for k, v in t.items()}})
        S = st.Source(td)
        refused(lambda: F.expert(S, 0, 0, "gate_proj"), "16-bit in the source")
        assert F.expert(S, 0, 1, "gate_proj").group == 128


@case
def target_slots_documented():
    for s in ("gguf", "nvfp4"):
        try:
            targets.slot(s)
        except NotImplementedError as ex:
            assert "not implemented" in str(ex)
        else:
            raise AssertionError(s)


# ---------------------------------------------------------------- R0: format spec reference decoders (spec.py)
from qformats import convert as qconv, spec, verify as qverify  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _src_text(rel):
    p = os.path.join(ROOT, rel)
    return open(p, encoding="utf-8").read() if os.path.exists(p) else None


def _u32(name, text):
    import re
    m = re.search(name + r"\s*=\s*(0x[0-9a-fA-F]+)u", text)
    return int(m.group(1), 16)


@case
def spec_pack_unpack_roundtrip():
    for bits in (2, 4, 8):
        u = RNG.integers(0, 1 << bits, size=(3, 5, 64), dtype=np.uint8)
        w = spec.pack(u, bits)
        assert w.dtype == np.int32 and w.shape == (3, 5, 64 * bits // 32)
        assert np.array_equal(spec.unpack(w, bits), u)
        assert np.array_equal(sources.unpack_rows(w[0], bits), u[0])  # the readers' own unpacker agrees


@case
def spec_test_vectors():
    v = spec.test_vectors()
    w = v["int4"]["words"].view(np.uint32)
    assert list(w[:2]) == [0x76543210, 0xFEDCBA98], [hex(x) for x in w[:2]]
    d = spec.int4_g128(v["int4"]["words"][None], np.array([[v["int4"]["scale_bf16"]]], np.uint16), "BF16")
    assert d[0, 0] == -0.0625 and d[0, 15] == 7 * 2 ** -7
    lo, hi = v["int6"]["lo"].view(np.uint32), v["int6"]["hi"].view(np.uint32)
    assert list(lo[:2]) == [0x3E94FA50, 0xB61C72D8] and hi[0] == 0x03FA9500, (hex(lo[0]), hex(hi[0]))
    sc = np.array([[np.float16(2 ** -10)]], np.float16)
    d6 = spec.int6_g128(v["int6"]["lo"][None], v["int6"]["hi"][None], sc)
    assert np.array_equal(d6[0], (v["int6"]["codes"].astype(np.float32) - 32) * 2 ** -10)


@case
def spec_int4_int8_match_readers():
    for bits in (4, 8):
        with tempfile.TemporaryDirectory() as td:
            t, q, sb = ct_tensors(64, 256, bits=bits, neg=True)
            write_src(td, {"m." + k: v for k, v in t.items()})
            ql = sources.read_ct_pack(st.Source(td), "m", {})
            ref = ql.source_dequant()
            mine = spec.int4_g128(t["weight_packed"], sb, "BF16") if bits == 4 else \
                spec.int8_g128_27b(t["weight_packed"], sb, "BF16")
            assert np.array_equal(mine.view(np.uint32), ref.view(np.uint32))
            out, _ = targets.write_linear(ql, "BF16")
            assert np.array_equal(out[".weight_packed"][0], t["weight_packed"])


@case
def spec_tags_equal_engine_tables():
    assert list(spec.nf4_tag()) == list(spec.NF4_TAG_BITS)
    lev = spec.kf_levels()
    assert np.array_equal(lev, -lev[::-1]) and lev[-1] == 1.0
    cu = _src_text("src/common/qtypes.h")  # NF4_TAG / KF_TAG (nf4_layer_format reads them; [r5-qtypes])
    h16 = _src_text("src/common/kernels/gemv_h16.cuh")
    pfq = _src_text("src/models/qfn/kernels/prefill_quant.cuh")
    if not (cu and h16 and pfq):
        print("     (engine sources not present: tag tables checked against the stored constants only)")
        return
    import re
    want = re.search(r"NF4_TAG\[16\] = \{([^}]*)\}", cu).group(1)
    assert [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", want)] == list(spec.NF4_TAG_BITS)
    kft = re.search(r"KF_TAG\[16\] = \{([^}]*)\}", cu).group(1)
    assert [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", kft)] == list(spec.kf_tag())
    # kf: qtypes::KF_TAG = (static_assert in src/models/qfn/format.cuh) the decode kernels' byte planes kKfLo0/1 (low bytes) and kKfHi0/1 (high bytes)
    lo = [_u32("kKfLo0", h16), _u32("kKfLo1", h16)]
    hi = [_u32("kKfHi0", h16), _u32("kKfHi1", h16)]
    tag = [0] * 16
    for m in range(8):
        h = ((lo[m // 4] >> (8 * (m % 4))) & 0xFF) | (((hi[m // 4] >> (8 * (m % 4))) & 0xFF) << 8)
        tag[8 + m], tag[7 - m] = h, h | 0x8000
    assert tag == list(spec.kf_tag()), [hex(x) for x in tag]
    # prefill numerics: the s8 levels of kernels/prefill_quant.cuh (kf magnitudes kKfS0/1, NF4 kNf4S0..3)
    kf8 = [(_u32(n, pfq) >> (8 * i)) & 0xFF for n in ("kKfS0", "kKfS1") for i in range(4)]
    assert kf8 == list(np.rint(127 * lev[8:]).astype(int)), kf8
    nf8 = [np.int8(np.uint8((_u32(n, pfq) >> (8 * i)) & 0xFF)) for n in ("kNf4S0", "kNf4S1", "kNf4S2", "kNf4S3")
           for i in range(4)]
    assert [int(x) for x in nf8] == list(np.rint(127 * np.array(spec.NF4)).astype(int)), nf8


@case
def spec_lut4_and_int6_decoders():
    E, N, K = 2, 8, 256
    c = RNG.integers(0, 16, size=(E, N, K), dtype=np.uint8)
    sc = (RNG.random((E, N, K // 128)) * 0.01 + 1e-3).astype(np.float16)
    w = np.zeros((E, N, K // 8), np.uint32)  # an independent packer: nibble j of word i = column 8i + j
    for j in range(8):
        w |= c[..., j::8].astype(np.uint32) << np.uint32(4 * j)
    for tag in (spec.nf4_tag(), spec.kf_tag()):
        lev = tag.view(np.float16).astype(np.float32)
        ref = lev[c] * np.repeat(sc.astype(np.float32), 128, -1)
        assert np.array_equal(spec.lut4_g128_exact(w.view(np.int32), sc, tag), ref)
        # decode numerics: the fp16 product (review L4)
        ref16 = (lev[c].astype(np.float16) * np.repeat(sc, 128, -1)).astype(np.float32)
        assert np.array_equal(spec.lut4_g128(w.view(np.int32), sc, tag), ref16)
    pf = spec.lut4_g128_prefill(w.view(np.int32), sc, spec.kf_levels())
    assert np.allclose(pf, spec.lut4_g128(w.view(np.int32), sc, spec.kf_tag()), rtol=0.06, atol=1e-6)
    c6 = RNG.integers(0, 64, size=(E, N, K), dtype=np.uint8)
    lo = np.zeros((E, N, K // 8), np.uint32)
    hi = np.zeros((E, N, K // 16), np.uint32)
    for j in range(8):
        lo |= (c6[..., j::8] & 15).astype(np.uint32) << np.uint32(4 * j)
    for j in range(16):
        hi |= (c6[..., j::16] >> 4).astype(np.uint32) << np.uint32(2 * j)
    ref6 = (c6.astype(np.float32) - 32) * np.repeat(sc.astype(np.float32), 128, -1)
    assert np.array_equal(spec.int6_g128(lo.view(np.int32), hi.view(np.int32), sc), ref6)


@case
def spec_ngram_rows_and_gdn_int8():
    D = 128
    q = RNG.integers(-127, 128, size=(5, D), dtype=np.int64).astype(np.int8)
    s = (RNG.random(5) * 0.1).astype(np.float16)
    rows = np.concatenate([q.view(np.uint8), s.view(np.uint8).reshape(5, 2)], axis=1)
    assert np.array_equal(spec.ngram_rows(rows, D), q.astype(np.float32) * s.astype(np.float32)[:, None])
    sb = st.f32_to_bf16(np.full((5, 1), 0.5, np.float32))
    assert np.array_equal(spec.int8_g128_gdn(q, sb), q.astype(np.float32) * 0.5)


@case
def spec_quantize_w8_rule():
    v = np.zeros((16, 256), np.float32)
    v[0, :128] = np.linspace(-1.27, 1.27, 128)
    v[1, :128] = 3.0  # absmax group: every code 127
    v[2, 5] = -2.0   # one value: -127, the rest 0
    # row 3: an exact .5 tie under the correctly rounded reciprocal (scale 1 -> v = 2.5 rounds to even 2)
    v[3, 0], v[3, 1] = 127.0, 2.5
    q, sb = spec.quantize_w8(st.f32_to_bf16(v))
    s = st.bf16_to_f32(sb)
    assert q.dtype == np.int8 and q.shape == (16, 256) and sb.shape == (16, 2)
    assert (q[1, :128] == 127).all() and q[2, 5] == -127 and (q[2, :5] == 0).all()
    assert s[4, 0] == 0 and (q[4] == 0).all()  # an all-zero group: scale 0, codes 0
    assert s[3, 0] == 1.0 and q[3, 1] == 2 and int(q.min()) >= -127
    assert int(sb[0, 0]) == int(st.f32_to_bf16(np.array([1.27], np.float32) / np.float32(127))[0])


# ---------------------------------------------------------------- R0: verify on tiny checkpoints
class TinyQ4(families.Qwen4_35B):
    NE, H, I = 4, 256, 128
    LAYERS, NGRAM_ROWS, PLE_DIM = 2, 8, 128


TINY_Q4 = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": {
    "model_type": "qwen4_moe_text", "num_experts": 4, "hidden_size": 256, "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128, "num_hidden_layers": 2, "vocab_size": 248320,
    "layer_types": ["linear_attention", "full_attention"], "linear_num_key_heads": 1, "linear_key_head_dim": 128,
    "linear_num_value_heads": 2, "linear_value_head_dim": 128, "hc_count": 4, "ple_embed_dim": 256}}


def _bf(shape):
    return (st.f32_to_bf16((RNG.random(shape) - 0.5).astype(np.float32)), "BF16")


def tiny_flash_ckpt(d, fmt="kf", shared="bf16", bad_tag=False):
    """a Qwen4-layout checkpoint with TinyQ4 dims (layer files, MTP pair, index, n-gram INT8 table, side files)"""
    os.makedirs(d, exist_ok=True)
    E, H, I_ = 4, 256, 128
    P = "model.language_model."
    wm = {}

    def save(fn, ts):
        st.save_file(ts, os.path.join(d, fn))
        wm.update({k: fn for k in ts})

    save("base.safetensors", {P + "embed_tokens.weight": _bf((16, H)), "lm_head.weight": _bf((16, H)),
                              "model.visual.blocks.0.attn.qkv.weight": _bf((8, 8))})
    for L in range(2):
        pre, ts = f"{P}layers.{L}.", {}
        ep, sp = pre + "mlp.experts.", pre + "mlp.shared_expert."
        for nm, N, K in (("gate_up_proj", 2 * I_, H), ("down_proj", H, I_)):
            ts[ep + nm + ".weight_packed"] = RNG.integers(-2 ** 31, 2 ** 31, size=(E, N, K // 8)).astype(np.int32)
            ts[ep + nm + ".weight_scale"] = (RNG.random((E, N, K // 128)) * 0.01 + 1e-3).astype(np.float16)
            if fmt == "int6":
                ts[ep + nm + ".weight_hi"] = RNG.integers(-2 ** 31, 2 ** 31, size=(E, N, K // 16)).astype(np.int32)
        if fmt in ("kf", "nf4"):
            tag = (spec.kf_tag() if fmt == "kf" else spec.nf4_tag()).copy()
            if bad_tag:
                tag[3] ^= 1
            ts[ep + ("kf_levels" if fmt == "kf" else "nf4_levels")] = tag.view(np.float16)
        if shared == "bf16":
            ts.update({sp + "gate_proj.weight": _bf((I_, H)), sp + "up_proj.weight": _bf((I_, H)),
                       sp + "down_proj.weight": _bf((H, I_))})
        else:
            ts.update({sp + "gate_up_proj.weight_packed": np.zeros((2 * I_, H // 8), np.int32),
                       sp + "gate_up_proj.weight_scale": np.ones((2 * I_, H // 128), np.float16),
                       sp + "down_proj.weight_packed": np.zeros((H, I_ // 8), np.int32),
                       sp + "down_proj.weight_scale": np.ones((H, I_ // 128), np.float16)})
        ts[pre + "mlp.gate.weight"] = _bf((E, H))
        if L == 0:
            ts[pre + "linear_attn.in_proj_qkv.weight"] = RNG.integers(-127, 128, size=(512, H)).astype(np.int8)
            ts[pre + "linear_attn.in_proj_qkv.weight_scale"] = _bf((512, H // 128))
            ts[pre + "linear_attn.in_proj_z.weight"] = RNG.integers(-127, 128, size=(256, H)).astype(np.int8)
            ts[pre + "linear_attn.in_proj_z.weight_scale"] = _bf((256, H // 128))
            ts[pre + "linear_attn.out_proj.weight_packed"] = np.zeros((H, 256 // 8), np.int32)
            ts[pre + "linear_attn.out_proj.weight_scale"] = _bf((H, 2))
        if L == 1:  # the PLE layer: BF16 key / value next to a BF16 shared expert (A-NF4 / A-KF), INT4 otherwise (A)
            for c, (N, K) in (("key_proj", (1024, H)), ("value_proj", (H, H))):
                if shared == "bf16":
                    ts[f"{pre}ple.{c}.weight"] = _bf((N, K))
                else:
                    ts[f"{pre}ple.{c}.weight_packed"] = np.zeros((N, K // 8), np.int32)
                    ts[f"{pre}ple.{c}.weight_scale"] = _bf((N, K // 128))
        save(f"layer-{L:02d}.safetensors", ts)
    ng = {}
    for i in range(128):
        r = np.zeros((8, 130), np.uint8)
        r[:, 128:] = np.full((8, 1), np.float16(0.01)).view(np.uint8)
        ng[f"{P}layers.1.ple.ple_embedding.ngram_q8.shard_{i}"] = r
    save("ngram_int8.safetensors", ng)
    hc = _bf((8,))
    st.save_file({"mtp.hc.weight": hc, "mtp.layers.0.mlp.experts.gate_up_proj.weight": _bf((2, 2))},
                 os.path.join(d, "mtp.safetensors"))
    st.save_file({"mtp.hc.weight": hc}, os.path.join(d, "mtp-int4.safetensors"))
    json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump(TINY_Q4, open(os.path.join(d, "config.json"), "w"))
    np.arange(70000, dtype=np.int32).tofile(os.path.join(d, "token_rank.bin"))
    np.zeros(2 * 4, np.float32).tofile(os.path.join(d, "expert_prior.bin"))


def _verify_tiny(d, **kw):
    old = qverify.Qwen4_35B
    qverify.Qwen4_35B = TinyQ4
    try:
        return qverify.verify(d, log=lambda *a: None, **kw)
    finally:
        qverify.Qwen4_35B = old


@case
def verify_tiny_flash_formats_conform():
    for fmt, shared in (("kf", "bf16"), ("nf4", "bf16"), ("int6", "bf16"), ("int4", "int4"), ("nf4", "int4")):
        with tempfile.TemporaryDirectory() as td:
            tiny_flash_ckpt(td, fmt, shared)
            R = _verify_tiny(td, full=True)
            assert not R.errors, (fmt, shared, R.errors)
            assert not R.warnings, (fmt, shared, R.warnings)


@case
def verify_tiny_flash_catches_rule_breaks():
    def errs(mutate, **kw):
        with tempfile.TemporaryDirectory() as td:
            tiny_flash_ckpt(td, **kw)
            if mutate:
                mutate(td)
            return " | ".join(_verify_tiny(td).errors)
    assert "level table differs" in errs(None, bad_tag=True)
    assert "kf experts need the BF16 shared expert" in errs(None, fmt="kf", shared="int4")
    assert "needs NF4 / kf / INT6 experts" in errs(None, fmt="int4", shared="bf16")

    def dup(td):  # the same name with other bytes in a second trunk file
        st.save_file({"lm_head.weight": _bf((16, 256))}, os.path.join(td, "extra.safetensors"))
    assert "different bytes" in errs(dup)

    def vis(td):
        p = os.path.join(td, "model.safetensors.index.json")
        j = json.load(open(p))
        j["weight_map"]["model.visual.blocks.0.attn.qkv.weight"] = "layer-00.safetensors"
        json.dump(j, open(p, "w"))
    assert "model.visual.* entries wrong" in errs(vis)

    def prior(td):
        np.zeros(3, np.float32).tofile(os.path.join(td, "expert_prior.bin"))
    assert "expert_prior.bin" in errs(prior)

    def nomtp(td):
        os.remove(os.path.join(td, "mtp-int4.safetensors"))
    assert "mtp-int4.safetensors missing" in errs(nomtp)

    def int6_mixed(td):  # INT6 high bits on layer 1 only: layer 0 is INT4
        p = os.path.join(td, "layer-01.safetensors")
        S = st.Source(p)
        ts = {k: ((S.get(k), "BF16") if S.dtype(k) == "BF16" else S.get(k)) for k in S.where}
        S.close()
        for nm, N, K in (("gate_up_proj", 256, 256), ("down_proj", 256, 128)):
            ts[f"model.language_model.layers.1.mlp.experts.{nm}.weight_hi"] = np.zeros((4, N, K // 16), np.int32)
        st.save_file(ts, p)
    assert "INT6 layers need an INT6 checkpoint" in errs(int6_mixed, fmt="int4", shared="int4")

    def gdn128(td):  # an INT8 level -128
        p = os.path.join(td, "layer-00.safetensors")
        S = st.Source(p)
        ts = {k: ((S.get(k), "BF16") if S.dtype(k) == "BF16" else S.get(k)) for k in S.where}
        S.close()
        ts["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"][0, 0] = -128
        st.save_file(ts, p)
    assert "level -128" in errs(gdn128)


@case
def verify_tiny_27b_import_conforms():
    with tempfile.TemporaryDirectory() as td:
        src, out = os.path.join(td, "src"), os.path.join(td, "out")
        tiny_src(src)
        families.import_27b(src, out, kv_from=None, verify=0)
        R = qverify.verify(out, log=lambda *a: None, full=True)
        assert not R.errors, R.errors
        p = os.path.join(out, "model.safetensors")  # break one scale dtype: BF16 -> F16 is refused
        S = st.Source(p)
        ts = {k: ((S.get(k), S.dtype(k)) if S.dtype(k) == "BF16" else S.get(k)) for k in S.where}
        S.close()
        n = "model.language_model.layers.0.mlp.up_proj.weight_scale"
        ts[n] = st.bf16_to_f32(ts[n][0]).astype(np.float16)
        st.save_file(ts, p)
        R = qverify.verify(out, log=lambda *a: None)
        assert any("up_proj.weight_scale" in e and "BF16" in e for e in R.errors), R.errors


# ---------------------------------------------------------------- R1: plan, refusals, exact 27B, description
@case
def plan_refusals_before_any_write():
    with tempfile.TemporaryDirectory() as td:
        P = qconv.make_plan(os.path.join(td, "none"))
        assert P.refusals and "no config.json" in P.refusals[0]
        d = os.path.join(td, "llama")
        write_src(d, {"x": np.zeros(1, np.float32)}, {"model_type": "llama"})
        assert "no family adapter" in qconv.make_plan(d).refusals[0]
        q4 = os.path.join(td, "q4")  # Qwen4 W4A16 export: PR #76 (default target qwen4:w4a16, mode exact)
        write_src(q4, {"x": np.zeros(1, np.float32)}, TINY_Q4, qcfg=GPTQ_CFG)
        P = qconv.make_plan(q4)
        assert P.target == "qwen4:w4a16" and P.mode == "exact" and P.refusals, (P.target, P.refusals)
        assert not any("pull request #76" in r for r in P.refusals), P.refusals
        q4b = os.path.join(td, "q4b")  # a BF16 Qwen4 source: fast mode needs the official checkpoint (R2)
        write_src(q4b, {"x": np.zeros(1, np.float32)}, TINY_Q4)
        P = qconv.make_plan(q4b)
        assert P.mode == "fast" and "needs --base" in P.refusals[0], P.refusals
        assert "needs --calib" in qconv.make_plan(q4b, mode="quality").refusals[0]  # (R5: implemented, needs a set)
        assert "no grid to keep" in qconv.make_plan(q4b, mode="exact").refusals[0]
        s27 = os.path.join(td, "s27")
        tiny_src(s27)
        assert "is a qwen38-flash-next checkpoint" in qconv.make_plan(s27, "qfn:d2").refusals[0]
        assert "one of" in qconv.make_plan(s27, "q27:int3").refusals[0]
        assert "use --target q27:int4" in qconv.make_plan(s27, "q27:int8").refusals[0]
        aw = os.path.join(td, "awq")
        write_src(aw, {"x": np.zeros(1, np.float32)}, TINY, qcfg={"quant_method": "awq"})
        assert "AWQ" in qconv.make_plan(aw).refusals[0]
        P = qconv.make_plan(s27)
        assert not P.refusals and P.target == "q27:int4" and P.backend[0] == "27b", P.refusals
        out = os.path.join(td, "out")
        try:
            qconv.convert(qconv.make_plan(s27, "q27:int8"), out)
        except Refused:
            pass
        else:
            raise AssertionError("a refused plan converted")
        assert not os.path.exists(out)


@case
def mtp_classification():
    names = {"mtp.fc.weight": "BF16", "mtp.layers.0.mlp.experts.0.gate_proj.weight": "BF16",
             "mtp.layers.0.mlp.shared_expert.up_proj.weight": "BF16"}
    cls, ref = qconv.classify_mtp(list(names), names.get, None)
    assert not ref and sum(cls.values()) == 3, (cls, ref)
    q = dict(names)
    for e in range(3):
        for s in (".qweight", ".qzeros", ".scales"):
            q[f"mtp.layers.0.mlp.experts.{e}.down_proj{s}"] = "I32"
    q["mtp.layers.0.self_attn.q_proj.qweight"] = "I32"
    cls, ref = qconv.classify_mtp(list(q), q.get, None)  # (PR #76) quantized per-expert experts and q/k/v/o imported
    assert not ref and cls["mtp routed experts (W4A16 per expert)"] == 3, (cls, ref)
    assert cls["mtp attention q / k / v / o (W4A16)"] == 1, cls
    bad = {"mtp.layers.0.mlp.shared_expert.up_proj.qweight": "I32", "mtp.layers.0.mlp.experts.gate_up_proj.qweight": "I32",
           "mtp.norm.weight": "F8_E4M3", "mtp.fc_hidden.qweight": "I32", "mtp.norm.bias": "F16"}
    cls, ref = qconv.classify_mtp(list(bad), bad.get, None)
    txt = " | ".join(ref)
    assert "quantized MTP shared expert" in txt and "fused quantized MTP experts" in txt and "F8_E4M3" in txt, ref
    assert "mtp.fc_hidden: quantized MTP fc" in txt and "mtp.norm.bias: F16" in txt, ref
    assert "no mtp.* tensors" in qconv.classify_mtp([], {}.get, None)[1][0]


@case
def convert_q27_same_bytes_as_import_and_described():
    with tempfile.TemporaryDirectory() as td:
        src, a, b = (os.path.join(td, x) for x in ("src", "a", "b"))
        tiny_src(src)
        families.import_27b(src, a, kv_from=None, verify=-1)
        P = qconv.make_plan(src, "q27:int4", opts={"source_id": "org/tiny@rev1"})
        rec = qconv.convert(P, b, {"source_id": "org/tiny@rev1", "verify": -1})
        for f in ("model.safetensors", "model_mtp.safetensors"):
            assert open(os.path.join(a, f), "rb").read() == open(os.path.join(b, f), "rb").read(), f
        ca, cb = (json.load(open(os.path.join(x, "config.json"))) for x in (a, b))
        cid = cb.pop("qengine_checkpoint")
        assert cid.startswith(f"org/tiny@rev1+qengine-convert-{qconv.TOOL_VERSION}:q27:int4#") and ca == cb, cid
        r = json.load(open(os.path.join(b, "qengine_convert.json")))
        assert r["format_version"] == spec.FORMAT_VERSION and r["target"] == "q27:int4" and r["mode"] == "exact"
        # fp16 source scales rounded to bf16: the label says so (review M3)
        assert r["classes"][0]["method"] == "repack-grid, scales->bf16" and r["classes"][0]["count"] == 13
        assert "layer projections (attention, GDN, MLP)" in r["lossy_classes"] and rec["family"] == "qwen38-27b"
        assert not os.path.exists(b + ".partial") and not os.path.exists(os.path.join(b, qconv.PARTIAL_MARK))
        assert not qverify.verify(b, log=lambda *x: None).errors


@case
def generated_config_never_keeps_base_id():
    P = qconv.Plan("/x/src", "qfn:int4", "exact")
    P.family, P.backend, P.source = "qwen38-flash-next", ("flash", []), {"id": None}
    P.add("routed experts", 8, "gptq_v1", "repack-exact", "I32")
    P.add("router", 2, "BF16", "passthrough", "BF16")
    rec = qconv.record(P, {})
    cfg = qconv.generated_config({"qengine_checkpoint": "bpx03/Qwen3.8-Flash-Next-QEngine@1.3.4.1",
                                  "quantization_config": {"quant_method": "auto-round"},
                                  "qengine_quant_calibrated": {}}, rec)
    assert cfg["qengine_checkpoint"].startswith(f"src+qengine-convert-{qconv.TOOL_VERSION}:qfn:int4#"), cfg["qengine_checkpoint"]
    qc = cfg["quantization_config"]
    assert qc["quant_method"] == "qengine" and list(qc["qengine_convert"].values())[0]["method"] == "repack-exact"
    assert len(qc["qengine_convert"]) == 1 and not qc["config_groups"] and "qengine_quant_calibrated" not in cfg
    assert cfg["qengine_quant"] == {"classes": {"routed experts": "repack-exact", "router": "passthrough"}}
    # a backend's own qengine description is kept, the server-read keys survive (review L7)
    rec["backend"] = "tools/convert_flash_next.py"
    cfg = qconv.generated_config({"quantization_config": {"quant_method": "qengine", "config_groups": {"g": {"x": 1}},
                                                          "ignore": ["lm_head"]},
                                  "qengine_quant": {"dense_gptq_int4_trunk": ["x"], "experts": "y"}}, rec)
    assert cfg["quantization_config"]["config_groups"] == {"g": {"x": 1}} and cfg["qengine_quant"]["dense_gptq_int4_trunk"]


def tiny_flash_autoround(d, expert16=False, shared_q=False, ngram="BF16", mtp_q=False, extra=None, q4=False, mtp16=True):
    P = "model.language_model."
    ts = {"lm_head.weight": _bf((16, 256)), P + "embed_tokens.weight": _bf((16, 256))}
    for L in range(2):
        pre = f"{P}layers.{L}."
        for e in range(4):
            for nm, N, K in (("gate_proj", 128, 256), ("up_proj", 128, 256), ("down_proj", 256, 128)):
                b = f"{pre}mlp.experts.{e}.{nm}"
                if expert16 and (L, e, nm) == (1, 2, "up_proj"):
                    ts[b + ".weight"] = _bf((N, K))
                    continue
                t, _, _ = gptq_tensors(N, K)
                ts.update({f"{b}.{k}": v for k, v in t.items()})
        for nm, N, K in (("gate_proj", 128, 256), ("up_proj", 128, 256), ("down_proj", 256, 128)):
            if shared_q:
                t, _, _ = gptq_tensors(N, K)
                ts.update({f"{pre}mlp.shared_expert.{nm}.{k}": v for k, v in t.items()})
            else:
                ts[f"{pre}mlp.shared_expert.{nm}.weight"] = _bf((N, K))
        ts[pre + "mlp.gate.weight"] = _bf((4, 256))
    ts["mtp.fc.weight"] = _bf((8, 8))
    for c, (N, K) in (("key_proj", (1024, 256)), ("value_proj", (256, 256))):
        ts[f"{P}layers.1.ple.{c}.weight"] = _bf((N, K))
    for e in range(4 if mtp16 else 0):
        for nm, N, K in (("gate_proj", 128, 256), ("up_proj", 128, 256), ("down_proj", 256, 128)):
            ts[f"mtp.layers.0.mlp.experts.{e}.{nm}.weight"] = _bf((N, K))
    for nm, N, K in (("gate_proj", 128, 256), ("up_proj", 128, 256), ("down_proj", 256, 128)):
        ts[f"mtp.layers.0.mlp.shared_expert.{nm}.weight"] = _bf((N, K))
    ts.update(extra or {})
    if mtp_q:
        t, _, _ = gptq_tensors(128, 256)
        ts.update({f"mtp.layers.0.mlp.experts.0.gate_proj.{k}": v for k, v in t.items()})
    shard = (np.zeros((8, 128), np.uint16), "BF16") if ngram == "BF16" else np.zeros((8, 128), np.uint8)
    if ngram != "BF16":
        shard = (shard, "F8_E4M3")
    ts[P + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"] = shard
    if ngram == "F8x128":  # a whole FP8 table (128 shards) with its F32 global scale (Qwen/Qwen4-35B-A3B-FP8 layout)
        for i in range(1, 128):
            ts[P + f"layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"] = shard
        ts[P + "layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = np.array([0.5], np.float32)
    cfg = TINY_Q4 if q4 else TINY_Q4 | {"model_type": "qwen4_exp", "text_config": TINY_Q4["text_config"] | {
        "model_type": "qwen4_exp_text"}}
    write_src(d, ts, cfg, fn="model-00001-of-00001.safetensors", qcfg=GPTQ_CFG)


class TinyFN(families.QwenFlashNext):
    NE, H, I = 4, 256, 128
    LAYERS, NGRAM_ROWS, PLE_DIM = 2, 8, 128


def _plan_tiny_fn(src, target="qfn:int4", opts=None):
    old = qconv.FAMILY_OF_TYPE
    qconv.FAMILY_OF_TYPE = (("qwen4_exp", TinyFN),)
    try:
        return qconv.make_plan(src, target, opts=opts)
    finally:
        qconv.FAMILY_OF_TYPE = old


def _need_flash_backend():
    """the Flash-family exact backend: absent in the Docker image (CPU modes only), where plan refuses it by design"""
    if not os.path.exists(os.path.join(ROOT, "tools", "convert_flash_next.py")):
        raise Skip("tools/convert_flash_next.py not in this tree (the Docker image ships the CPU modes only)", "flash")


@case
def plan_flash_exact_and_refusals():
    _need_flash_backend()
    with tempfile.TemporaryDirectory() as td:
        ok = os.path.join(td, "ok")
        tiny_flash_autoround(ok)
        P = _plan_tiny_fn(ok)
        assert not P.refusals, P.refusals
        cls = {c["class"]: c for c in P.classes}
        assert cls["routed experts"]["count"] == 24 and cls["routed experts"]["method"] == "repack-exact"
        assert P.backend[0] == "flash"
        argv = qconv.flash_argv(ok, os.path.join(td, "o"), "qfn:d2", {"dense_gptq": "/g", "checkpoint_id": "x@1"})
        assert argv[1].endswith("convert_flash_next.py") and "--mtp-int4" in argv
        assert argv[argv.index("--int8") + 1] == "in_proj_qkv,in_proj_z,out_proj" and "--dense-gptq" in argv
        d2 = _plan_tiny_fn(ok, "qfn:d2", {"qe_w8q": os.path.join(td, "missing")})
        assert any("qe_w8q" in r for r in d2.refusals), d2.refusals
        for kw, needle in (({"expert16": True}, "16-bit in the source"), ({"shared_q": True}, "quantized shared expert"),
                           ({"ngram": "F8"}, "FP8 n-gram table: 1 shards"),
                           ({"mtp_q": True}, "MTP routed experts: 11 of 12 matrices missing")):
            d = os.path.join(td, "x" + "".join(kw))
            tiny_flash_autoround(d, **kw)
            P = _plan_tiny_fn(d)
            assert any(needle in r for r in P.refusals), (kw, P.refusals)


@case
def plan_qwen4_w4a16_pr76():
    """(PR #76 integration) a Qwen4 W4A16 export: default target qwen4:w4a16 (exact), quantized MTP experts repacked,
    MTP q/k/v/o dequantized, PLE k/v BF16, an FP8 n-gram table converted by convert_ngram_fp8.py before the backend"""
    _need_flash_backend()
    with tempfile.TemporaryDirectory() as td:
        mq = {}
        for e in range(4):
            for nm, N, K in (("gate_proj", 128, 256), ("up_proj", 128, 256), ("down_proj", 256, 128)):
                t, _, _ = gptq_tensors(N, K)
                mq.update({f"mtp.layers.0.mlp.experts.{e}.{nm}.{k}": v for k, v in t.items()})
        t, _, _ = gptq_tensors(256, 256)
        mq.update({f"mtp.layers.0.self_attn.q_proj.{k}": v for k, v in t.items()})
        src = os.path.join(td, "q4")
        tiny_flash_autoround(src, ngram="F8x128", q4=True, extra=mq, mtp16=False)
        old = qconv.FAMILY_OF_TYPE
        qconv.FAMILY_OF_TYPE = (("qwen4_moe", TinyQ4),)
        try:
            P = qconv.make_plan(src)
        finally:
            qconv.FAMILY_OF_TYPE = old
        assert P.target == "qwen4:w4a16" and P.mode == "exact", (P.target, P.mode)
        assert not P.refusals, P.refusals
        cls = {c["class"]: c for c in P.classes}
        assert cls["MTP routed experts (W4A16)"]["count"] == 12 and cls["MTP routed experts (W4A16)"]["lossless"]
        assert cls["MTP attention q / k / v / o (W4A16)"]["method"] == "dequant-bf16"
        assert cls["PLE key / value proj"]["method"] == "passthrough"
        assert cls["n-gram table"]["method"].startswith("per-row int8") and not cls["n-gram table"]["lossless"]
        steps = qconv.flash_steps(P, os.path.join(td, "o.partial"), {})
        assert len(steps) == 2 and steps[0][0][1].endswith("convert_ngram_fp8.py"), steps
        assert steps[0][0][steps[0][0].index("--out") + 1].endswith(os.path.join("o.partial", "ngram_int8.safetensors"))
        argv, env = steps[1]
        assert env.get("QE_NGRAM_EXTERNAL") == "1" and argv[1].endswith("convert_flash_next.py"), steps[1]
        assert argv[argv.index("--keep-bf16") + 1] == "ple.key_proj,ple.value_proj" and "--int8" not in argv, argv
        assert "--keep-bf16" not in qconv.flash_argv(src, "o", "qwen4:w4a16", {"dense_gptq": "/g"})
        # BF16 MTP experts next to quantized ones (mixed), a wrong FP8 table shape and a quantized fc: refused
        for kw, needle in (({"ngram": "F8"}, "FP8 n-gram table: 1 shards"), ({"extra": mq}, "MTP routed experts: mixed"),
                           ({"extra": dict(mq, **{"mtp.fc_hidden.qweight": mq["mtp.layers.0.self_attn.q_proj.qweight"]})},
                            "quantized MTP fc")):
            d = os.path.join(td, "x" + str(len(needle)))
            tiny_flash_autoround(d, q4=True, **kw)
            qconv.FAMILY_OF_TYPE = (("qwen4_moe", TinyQ4),)
            try:
                R = qconv.make_plan(d)
            finally:
                qconv.FAMILY_OF_TYPE = old
            assert any(needle in r for r in R.refusals), (kw, R.refusals)


@case
def cli_plan_and_verify():
    cli = os.path.join(ROOT, "tools", "qengine_convert.py")
    if not os.path.exists(cli):
        print("     (tools/qengine_convert.py not present: CLI not checked)")
        return
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        src, out = os.path.join(td, "src"), os.path.join(td, "out")
        tiny_src(src)
        r = subprocess.run([sys.executable, cli, "plan", "--src", src, "--kv-from", ""], capture_output=True, text=True)
        assert r.returncode == 0 and "repack-grid" in r.stdout, r.stdout + r.stderr
        r = subprocess.run([sys.executable, cli, "plan", "--src", src, "--target", "qwen4:a"], capture_output=True, text=True)
        assert r.returncode == 2 and "REFUSED" in r.stdout
        r = subprocess.run([sys.executable, cli, "convert", "--src", src, "--out", out, "--kv-from", ""],
                           capture_output=True, text=True)
        assert r.returncode == 0 and "conforms" in r.stdout, r.stdout[-800:] + r.stderr[-800:]
        r = subprocess.run([sys.executable, cli, "verify", out], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout


# ---------------------------------------------------------------- R1 review fixes
GOLDEN_TINY_IMPORT = {  # the tiny import made by the pre-R2 code (master b96b5b82d), rng seed 1234 (review L8)
    "model.safetensors": "2c308239353ef96e4f853a2f7d91d17e02b5cf653824eb74c9cae75ef5d14bc8",
    "model_mtp.safetensors": "4481f84fc4b945fd7dbc9d7f3dea4e98a57cb246b743fa93a6ddcf358e83b1f1"}


def _sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# [import-mtp-packed] the default keeps the quantized MTP down_proj packed: model.safetensors unchanged, a new
# model_mtp.safetensors; --mtp-dequant (mtp_packed=False) gives the old bytes above
GOLDEN_TINY_IMPORT_MTP_PACKED = "a817b8de3364fd4eb61795ce30ea0aaf2c276fb8dc19a636a42ea03abcb9c4d9"


@case
def import_27b_golden_sha256():
    with tempfile.TemporaryDirectory() as td:
        src, out = os.path.join(td, "src"), os.path.join(td, "out")
        tiny_src(src, rng=np.random.default_rng(1234))
        families.import_27b(src, out, kv_from=None, verify=-1, mtp_packed=False)
        for f, h in GOLDEN_TINY_IMPORT.items():
            assert _sha(os.path.join(out, f)) == h, f
        P = qconv.make_plan(src, "q27:int4", opts={"mtp_dequant": True})
        qconv.convert(P, os.path.join(td, "c"), {"verify": -1, "mtp_dequant": True})
        for f, h in GOLDEN_TINY_IMPORT.items():
            assert _sha(os.path.join(td, "c", f)) == h, f
        for d, kw in (("p", None), ("pc", {"verify": -1})):
            o = os.path.join(td, d)
            if kw is None:
                families.import_27b(src, o, kv_from=None, verify=-1)
            else:
                qconv.convert(qconv.make_plan(src, "q27:int4"), o, kw)
            assert _sha(os.path.join(o, "model.safetensors")) == GOLDEN_TINY_IMPORT["model.safetensors"], d
            got = _sha(os.path.join(o, "model_mtp.safetensors"))
            assert got == GOLDEN_TINY_IMPORT_MTP_PACKED, (d, got)


MTP_SHAPES = {"mtp.fc": (256, 512), "mtp.layers.0.self_attn.q_proj": (1024, 256),
              "mtp.layers.0.self_attn.k_proj": (256, 256), "mtp.layers.0.self_attn.v_proj": (256, 256),
              "mtp.layers.0.self_attn.o_proj": (256, 512), "mtp.layers.0.mlp.gate_proj": (256, 256),
              "mtp.layers.0.mlp.up_proj": (256, 256), "mtp.layers.0.mlp.down_proj": (256, 256)}


def _mtp_src(d, quant):
    """tiny 27B source whose MTP projections in `quant` are GPTQ 4-bit sym g128, the others BF16"""
    tiny_src(d, mtp_q=False)
    S = st.Source(os.path.join(d, "model.safetensors"))
    ts = {k: ((S.get(k), "BF16") if S.dtype(k) == "BF16" else S.get(k)) for k in S.where}
    S.close()
    shp = MTP_SHAPES
    for m, (N, K) in shp.items():
        if m in quant:
            t, _, _ = gptq_tensors(N, K)
            ts.update({f"{m}.{k}": v for k, v in t.items()})
        else:
            ts[m + ".weight"] = (np.zeros((N, K), np.uint16), "BF16")
    ts["mtp.norm.weight"] = (np.zeros(256, np.uint16), "BF16")
    st.save_file(ts, os.path.join(d, "model.safetensors"))
    return shp


@case
def import_27b_mtp_packed_groups():
    """[import-mtp-packed] a group the engine loads as one matrix (q/k/v, gate/up) stays packed only when all of it is
    quantized; the rest of the MTP layer is unaffected; the output passes verify and --check"""
    A, M_ = "mtp.layers.0.self_attn.", "mtp.layers.0.mlp."
    with tempfile.TemporaryDirectory() as td:
        src, out = os.path.join(td, "src"), os.path.join(td, "out")
        quant = {A + "q_proj", A + "k_proj", A + "o_proj", M_ + "gate_proj", M_ + "up_proj", M_ + "down_proj"}
        _mtp_src(src, quant)  # v_proj 16-bit: q / k must be dequantized (one load_lin over q, k, v)
        P = families.plan_27b(src)
        assert set(P["mtp_keep"]) == {A + "o_proj", M_ + "gate_proj", M_ + "up_proj", M_ + "down_proj"}, P["mtp_keep"]
        assert set(P["deq"]) == {A + "q_proj", A + "k_proj"} and "v_proj is 16-bit" in P["mtp_notes"][A + "q_proj"]
        P["S"].close()
        rec = families.import_27b(src, out, kv_from=None, verify=0)
        assert sorted(rec["mtp_packed"]) == sorted({A + "o_proj", M_ + "gate_proj", M_ + "up_proj", M_ + "down_proj"})
        assert sorted(rec["dequantized_to_bf16"]) == [A + "k_proj", A + "q_proj"]
        M = st.Source(os.path.join(out, "model_mtp.safetensors"))
        for m in (A + "q_proj", A + "k_proj", A + "v_proj", "mtp.fc"):
            assert M.dtype(m + ".weight") == "BF16" and m + ".weight_packed" not in M, m
        for m in rec["mtp_packed"]:
            assert M.dtype(m + ".weight_packed") == "I32" and M.dtype(m + ".weight_scale") == "BF16" and m + ".weight" not in M
        M.close()
        assert not qverify.verify(out, log=lambda *a: None, full=True).errors
        res = families.check_27b(out, src, -1)
        assert len(res) == 13 + 4 and all(r[1] for r in res)
        # the plan of qengine-convert says so
        Pl = qconv.make_plan(src, "q27:int4")
        row = next(c for c in Pl.classes if c["class"].startswith("MTP projections"))
        assert row["count"] == 4 and row["method"] == "repack-grid, scales->bf16", row
        # mtp_packed=False: every quantized MTP projection BF16, as before
        o2 = os.path.join(td, "o2")
        rec2 = families.import_27b(src, o2, kv_from=None, verify=0, mtp_packed=False)
        assert rec2["mtp_packed"] == {} and len(rec2["dequantized_to_bf16"]) == 6
        M = st.Source(os.path.join(o2, "model_mtp.safetensors"))
        assert not any(k.endswith(".weight_packed") for k in M.where)
        M.close()
    with tempfile.TemporaryDirectory() as td:  # the whole head quantized: all 8 kept
        src = os.path.join(td, "src")
        shp = _mtp_src(src, set(MTP_SHAPES))
        P = families.plan_27b(src)
        assert set(P["mtp_keep"]) == set(shp) and not P["deq"] and not P["mtp_notes"]
        P["S"].close()


@case
def import_27b_mtp_8bit_dequantized():
    """[import-mtp-packed] an 8-bit (compressed-tensors) MTP projection is not what the packed MTP path reads: BF16"""
    P_ = "model.language_model."
    with tempfile.TemporaryDirectory() as td:
        src, out = os.path.join(td, "src"), os.path.join(td, "out")
        ts = {"lm_head.weight": (np.zeros((256, 256), np.uint16), "BF16"),
              P_ + "embed_tokens.weight": (np.zeros((256, 256), np.uint16), "BF16")}
        for L, kind in enumerate(TINY["text_config"]["layer_types"]):
            for m, (N, K) in SHAPES.items():
                if (m.startswith("self_attn") and kind != "full_attention") or (m.startswith("linear_attn") and kind == "full_attention"):
                    continue
                t, _, _ = ct_tensors(N, K, bits=8)
                ts.update({f"{P_}layers.{L}.{m}.{k}": v for k, v in t.items()})
        t, _, _ = ct_tensors(256, 256, bits=8)
        ts.update({f"mtp.layers.0.mlp.down_proj.{k}": v for k, v in t.items()})
        ts["mtp.fc.weight"] = (np.zeros((256, 512), np.uint16), "BF16")
        c8 = json.loads(json.dumps(CT_CFG))
        c8["config_groups"]["group_0"]["weights"]["num_bits"] = 8
        write_src(src, ts, TINY, qcfg=c8)
        rec = families.import_27b(src, out, kv_from=None, verify=0)
        assert rec["mtp_packed"] == {} and list(rec["dequantized_to_bf16"]) == ["mtp.layers.0.mlp.down_proj"]
        assert "8-bit" in rec["mtp_dequantized_why"]["mtp.layers.0.mlp.down_proj"]
        M = st.Source(os.path.join(out, "model_mtp.safetensors"))
        assert M.dtype("mtp.layers.0.mlp.down_proj.weight") == "BF16"
        M.close()


@case
def flash_plan_review_refusals():
    _need_flash_backend()
    with tempfile.TemporaryDirectory() as td:
        P_ = "model.language_model.layers."
        cases = (  # (extra tensors, needle)
            ({P_ + "0.linear_attn.A_log": np.zeros(2, np.float32)}, "reads this tensor as BF16"),          # H1
            ({P_ + "0.input_layernorm.weight": np.zeros(256, np.float16)}, "reads this tensor as BF16"),   # H1
            ({"mtp.norm.weight": np.zeros(8, np.float32)}, "MTP tensors as BF16"),                          # H1
        )
        for i, (extra, needle) in enumerate(cases):
            d = os.path.join(td, f"h{i}")
            tiny_flash_autoround(d, extra=extra)
            P = _plan_tiny_fn(d)
            assert any(needle in r for r in P.refusals), (needle, P.refusals)
        # M2: a quantized in_proj_a (not a GDN base the backend handles) is refused at plan time
        d = os.path.join(td, "m2")
        t, _, _ = gptq_tensors(128, 256)
        tiny_flash_autoround(d, extra={f"{P_}0.linear_attn.in_proj_a.{k}": v for k, v in t.items()})
        P = _plan_tiny_fn(d)
        assert any("in_proj_a: quantized tensor the plan cannot place" in r for r in P.refusals), P.refusals
        # M3: W4A16 GDN labelled per tensor: sym g128 = repack-grid, g64 = dequant+rtn
        d = os.path.join(td, "m3")
        t1, _, _ = gptq_tensors(512, 256)
        t2, _, _ = gptq_tensors(256, 256, g=64)
        ex = {f"{P_}0.linear_attn.in_proj_qkv.{k}": v for k, v in t1.items()}
        ex.update({f"{P_}0.linear_attn.in_proj_z.{k}": v for k, v in t2.items()})
        tiny_flash_autoround(d, extra=ex)
        P = _plan_tiny_fn(d)
        meth = {c["method"]: c["count"] for c in P.classes}
        assert meth.get("repack-grid, scales->bf16") == 1 and meth.get("dequant+rtn-int4") == 1, (meth, P.refusals)
        # H2: a relative --src is made absolute; links that point nowhere are refused
        ok = os.path.join(td, "ok")
        tiny_flash_autoround(ok)
        cwd = os.getcwd()
        os.chdir(td)
        try:
            P = _plan_tiny_fn("ok")
        finally:
            os.chdir(cwd)
        assert os.path.isabs(P.src) and not P.refusals, P.refusals
        argv = qconv.flash_argv("ok", "o", "qfn:int4", {})
        assert os.path.isabs(argv[argv.index("--src") + 1]) and os.path.isabs(argv[argv.index("--dst") + 1])
        os.symlink(os.path.join(td, "nowhere.safetensors"), os.path.join(ok, "model-00002-of-00002.safetensors"))
        assert any("point nowhere" in r for r in _plan_tiny_fn(ok).refusals)
        # M1: the Flash exact backend needs Linux and torch
        P = qconv.Plan("x", "qfn:int4", "exact")
        old = qconv.importlib.util.find_spec
        qconv.importlib.util.find_spec = lambda name: None
        try:
            qconv._platform_refusal(P)
        finally:
            qconv.importlib.util.find_spec = old
        assert P.refusals and "needs torch" in P.refusals[0]
        oldn = qconv.os.name
        P = qconv.Plan("x", "qfn:int4", "exact")
        try:
            qconv.os.name = "nt"
            qconv._platform_refusal(P)
        finally:
            qconv.os.name = oldn
        assert P.refusals and "WSL" in P.refusals[0]


@case
def flash_backend_report_enforced():
    with tempfile.TemporaryDirectory() as td:  # review M4: a non-bit-exact sampled matrix fails the run
        json.dump({"layers": {"0": {"experts_verified": 12, "experts_bitexact": True,
                                    "shared_expert.gate_proj": {"rel_err": 0.1}},
                              "1": {"experts_verified": 12, "experts_bitexact": False}}},
                  open(os.path.join(td, "convert_report.json"), "w"))
        try:
            qconv._report_checks(td, 4, lambda *a: None)
        except qconv.Failed as ex:
            assert "layer(s) 1" in str(ex)
        else:
            raise AssertionError("a non-bit-exact layer passed")
        json.dump({"layers": {"0": {"experts_verified": 12, "experts_bitexact": True,
                                    "shared_expert.gate_proj": {"rel_err": 0.1}}}},
                  open(os.path.join(td, "convert_report.json"), "w"))
        r = qconv._report_checks(td, 4, lambda *a: None)
        assert r["experts_matrices_checked_bitexact"] == 12 and r["rel_err_mean"]["shared expert"] == 0.1


@case
def verify_family_rules_and_gdn_pairing():
    old = qverify.QwenFlashNext
    try:  # H3: Qwen4-only formats in a Flash-Next (qwen4_exp) checkpoint are errors
        qverify.QwenFlashNext = TinyFN
        for fmt, shared, needle in (("kf", "int4", "an NF4 / kf tag in a Flash-Next"),
                                    ("int6", "int4", "INT6 high bits in a Flash-Next"),
                                    ("int4", "bf16", "BF16 shared expert in a Flash-Next")):
            with tempfile.TemporaryDirectory() as td:
                tiny_flash_ckpt(td, fmt, shared)
                cfg = json.load(open(os.path.join(td, "config.json")))
                cfg["model_type"], cfg["text_config"]["model_type"] = "qwen4_exp", "qwen4_exp_text"
                json.dump(cfg, open(os.path.join(td, "config.json"), "w"))
                R = qverify.verify(td, log=lambda *a: None)
                assert any(needle in e for e in R.errors), (fmt, shared, R.errors)
    finally:
        qverify.QwenFlashNext = old

    def errs(mutate):
        with tempfile.TemporaryDirectory() as td:
            tiny_flash_ckpt(td, "kf", "bf16")
            mutate(td)
            return " | ".join(_verify_tiny(td).errors)

    def relayer(td, fn):
        p = os.path.join(td, "layer-00.safetensors")
        S = st.Source(p)
        ts = {k: ((S.get(k), "BF16") if S.dtype(k) == "BF16" else S.get(k)) for k in S.where}
        S.close()
        fn(ts)
        st.save_file(ts, p)
    pre = "model.language_model.layers.0.linear_attn."

    def mixed(ts):  # M5: in_proj_z BF16 next to an INT8 in_proj_qkv
        del ts[pre + "in_proj_z.weight_scale"]
        ts[pre + "in_proj_z.weight"] = _bf((256, 256))
    assert "the engine needs both packed INT4" in errs(lambda td: relayer(td, mixed))

    def short(ts):  # M5: a truncated out_proj (its own scale agrees with it)
        ts[pre + "out_proj.weight_packed"] = np.zeros((128, 32), np.int32)
        ts[pre + "out_proj.weight_scale"] = _bf((128, 2))
    assert "out_proj.weight_packed" in errs(lambda td: relayer(td, short))

    def f32(ts):  # H1: an F32 tensor where the engine reads BF16
        ts["model.language_model.layers.0.mlp.gate.weight"] = np.zeros((4, 256), np.float32)
    assert "not BF16 where the engine reads BF16" in errs(lambda td: relayer(td, f32))

    def nople(td):  # M5: no PLE key / value on the PLE layer
        p = os.path.join(td, "layer-01.safetensors")
        S = st.Source(p)
        ts = {k: ((S.get(k), "BF16") if S.dtype(k) == "BF16" else S.get(k)) for k in S.where if ".ple." not in k}
        S.close()
        st.save_file(ts, p)
    assert "ple.key_proj.weight: BF16" in errs(nople)

    def badcfg(td):  # L6: an unreadable config is an error, not a traceback
        open(os.path.join(td, "config.json"), "w").write("{nope")
    assert "config.json: unreadable" in errs(badcfg)

    def partial(td):  # M6: an unfinished output
        open(os.path.join(td, ".qengine_convert_partial"), "w").close()
    assert "unfinished qengine-convert output" in errs(partial)


@case
def convert_outputs_atomic_and_borrowed():
    with tempfile.TemporaryDirectory() as td:
        src, ref = os.path.join(td, "src"), os.path.join(td, "ref")
        tiny_src(src, mtp_q=False)
        os.makedirs(ref)
        json.dump(TINY, open(os.path.join(ref, "config.json"), "w"))
        st.save_file({"model.language_model.layers.1.self_attn.k_scale": np.ones(1, np.float32),
                      "model.language_model.layers.1.self_attn.v_scale": np.ones(1, np.float32)},
                     os.path.join(ref, "model.safetensors"))
        st.save_file({"mtp.fc.weight": (np.zeros((256, 512), np.uint16), "BF16")},
                     os.path.join(ref, "model_mtp.safetensors"))
        opts = {"kv_from": ref, "verify": 0}
        P = qconv.make_plan(src, "q27:int4", opts=opts)
        assert not P.refusals, P.refusals
        cls = {c["class"]: c for c in P.classes}  # review M7: what comes from another checkpoint is in the plan
        assert cls["FP8 KV scales (k_scale / v_scale)"]["count"] == 2 and P.borrowed["kv_scales"]["count"] == 2
        assert "mtp_head" in P.borrowed
        out = os.path.join(td, "out")
        # a failure while writing leaves no --out, only the marked partial dir (review M6, N2)
        old = qconv.import_exact_27b
        qconv.import_exact_27b = lambda *a, **k: (_ for _ in ()).throw(Refused("boom"))
        try:
            qconv.convert(P, out, opts)
        except qconv.Failed as ex:
            assert "boom" in str(ex)
        else:
            raise AssertionError("no failure")
        finally:
            qconv.import_exact_27b = old
        assert not os.path.exists(out) and os.path.exists(os.path.join(out + ".partial", qconv.PARTIAL_MARK))
        rec = qconv.convert(qconv.make_plan(src, "q27:int4", opts=opts), out, opts)  # the stale partial is removed
        assert not os.path.exists(out + ".partial") and rec["borrowed"]["kv_scales"].startswith("copied from")
        r = json.load(open(os.path.join(out, "qengine_convert.json")))
        assert r["source"]["dir"] == "src" and "/" not in json.dumps(r["source"]), r["source"]  # review L2
        imp = json.load(open(os.path.join(out, "qengine_import.json")))
        assert imp["source"]["dir"] == "src"
        # --force: the import's own files are replaced, the record with them; other files stay
        open(os.path.join(out, "notes.txt"), "w").write("mine")
        json.dump({"stale": True}, open(os.path.join(out, "qengine_convert.json"), "w"))
        qconv.convert(qconv.make_plan(src, "q27:int4", opts=opts), out, dict(opts, force=True))
        assert "stale" not in json.load(open(os.path.join(out, "qengine_convert.json")))
        assert open(os.path.join(out, "notes.txt")).read() == "mine"
        # a refused plan writes nothing
        out2 = os.path.join(td, "out2")
        try:
            qconv.convert(qconv.make_plan(src, "q27:int8", opts=opts), out2, opts)
        except Refused:
            pass
        assert not os.path.exists(out2) and not os.path.exists(out2 + ".partial")


@case
def q27_default_target_follows_source_bits():
    P_ = "model.language_model."
    with tempfile.TemporaryDirectory() as td:  # review N4: an INT8 source without --target -> q27:int8
        ts = {"lm_head.weight": (np.zeros((256, 256), np.uint16), "BF16"),
              P_ + "embed_tokens.weight": (np.zeros((256, 256), np.uint16), "BF16")}
        for L, kind in enumerate(TINY["text_config"]["layer_types"]):
            for m, (N, K) in SHAPES.items():
                if (m.startswith("self_attn") and kind != "full_attention") or (m.startswith("linear_attn") and kind == "full_attention"):
                    continue
                t, _, _ = ct_tensors(N, K, bits=8)
                ts.update({f"{P_}layers.{L}.{m}.{k}": v for k, v in t.items()})
        cfg8 = json.loads(json.dumps(CT_CFG))
        cfg8["config_groups"]["group_0"]["weights"]["num_bits"] = 8
        write_src(td, ts, TINY, qcfg=cfg8)
        P = qconv.make_plan(td)
        assert P.target == "q27:int8" and not P.refusals, (P.target, P.refusals)
        assert "use --target q27:int8" in qconv.make_plan(td, "q27:int4").refusals[0]


# ---------------------------------------------------------------- R2: fast-mode writers (rtn.py)
from qformats import delta as qdelta, rtn  # noqa: E402


@case
def rtn_int4_same_rule_as_flash_converter():
    w = (np.random.default_rng(5).standard_normal((64, 512)) * 0.02).astype(np.float32)
    w[3, :128] *= 40  # an outlier group
    for sdt in ("F16", "BF16"):
        pk, sc = rtn.int4(w, sdt)
        assert pk.dtype == np.int32 and pk.shape == (64, 64) and sc.shape == (64, 4)
        deq = spec.int4_g128(pk, sc if sdt == "F16" else sc, sdt)
        assert rtn.rel_err(w, deq) < 0.15, rtn.rel_err(w, deq)
        p0, s0 = rtn.int4(w, sdt, search=False)
        e_s = np.square(deq - w).reshape(64, 4, 128).sum(-1)
        e_0 = np.square(spec.int4_g128(p0, s0, sdt) - w).reshape(64, 4, 128).sum(-1)
        assert (e_s <= e_0 + 1e-12).all()  # the clip search never loses to plain absmax
    try:
        import torch
        sys.argv_ = list(sys.argv)
        import importlib
        cfn = importlib.import_module("convert_flash_next")
    except ImportError:
        print("     (torch not installed: rtn.int4 not compared with tools/convert_flash_next.py)")
        return
    for sdt, td_ in (("F16", torch.float16), ("BF16", torch.bfloat16)):
        q, s, _ = cfn.rtn_int4(torch.from_numpy(w), td_)
        pk, sc = rtn.int4(w, sdt)
        assert np.array_equal(q.numpy(), pk), sdt
        ref = s.numpy() if sdt == "F16" else s.view(torch.int16).numpy().view(np.uint16)
        assert np.array_equal(ref.view(np.uint16), sc.view(np.uint16)), sdt


@case
def rtn_lut4_int6_ngram_decode():
    rng = np.random.default_rng(6)
    w = (rng.standard_normal((2, 32, 256)) * 0.02).astype(np.float32)
    for levels, tag in ((spec.kf_levels(), spec.kf_tag()), (spec.NF4, spec.nf4_tag())):
        pk, sc = rtn.lut4(w, levels)
        assert pk.shape == (2, 32, 32) and sc.dtype == np.float16 and sc.shape == (2, 32, 2)
        deq = spec.lut4_g128_exact(pk, sc, tag)
        assert rtn.rel_err(w, deq) < 0.15, rtn.rel_err(w, deq)
        # every code is the nearest level for the stored scale
        lev = np.asarray(levels, np.float32)
        s = np.repeat(sc.astype(np.float32) * 8, 128, -1)
        best = np.abs(w[..., None] / s[..., None] - lev).argmin(-1)
        got = spec.unpack(pk, 4)
        d_best = np.abs(lev[best] - w / s)
        d_got = np.abs(lev[got] - w / s)
        assert np.allclose(d_best, d_got, atol=1e-6)
    lo, hi, sc = rtn.int6(w)
    deq = spec.int6_g128(lo, hi, sc)
    assert rtn.rel_err(w, deq) < 0.03, rtn.rel_err(w, deq)
    x = (rng.standard_normal((5, 128)) * 0.1).astype(np.float32)
    rows = rtn.ngram_rows(x)
    back = spec.ngram_rows(rows, 128)
    s = rows[:, 128:].copy().view(np.float16).astype(np.float32)
    assert (np.abs(back - x) <= s * 0.5 + 1e-7).all()


# ---------------------------------------------------------------- R2: base manifest + delta reuse on a tiny Qwen4
Q4P = "model.language_model."


def tiny_q4_bf16(d, rng, drop=(), change=None, extra=None):
    """a tiny Qwen4-layout BF16 checkpoint (TinyQ4 dims, the official names: fused experts, MTP, PLE, n-gram)"""
    E, H, I_ = 4, 256, 128
    ts = {"lm_head.weight": _bfr(rng, (16, H)), Q4P + "embed_tokens.weight": _bfr(rng, (16, H)),
          Q4P + "norm.weight": _bfr(rng, (H,)), "model.visual.blocks.0.attn.qkv.weight": _bfr(rng, (8, 8))}
    for L in range(2):
        pre = f"{Q4P}layers.{L}."
        ts[pre + "mlp.experts.gate_up_proj"] = _bfr(rng, (E, 2 * I_, H))
        ts[pre + "mlp.experts.down_proj"] = _bfr(rng, (E, H, I_))
        for nm, shp in (("gate_proj", (I_, H)), ("up_proj", (I_, H)), ("down_proj", (H, I_))):
            ts[f"{pre}mlp.shared_expert.{nm}.weight"] = _bfr(rng, shp)
        ts[pre + "mlp.gate.weight"] = _bfr(rng, (E, H))
        ts[pre + "input_layernorm.weight"] = _bfr(rng, (H,))
        if L == 0:
            for c, shp in (("in_proj_qkv", (512, H)), ("in_proj_z", (256, H)), ("out_proj", (H, 256))):
                ts[f"{pre}linear_attn.{c}.weight"] = _bfr(rng, shp)
            ts[pre + "linear_attn.A_log"] = _bfr(rng, (2,))
        else:
            for c, shp in (("q_proj", (512, H)), ("k_proj", (256, H)), ("v_proj", (256, H)), ("o_proj", (H, 256))):
                ts[f"{pre}self_attn.{c}.weight"] = _bfr(rng, shp)
            ts[pre + "ple.key_proj.weight"] = _bfr(rng, (1024, H))
            ts[pre + "ple.value_proj.weight"] = _bfr(rng, (H, H))
            ts[pre + "ple.ple_embedding.layer_multipliers"] = np.arange(3, dtype=np.int64)
            for i in range(128):
                ts[f"{pre}ple.ple_embedding.ngram_embedding.shard_{i}.weight"] = _bfr(rng, (8, 128))
    m = "mtp.layers.0."
    ts[m + "mlp.experts.gate_up_proj"] = _bfr(rng, (E, 2 * I_, H))
    ts[m + "mlp.experts.down_proj"] = _bfr(rng, (E, H, I_))
    for nm, shp in (("gate_proj", (I_, H)), ("up_proj", (I_, H)), ("down_proj", (H, I_))):
        ts[f"{m}mlp.shared_expert.{nm}.weight"] = _bfr(rng, shp)
    for c, shp in (("q_proj", (512, H)), ("k_proj", (256, H)), ("v_proj", (256, H)), ("o_proj", (H, 256))):
        ts[f"{m}self_attn.{c}.weight"] = _bfr(rng, shp)
    ts["mtp.fc_hidden.weight"] = _bfr(rng, (H, H))
    ts["mtp.norm.weight"] = _bfr(rng, (H,))
    for k in [k for k in ts if k.startswith(tuple(drop))]:
        del ts[k]
    if change:
        change(ts)
    ts.update(extra or {})
    write_src(d, ts, TINY_Q4)
    os.makedirs(os.path.join(d, "tokenizer-compat"), exist_ok=True)
    open(os.path.join(d, "tokenizer-compat", "tokenizer.json"), "w").write('{"tok": 1}')
    open(os.path.join(d, "generation_config.json"), "w").write('{"eos_token_id": 1}')


def _bfr(rng, shape):
    return (st.f32_to_bf16((rng.standard_normal(shape) * 0.02).astype(np.float32)), "BF16")


def _tpack(u, bits):
    """test-local packer, written from the format rule (field j of word c = column (32 / bits) c + j, LSB first),
    apart from spec.pack / rtn"""
    per = 32 // bits
    v = np.asarray(u, np.uint64).reshape(*u.shape[:-1], u.shape[-1] // per, per)
    w = np.zeros(v.shape[:-1], np.uint64)
    for j in range(per):
        w = w + (v[..., j] << np.uint64(bits * j))
    return w.astype(np.uint32).view(np.int32)


def _tq(w, fmt, sdt="F16"):
    """test-local plain absmax RTN per group of 128 (no clip search): the stand-in for an official checkpoint's
    calibrated codes, independent of the writers under test -> {suffix: array or (array, dtype)}"""
    g = w.reshape(*w.shape[:-1], w.shape[-1] // 128, 128).astype(np.float32)
    amax = np.abs(g).max(-1, keepdims=True)
    if fmt == "int4":
        s = amax / np.float32(7)
        if sdt == "F16":
            ss = s.astype(np.float16)
            sv = ss.astype(np.float32)
        else:
            ss = st.f32_to_bf16(s)
            sv = st.bf16_to_f32(ss)
        q = np.clip(np.rint(g / np.where(sv > 0, sv, 1)), -8, 7)
        return {".weight_packed": _tpack((q + 8).reshape(w.shape), 4),
                ".weight_scale": ss[..., 0] if sdt == "F16" else (ss[..., 0], "BF16")}
    if fmt in ("kf", "nf4"):
        lev = spec.kf_levels() if fmt == "kf" else np.array(spec.NF4)
        h = (amax / np.float32(8)).astype(np.float16)
        s = h.astype(np.float32) * 8
        c = np.abs(g[..., None] / np.where(s > 0, s, 1)[..., None] - lev).argmin(-1)
        return {".weight_packed": _tpack(c.reshape(w.shape), 4), ".weight_scale": h[..., 0]}
    if fmt == "int6":
        h = (amax / np.float32(31)).astype(np.float16)
        s = h.astype(np.float32)
        c = (np.clip(np.rint(g / np.where(s > 0, s, 1)), -32, 31) + 32).astype(np.uint8).reshape(w.shape)
        return {".weight_packed": _tpack(c & 15, 4), ".weight_hi": _tpack(c >> 4, 2), ".weight_scale": h[..., 0]}
    raise ValueError(fmt)


def _tngram(x):
    s = (np.abs(x).max(1) / np.float32(127)).astype(np.float16)
    q = np.clip(np.rint(x / np.where(s > 0, s.astype(np.float32), 1)[:, None]), -127, 127).astype(np.int8)
    return np.concatenate([q.view(np.uint8), s.view(np.uint8).reshape(-1, 2)], 1)


FMT_OF = {"qwen4:a-kf": "kf", "qwen4:a-nf4": "nf4", "qwen4:a-int6": "int6", "qwen4:a": "a", "qwen4:b": "b"}


def tiny_q4_official(src, base, fmt="kf", dflash=False):
    """an official-layout checkpoint made from the tiny BF16 source by the test-local quantizer (_tq): kf / nf4 /
    int6 experts with the BF16 shared expert and PLE (A-KF / A-NF4 / A-INT6), "a" (INT4 experts, INT4 shared expert
    and PLE k / v), "b" (a + INT4 GDN / QSA with BF16 scales)"""
    os.makedirs(base)
    S = st.Source(src)
    raw = lambda k: (S.get(k), S.dtype(k))  # noqa: E731
    f32 = lambda k: st.bf16_to_f32(S.get(k))  # noqa: E731
    ex_fmt = {"a": "int4", "b": "int4"}.get(fmt, fmt)
    st.save_file({k: raw(k) for k in ("lm_head.weight", Q4P + "embed_tokens.weight", Q4P + "norm.weight",
                                      "model.visual.blocks.0.attn.qkv.weight")}, os.path.join(base, "base.safetensors"))
    for L in range(2):
        pre = f"{Q4P}layers.{L}."
        qd = {}  # dense tensors stored quantized: base name -> scale dtype
        if fmt in ("a", "b"):
            qd[pre + "mlp.shared_expert.down_proj"] = "F16"
            if L == 1:
                qd.update({pre + "ple.key_proj": "BF16", pre + "ple.value_proj": "BF16"})
        if fmt == "b":
            for c in (("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj") if L == 0 else
                      ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")):
                qd[pre + c] = "BF16"
        skip = {b + ".weight" for b in qd}
        if fmt in ("a", "b"):
            skip |= {pre + "mlp.shared_expert.gate_proj.weight", pre + "mlp.shared_expert.up_proj.weight"}
        lay = {k: raw(k) for k in S.where if k.startswith(pre) and ".mlp.experts." not in k and "ngram" not in k
               and k not in skip}
        for b, sdt in qd.items():
            lay.update({b + k: v for k, v in _tq(f32(b + ".weight"), "int4", sdt).items()})
        if fmt in ("a", "b"):
            gu = np.concatenate([f32(pre + "mlp.shared_expert.gate_proj.weight"), f32(pre + "mlp.shared_expert.up_proj.weight")])
            lay.update({pre + "mlp.shared_expert.gate_up_proj" + k: v for k, v in _tq(gu, "int4").items()})
        st.save_file(lay, os.path.join(base, f"layer-{L:02d}.safetensors"), metadata={"format": "pt"})
        ex = {}
        if ex_fmt in ("kf", "nf4"):
            ex[pre + f"mlp.experts.{ex_fmt}_levels"] = (spec.kf_tag() if ex_fmt == "kf" else spec.nf4_tag()).view(np.float16)
        for nm in ("gate_up_proj", "down_proj"):
            ex.update({pre + "mlp.experts." + nm + k: v for k, v in _tq(f32(pre + "mlp.experts." + nm), ex_fmt).items()})
        st.save_file(ex, os.path.join(base, f"experts-{L:02d}.safetensors"), metadata={"format": "pt"})
    m = "mtp.layers.0."
    gu, dn = S.get(m + "mlp.experts.gate_up_proj"), S.get(m + "mlp.experts.down_proj")
    mt = {k: raw(k) for k in S.where if k.startswith("mtp.") and ".mlp.experts." not in k}
    for e in range(4):
        mt[f"{m}mlp.experts.{e}.gate_proj.weight"] = (gu[e, :128].copy(), "BF16")
        mt[f"{m}mlp.experts.{e}.up_proj.weight"] = (gu[e, 128:].copy(), "BF16")
        mt[f"{m}mlp.experts.{e}.down_proj.weight"] = (dn[e].copy(), "BF16")
    st.save_file(mt, os.path.join(base, "mtp.safetensors"))
    m4 = {k: raw(k) for k in ("mtp.norm.weight",)}
    for nm in ("gate_up_proj", "down_proj"):
        m4.update({m + "mlp.experts." + nm + k: v for k, v in _tq(f32(m + "mlp.experts." + nm), "int4").items()})
    gs = np.concatenate([f32(m + "mlp.shared_expert.gate_proj.weight"), f32(m + "mlp.shared_expert.up_proj.weight")])
    m4.update({m + "mlp.shared_expert.gate_up_proj" + k: v for k, v in _tq(gs, "int4").items()})
    m4.update({m + "mlp.shared_expert.down_proj" + k: v for k, v in _tq(f32(m + "mlp.shared_expert.down_proj.weight"),
                                                                        "int4").items()})
    for b in [m + "self_attn." + c for c in ("q_proj", "k_proj", "v_proj", "o_proj")] + ["mtp.fc_hidden"]:
        m4.update({b + k: v for k, v in _tq(f32(b + ".weight"), "int4", "BF16").items()})
    st.save_file(m4, os.path.join(base, "mtp-int4.safetensors"))
    ng = {}
    for i in range(128):
        ng[f"{Q4P}layers.1.ple.ple_embedding.ngram_q8.shard_{i}"] = _tngram(
            f32(f"{Q4P}layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"))
    st.save_file(ng, os.path.join(base, "ngram_int8.safetensors"))
    S.close()
    json.dump(dict(TINY_Q4, qengine_checkpoint="bpx03/tiny-official@1", qengine_quant_calibrated={"experts_gptq": True}),
              open(os.path.join(base, "config.json"), "w"))
    np.arange(70000, dtype=np.int32).tofile(os.path.join(base, "token_rank.bin"))
    np.zeros(2 * 4, np.float32).tofile(os.path.join(base, "expert_prior.bin"))
    open(os.path.join(base, "tokenizer.json"), "w").write('{"tok": 1}')
    if dflash:
        os.makedirs(os.path.join(base, "dflash2"))
        st.save_file({"x": np.arange(8, dtype=np.float32)}, os.path.join(base, "dflash2", "model.safetensors"))
        open(os.path.join(base, "dflash2", "config.json"), "w").write("{}")


def _q4(fn):
    old = qconv.FAMILY_OF_TYPE
    qconv.FAMILY_OF_TYPE = (("qwen4_moe", TinyQ4),)
    try:
        return fn()
    finally:
        qconv.FAMILY_OF_TYPE = old


def _tensor_files(d):
    return sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))


@case
def delta_self_test_and_fast_mode():
    with tempfile.TemporaryDirectory() as td:
        src, base = os.path.join(td, "src"), os.path.join(td, "base")
        tiny_q4_bf16(src, np.random.default_rng(7))
        tiny_q4_official(src, base)
        man_p = os.path.join(td, "man.json")
        man = qconv.build_manifest(base, src, "qwen4:a-kf", man_p, source_id="org/tiny-bf16", log=lambda *a: None)
        assert man["files"]["experts-01.safetensors"]["tensors"][Q4P + "layers.1.mlp.experts.gate_up_proj.weight_packed"]["kind"] == "q"
        opts = {"base": base, "manifest": man_p, "workers": 2, "hash_workers": 2}
        # 1) the base BF16 itself -> the official files byte for byte (clones, then a full tensor-level rebuild)
        for i, extra in enumerate(({}, {"rebuild": True})):
            P = _q4(lambda: qconv.make_plan(src, None, "auto", dict(opts, **extra)))
            assert not P.refusals and P.mode == "fast" and P.target == "qwen4:a-kf", P.refusals
            assert all(set(c["note"].split(", ")) <= {f"reused-official {c['count']}"} | {"format tag 2"}
                       or "reused-official" in c["note"] and "requantized" not in c["note"]
                       and "passthrough-source" not in c["note"] for c in P.classes), [c["note"] for c in P.classes]
            out = os.path.join(td, f"self{i}")
            rec = qconv.convert(P, out, dict(opts, **extra), log=lambda *a: None)
            assert _tensor_files(out) == _tensor_files(base)
            for f in _tensor_files(base) + ["token_rank.bin", "expert_prior.bin", "tokenizer.json"]:
                assert _sha(os.path.join(out, f)) == _sha(os.path.join(base, f)), (i, f)
            cfg = json.load(open(os.path.join(out, "config.json")))
            assert cfg["qengine_checkpoint"] != "bpx03/tiny-official@1" and "qengine_quant_calibrated" not in cfg
            assert rec["base"]["id"] == "bpx03/tiny-official@1" and rec["mode"] == "fast"
            assert rec["borrowed"]["side_files"]["token_rank.bin"] == "base"
            assert rec["borrowed"]["side_files"]["tokenizer.json"] == "source tokenizer-compat"
            R = _verify_tiny(out, full=True)
            assert not R.errors, R.errors
        # 2) a fine-tune: expert 2 of layer 1 and a norm changed, no MTP layer, no vision tower
        def change(ts):
            a = st.bf16_to_f32(ts[Q4P + "layers.1.mlp.experts.gate_up_proj"][0]).copy()
            a[2] *= 1.5
            ts[Q4P + "layers.1.mlp.experts.gate_up_proj"] = (st.f32_to_bf16(a), "BF16")
            ts[Q4P + "norm.weight"] = _bfr(np.random.default_rng(9), (256,))
        ft = os.path.join(td, "ft")
        tiny_q4_bf16(ft, np.random.default_rng(7), drop=("mtp.", "model.visual."), change=change)
        P = _q4(lambda: qconv.make_plan(ft, "qwen4:a-kf", "fast", opts))
        assert not P.refusals, P.refusals
        cls = {c["class"]: c for c in P.classes}
        assert "requantized-rtn 1" in cls["routed experts"]["note"] and "rtn-kf" in cls["routed experts"]["method"]
        assert "borrowed-base" in cls["MTP layer"]["note"] and any("MTP layer" in n for n in P.notes)
        out = os.path.join(td, "ft_out")
        qconv.convert(P, out, opts, log=lambda *a: None)
        O, B = st.Source(os.path.join(out, "experts-01.safetensors")), st.Source(os.path.join(base, "experts-01.safetensors"))
        k = Q4P + "layers.1.mlp.experts.gate_up_proj"
        po, pb = O.get(k + ".weight_packed"), B.get(k + ".weight_packed")
        assert np.array_equal(po[[0, 1, 3]], pb[[0, 1, 3]]) and not np.array_equal(po[2], pb[2])
        Sft = st.Source(ft)
        pk, sc = rtn.lut4(st.bf16_to_f32(Sft.get(k)[2]), spec.kf_levels())
        assert np.array_equal(po[2], pk) and np.array_equal(O.get(k + ".weight_scale")[2].view(np.uint16), sc.view(np.uint16))
        assert np.array_equal(O.get(k[:-len("gate_up_proj")] + "down_proj.weight_packed"),
                              B.get(k[:-len("gate_up_proj")] + "down_proj.weight_packed"))
        Ob = st.Source(os.path.join(out, "base.safetensors"))
        assert bytes(Ob.raw(Q4P + "norm.weight")) == bytes(Sft.raw(Q4P + "norm.weight"))
        for f in ("experts-00.safetensors", "mtp.safetensors", "mtp-int4.safetensors", "ngram_int8.safetensors",
                  "layer-00.safetensors"):
            assert _sha(os.path.join(out, f)) == _sha(os.path.join(base, f)), f
        for x in (O, B, Sft, Ob):
            x.close()
        R = _verify_tiny(out, full=True)
        assert not R.errors, R.errors
        # 3) --no-delta: every quantized class again; the RTN-made MTP INT4 copy and n-gram table come out the same
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, no_delta=True)))
        out = os.path.join(td, "nodelta")
        qconv.convert(P, out, dict(opts, no_delta=True), log=lambda *a: None)
        rec = json.load(open(os.path.join(out, "qengine_convert.json")))
        rq = rec["requantized_check"]  # every requantized unit decoded with the spec decoders against the source
        assert rq["routed experts"]["units"] == 16 and rq["n-gram table"]["units"] == 128 and rq["MTP layer"]["units"] >= 10, rq
        assert all(c["rel_err_max"] <= c["bound"] for c in rq.values()), rq
        Sb = st.Source(src)
        On = st.Source(os.path.join(out, "ngram_int8.safetensors"))
        k0 = Q4P + "layers.1.ple.ple_embedding.ngram_q8.shard_0"
        x = st.bf16_to_f32(Sb.get(Q4P + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"))
        back = spec.ngram_rows(On.get(k0), 128)
        sc = On.get(k0)[:, 128:].copy().view(np.float16).astype(np.float32)
        assert (np.abs(back - x) <= sc * 0.5 + 1e-7).all()
        Om = st.Source(os.path.join(out, "mtp-int4.safetensors"))
        b_ = "mtp.layers.0.mlp.experts.down_proj"
        dq = spec.int4_g128(Om.get(b_ + ".weight_packed"), Om.get(b_ + ".weight_scale"), "F16")
        assert rtn.rel_err(st.bf16_to_f32(Sb.get(b_)), dq) < 0.15
        for x_ in (Sb, On, Om):
            x_.close()
        assert _sha(os.path.join(out, "experts-00.safetensors")) != _sha(os.path.join(base, "experts-00.safetensors"))
        assert not _verify_tiny(out, full=True).errors
        # 4) refusals, nothing written
        bad = (({"extra": {Q4P + "layers.0.lora_A.weight": _bfr(np.random.default_rng(1), (2, 256))}}, "no place for"),
               ({"change": lambda ts: ts.__setitem__(Q4P + "norm.weight", np.zeros(256, np.float32))}, "cast the source"),
               ({"drop": (Q4P + "layers.0.mlp.gate.weight",)}, "missing in the source"))
        for i, (kw, needle) in enumerate(bad):
            d = os.path.join(td, f"bad{i}")
            tiny_q4_bf16(d, np.random.default_rng(7), **kw)
            P = _q4(lambda: qconv.make_plan(d, "qwen4:a-kf", "fast", opts))
            assert any(needle in r for r in P.refusals), (needle, P.refusals)
        assert "describes qwen4:a-kf" in _q4(lambda: qconv.make_plan(src, "qwen4:a", "fast", opts)).refusals[0]
        assert "needs --base" in _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", {})).refusals[0]
        with open(os.path.join(base, "token_rank.bin"), "ab"):
            pass
        st.save_file({"x": np.zeros(2, np.float32)}, os.path.join(td, "x.safetensors"))
        os.replace(os.path.join(base, "layer-00.safetensors"), os.path.join(td, "l0"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert any("layer-00.safetensors missing" in r for r in P.refusals), P.refusals
        os.replace(os.path.join(td, "l0"), os.path.join(base, "layer-00.safetensors"))
        # 5) a manifest refuses an official tensor no rule places
        st.save_file({"model.language_model.layers.0.weird.weight_packed": np.zeros((2, 2), np.int32)},
                     os.path.join(base, "zz-extra.safetensors"))
        refused(lambda: qconv.build_manifest(base, src, "qwen4:a-kf", man_p + "2", log=lambda *a: None), "no rule")
        assert not os.path.exists(man_p + "2")


@case
def cli_manifest_and_fast_convert():
    cli = os.path.join(ROOT, "tools", "qengine_convert.py")
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        src, base, out = (os.path.join(td, x) for x in ("src", "base", "out"))
        tiny_q4_bf16(src, np.random.default_rng(3))
        tiny_q4_official(src, base)
        r = subprocess.run([sys.executable, cli, "manifest", "--base", base, "--src", src, "--target", "qwen4:a",
                            "--out", os.path.join(td, "m.json")], capture_output=True, text=True)
        assert r.returncode == 2 and "refused" in r.stderr, r.stdout + r.stderr  # kf base under an INT4 target name
        r = subprocess.run([sys.executable, cli, "plan", "--src", src, "--target", "qwen4:a-kf"],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "needs --base" in r.stdout, r.stdout


# ---------------------------------------------------------------- R3: byo_r2_review fixes
def _files_equal_except(a, b, skip_tensors=()):
    """every tensor of every *.safetensors in b byte-equal in a, except the listed tensor names; headers equal"""
    for fn in _tensor_files(b):
        A_, B_ = st.Source(os.path.join(a, fn)), st.Source(os.path.join(b, fn))
        assert qdelta.header_bytes(os.path.join(a, fn)) == qdelta.header_bytes(os.path.join(b, fn)), fn
        for k in B_.where:
            if k not in skip_tensors:
                assert bytes(A_.raw(k)) == bytes(B_.raw(k)), (fn, k)
        A_.close()
        B_.close()


def _tensor_of(d, k):
    for fn in _tensor_files(d):
        S_ = st.Source(os.path.join(d, fn))
        if k in S_:
            a = S_.get(k)
            S_.close()
            return a
        S_.close()
    raise KeyError(k)


def _setup(td, fmt="kf", target="qwen4:a-kf", dflash=False, src_kw=None):
    src, base = os.path.join(td, "src"), os.path.join(td, "base")
    tiny_q4_bf16(src, np.random.default_rng(7), **(src_kw or {}))
    tiny_q4_official(src, base, fmt, dflash=dflash)
    man_p = os.path.join(td, "man.json")
    _q4(lambda: qconv.build_manifest(base, src, target, man_p, source_id="org/tiny-bf16", log=lambda *a: None))
    return src, base, man_p, {"base": base, "manifest": man_p, "workers": 2, "hash_workers": 2}


@case
def rtn_int4_ties_and_zero_groups_vs_flash_converter():
    w = np.zeros((4, 512), np.float32)
    s = np.float32(2.0 ** -6)
    w[0, :128] = (np.arange(128) % 15 - 7) * s + s / 2   # exact .5 ties at clip 1 (absmax 7.5 s -> scale 7.5 s / 7)
    w[0, 127] = 7 * s
    w[1, 128:256] = np.where(np.arange(128) % 2, 3.5, -2.5) * s
    w[2, :] = 0                                           # all-zero rows
    w[3, 256:384] = (np.arange(128) - 64) * s / 8
    for sdt in ("F16", "BF16"):
        pk, sc = rtn.int4(w, sdt)
        dq = spec.int4_g128(pk, sc, sdt)
        assert np.isfinite(dq).all() and (dq[2] == 0).all()
        assert (spec.unpack(pk, 4)[2] == 8).all()         # zero group: code 8 (q = 0)
    try:
        import torch
        import importlib
        cfn = importlib.import_module("convert_flash_next")
    except ImportError:
        print("     (torch not installed: ties / zero groups not compared with tools/convert_flash_next.py)")
        return
    for sdt, td_ in (("F16", torch.float16), ("BF16", torch.bfloat16)):
        q, s_, _ = cfn.rtn_int4(torch.from_numpy(w.copy()), td_)
        pk, sc = rtn.int4(w, sdt)
        assert np.array_equal(q.numpy(), pk), sdt
        ref = s_.numpy() if sdt == "F16" else s_.view(torch.int16).numpy().view(np.uint16)
        assert np.array_equal(ref.view(np.uint16), sc.view(np.uint16)), sdt


@case
def rtn_refuses_nonfinite_and_kf_zero_tie():
    w = (np.random.default_rng(1).standard_normal((2, 128)) * 0.02).astype(np.float32)
    for bad in (np.nan, np.inf):
        x = w.copy()
        x[1, 5] = bad
        for f in (lambda: rtn.int4(x), lambda: rtn.lut4(x, spec.kf_levels()), lambda: rtn.int6(x),
                  lambda: rtn.ngram_rows(x)):
            try:
                f()
            except ValueError as ex:
                assert "NaN / Inf" in str(ex)
            else:
                raise AssertionError("not refused")
    x = w.copy()
    x[0, :10] = 0
    pk, sc = rtn.lut4(x, spec.kf_levels())
    assert (spec.unpack(pk, 4)[0, :10] == 8).all()       # an exact 0 -> +m0 (level 8), not -m0 (N1)


@case
def delta_targets_a_int6_b_nf4_vs_spec():
    """every fast-mode target layout: self-test byte for byte, one changed unit per quantized class requantized in
    the base's own format and decoded with the spec decoders, every other unit byte-identical"""
    E1 = Q4P + "layers.1.mlp.experts.gate_up_proj"
    for target, fmt in FMT_OF.items():
        with tempfile.TemporaryDirectory() as td:
            src, base, man_p, opts = _setup(td, fmt, target)
            P = _q4(lambda: qconv.make_plan(src, target, "fast", opts))
            assert not P.refusals, (target, P.refusals)
            out = os.path.join(td, "self")
            _q4(lambda: qconv.convert(P, out, opts, log=lambda *a: None))
            _files_equal_except(out, base)
            assert not _verify_tiny(out, full=True).errors, target
            changed = [E1]
            if fmt in ("a", "b"):
                changed += [Q4P + "layers.0.mlp.shared_expert.gate_proj.weight", Q4P + "layers.1.ple.key_proj.weight"]
            if fmt == "b":
                changed += [Q4P + "layers.0.linear_attn.in_proj_qkv.weight", Q4P + "layers.1.self_attn.q_proj.weight"]

            def change(ts):
                for k in changed:
                    a = st.bf16_to_f32(ts[k][0]).copy()
                    if k == E1:
                        a[2] *= 1.5
                    else:
                        a *= 1.25
                    ts[k] = (st.f32_to_bf16(a), "BF16")
            ft = os.path.join(td, "ft")
            tiny_q4_bf16(ft, np.random.default_rng(7), change=change)
            P = _q4(lambda: qconv.make_plan(ft, target, "fast", opts))
            assert not P.refusals, P.refusals
            out = os.path.join(td, "ft_out")
            rec = _q4(lambda: qconv.convert(P, out, opts, log=lambda *a: None))
            qb = {E1}
            qb |= {k[:-len(".weight")] if not k.endswith("gate_proj.weight") else
                   k[:-len("gate_proj.weight")] + "gate_up_proj" for k in changed[1:]}
            skip = {b + s_ for b in qb for s_ in (".weight_packed", ".weight_scale", ".weight_hi")}
            _files_equal_except(out, base, skip)
            Sf = st.Source(ft)
            ex_fmt = {"a": "int4", "b": "int4"}.get(fmt, fmt)
            for b in sorted(qb):
                pk_o, pk_b = _tensor_of(out, b + ".weight_packed"), _tensor_of(base, b + ".weight_packed")
                sc_o = _tensor_of(out, b + ".weight_scale")
                if b == E1:
                    assert np.array_equal(pk_o[[0, 1, 3]], pk_b[[0, 1, 3]]) and not np.array_equal(pk_o[2], pk_b[2])
                    w = st.bf16_to_f32(Sf.get(b)[2])
                    pk, sc = pk_o[2], sc_o[2]
                    if ex_fmt == "int6":
                        hi_o, hi_b = _tensor_of(out, b + ".weight_hi"), _tensor_of(base, b + ".weight_hi")
                        assert np.array_equal(hi_o[[0, 1, 3]], hi_b[[0, 1, 3]])
                        dq = spec.int6_g128(pk, hi_o[2], sc)
                    elif ex_fmt in ("kf", "nf4"):
                        dq = spec.lut4_g128(pk, sc, spec.kf_tag() if ex_fmt == "kf" else spec.nf4_tag())
                    else:
                        dq = spec.int4_g128(pk, sc, "F16")
                    bound = 0.05 if ex_fmt == "int6" else 0.2
                else:
                    assert not np.array_equal(pk_o, pk_b), b
                    if b.endswith("gate_up_proj"):
                        w = np.concatenate([st.bf16_to_f32(Sf.get(b[:-len("gate_up_proj")] + x + ".weight"))
                                            for x in ("gate_proj", "up_proj")])
                    else:
                        w = st.bf16_to_f32(Sf.get(b + ".weight"))
                    sdt = "F16" if ".shared_expert." in b else "BF16"
                    assert (sc_o.dtype == np.float16) == (sdt == "F16"), b
                    dq = spec.int4_g128(pk_o, sc_o, sdt)
                    bound = 0.2
                assert rtn.rel_err(w, dq) < bound, (target, b, rtn.rel_err(w, dq))
            Sf.close()
            rq = rec["requantized_check"]
            assert sum(c["units"] for c in rq.values()) == len(qb), (target, rq)
            assert not _verify_tiny(out, full=True).errors, target


@case
def delta_per_expert_and_text_only_sources():
    """a per-expert BF16 layout and a text-only save (model.layers.*) read as the official names (review L8)"""
    def per_expert(ts):
        for L in range(2):
            pre = f"{Q4P}layers.{L}.mlp.experts."
            gu, dn = ts.pop(pre + "gate_up_proj")[0], ts.pop(pre + "down_proj")[0]
            for e in range(4):
                ts[f"{pre}{e}.gate_proj.weight"] = (gu[e, :128].copy(), "BF16")
                ts[f"{pre}{e}.up_proj.weight"] = (gu[e, 128:].copy(), "BF16")
                ts[f"{pre}{e}.down_proj.weight"] = (dn[e].copy(), "BF16")

    def text_only(ts):
        for k in [k for k in ts if k.startswith(Q4P)]:
            ts["model." + k[len(Q4P):]] = ts.pop(k)
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        for i, ch in enumerate((per_expert, text_only)):
            d = os.path.join(td, f"v{i}")
            tiny_q4_bf16(d, np.random.default_rng(7), change=ch)
            P = _q4(lambda: qconv.make_plan(d, "qwen4:a-kf", "fast", opts))
            assert not P.refusals, P.refusals
            assert any("per-expert" in n or "text-only" in n for n in P.notes), P.notes
            cls = {c["class"]: c for c in P.classes}
            assert "requantized" not in cls["routed experts"]["note"], cls["routed experts"]["note"]
            out = os.path.join(td, f"o{i}")
            _q4(lambda: qconv.convert(P, out, opts, log=lambda *a: None))
            _files_equal_except(out, base)
        # a manifest built from a per-expert source equals the fused one's units
        d = os.path.join(td, "v0")
        man2 = _q4(lambda: qconv.build_manifest(base, d, "qwen4:a-kf", os.path.join(td, "m2.json"), log=lambda *a: None))
        assert man2["units"] == json.load(open(man_p))["units"]

        # one changed expert in the per-expert layout: only it is requantized
        def pe_change(ts):
            per_expert(ts)
            k = f"{Q4P}layers.1.mlp.experts.2.up_proj.weight"
            ts[k] = (st.f32_to_bf16(st.bf16_to_f32(ts[k][0]) * 1.5), "BF16")
        d = os.path.join(td, "v2")
        tiny_q4_bf16(d, np.random.default_rng(7), change=pe_change)
        P = _q4(lambda: qconv.make_plan(d, "qwen4:a-kf", "fast", opts))
        assert "requantized-rtn 1" in {c["class"]: c for c in P.classes}["routed experts"]["note"]


@case
def delta_base_checks_and_side_files():
    """M1 base sha256 / id, M2 NaN refused, M4 tokenizer group, M6 manifest paths, L5 DFlash2, L7 half units,
    L11 context length, N3 --requant names, N4 format_version, N6 marker-less partial"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td, dflash=True)
        man = json.load(open(man_p))
        assert man["dflash2"]["where"] == "dflash2/" and man["base"]["config_id"] == "bpx03/tiny-official@1"
        # L5: the drafter is copied and recorded
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert not P.refusals and "DFlash2" in P.borrowed["drafter"], P.borrowed
        assert "equal to the manifest's" in P.borrowed["base"]["check"]
        out = os.path.join(td, "o")
        rec = _q4(lambda: qconv.convert(P, out, opts, log=lambda *a: None))
        assert _sha(os.path.join(out, "dflash2", "model.safetensors")) == _sha(os.path.join(base, "dflash2", "model.safetensors"))
        assert rec["borrowed"]["drafter"]["sha256"] == man["dflash2"]["sha256"]
        # M1: a damaged file of the same size and header -> refused; --trust-base skips the hash; another id -> refused
        p0 = os.path.join(base, "experts-00.safetensors")
        keep = open(p0, "rb").read()
        with open(p0, "r+b") as f:
            f.seek(len(keep) - 64)
            f.write(b"\0" * 64)
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert any("experts-00.safetensors: sha256 differs" in r for r in P.refusals), P.refusals
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, trust_base=True)))
        assert not P.refusals and "trust-base" in P.borrowed["base"]["check"], P.refusals
        open(p0, "wb").write(keep)
        cfgp = os.path.join(base, "config.json")
        c0 = open(cfgp).read()
        json.dump(dict(json.loads(c0), qengine_checkpoint="bpx03/tiny-official@2"), open(cfgp, "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert any("another release" in r for r in P.refusals), P.refusals
        open(cfgp, "w").write(c0)
        # M2: a NaN in a changed expert -> refused by name, nothing written
        def nan(ts):
            a = st.bf16_to_f32(ts[Q4P + "layers.0.mlp.experts.down_proj"][0]).copy()
            a[1, 3, 4] = np.nan
            ts[Q4P + "layers.0.mlp.experts.down_proj"] = (st.f32_to_bf16(a), "BF16")
        d = os.path.join(td, "nan")
        tiny_q4_bf16(d, np.random.default_rng(7), change=nan)
        P = _q4(lambda: qconv.make_plan(d, "qwen4:a-kf", "fast", opts))
        assert any("layers.0.mlp.experts.down_proj#1: NaN / Inf" in r for r in P.refusals), P.refusals
        # L7: half of a unit (the MTP shared expert's gate without its up) -> refused by name
        d = os.path.join(td, "half")
        tiny_q4_bf16(d, np.random.default_rng(7), drop=("mtp.layers.0.mlp.shared_expert.up_proj",))
        P = _q4(lambda: qconv.make_plan(d, "qwen4:a-kf", "fast", opts))
        assert any("only part of one unit" in r and "up_proj.weight (missing)" in r for r in P.refusals), P.refusals
        # M4: a source tokenizer group with the template in tokenizer_config.json; L11: a longer context
        d = os.path.join(td, "tok")
        tc = dict(TINY_Q4["text_config"], max_position_embeddings=524288)
        tiny_q4_bf16(d, np.random.default_rng(7))
        json.dump(dict(TINY_Q4, text_config=tc), open(os.path.join(d, "config.json"), "w"))
        open(os.path.join(d, "tokenizer.json"), "w").write('{"tok": 2}')
        json.dump({"chat_template": "{{ 'ft template' }}"}, open(os.path.join(d, "tokenizer_config.json"), "w"))
        open(os.path.join(base, "chat_template.jinja"), "w").write("base template")
        P = _q4(lambda: qconv.make_plan(d, "qwen4:a-kf", "fast", opts))
        assert not P.refusals and any("max_position_embeddings 524288" in n for n in P.notes), P.notes
        out = os.path.join(td, "tok_out")
        rec = _q4(lambda: qconv.convert(P, out, opts, log=lambda *a: None))
        assert open(os.path.join(out, "chat_template.jinja")).read() == "{{ 'ft template' }}"
        assert open(os.path.join(out, "tokenizer.json")).read() == '{"tok": 2}'
        sf = rec["borrowed"]["side_files"]
        assert sf["tokenizer.json"] == "source" and sf["chat_template.jinja"].startswith("source tokenizer_config.json")
        assert sf["generation_config.json"] == "source" and sf["token_rank.bin"] == "base"
        assert json.load(open(os.path.join(out, "config.json")))["text_config"]["max_position_embeddings"] == 524288
        # a source without any tokenizer: the base's whole group, listed as from another checkpoint
        d = os.path.join(td, "notok")
        tiny_q4_bf16(d, np.random.default_rng(7))
        import shutil as sh_
        sh_.rmtree(os.path.join(d, "tokenizer-compat"))
        P = _q4(lambda: qconv.make_plan(d, "qwen4:a-kf", "fast", opts))
        assert P.borrowed["side_files"]["tokenizer.json"] == "base" and "chat_template.jinja" in P.borrowed["side_files"]
        assert any("from another checkpoint: side_files" in ln for ln in P.lines())
        # N3: a --requant typo
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, requant=["routed expert"])))
        assert any("not a class name" in r for r in P.refusals), P.refusals
        # M6 / N4: manifest paths and format version
        for bad, needle in (({"../../x.safetensors": {}}, "plain names"), ({"/abs.safetensors": {}}, "plain names"),
                            ({"C:\\x.safetensors": {}}, "plain names"), ({"a.txt": {}}, "plain names")):
            json.dump(dict(man, files=bad), open(os.path.join(td, "bad.json"), "w"))
            refused(lambda: qdelta.load_manifest(os.path.join(td, "bad.json")), needle)
        json.dump(dict(man, format_version=99), open(os.path.join(td, "bad.json"), "w"))
        refused(lambda: qdelta.load_manifest(os.path.join(td, "bad.json")), "format_version")
        # N6: a complete, marker-less partial of ours is removed by the next run
        o2 = os.path.join(td, "o2")
        os.makedirs(o2 + ".partial")
        json.dump({"tool": "qengine-convert r3"}, open(os.path.join(o2 + ".partial", "qengine_convert.json"), "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        _q4(lambda: qconv.convert(P, o2, opts, log=lambda *a: None))
        assert os.path.isdir(o2) and not os.path.exists(o2 + ".partial")


@case
def verify_full_decodes_every_expert():
    """review M3: a NaN scale in an expert beyond the sampled slice is found by --full"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        qconv._write_index(base, json.load(open(man_p)))
        p = os.path.join(base, "experts-01.safetensors")
        S_ = st.Source(p)
        ts = {k: (S_.get(k), S_.dtype(k)) for k in S_.where}
        S_.close()
        k = Q4P + "layers.1.mlp.experts.down_proj.weight_scale"
        a = ts[k][0].copy()
        a[3, 200, 0] = np.float16(np.nan)
        ts[k] = (a, "F16")
        st.save_file(ts, p)
        assert not _verify_tiny(base).errors, _verify_tiny(base).errors  # the sampled check misses expert 3
        assert any("full decode" in e for e in _verify_tiny(base, full=True).errors)


# ---------------------------------------------------------------- R3: LoRA merge
from qformats import lora as qlora, srcview  # noqa: E402

LP = "base_model.model."


def _adapter(d, cfg, tensors):
    os.makedirs(d, exist_ok=True)
    base_cfg = {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "use_rslora": False, "use_dora": False,
                "fan_in_fan_out": False, "lora_bias": False, "rank_pattern": {}, "alpha_pattern": {},
                "target_modules": [], "target_parameters": None, "modules_to_save": None}
    base_cfg.update(cfg)
    json.dump(base_cfg, open(os.path.join(d, "adapter_config.json"), "w"))
    st.save_file(tensors, os.path.join(d, "adapter_model.safetensors"), metadata={"format": "pt"})


def _ou_like(d, rng, r=2, scale_b=0.5):
    """an adapter laid out like the public OpenUncensored Qwen4 LoRA: linear_attn.out_proj, shared_expert.down_proj,
    self_attn.o_proj (plain) and the fused experts.down_proj (target_parameters), F32"""
    t, tm = {}, []
    for L, mods in ((0, ("linear_attn.out_proj", "mlp.shared_expert.down_proj")), (1, ("self_attn.o_proj",))):
        for m in mods:
            n = f"{Q4P}layers.{L}.{m}"
            out_, in_ = (256, 256) if "shared" not in m else (256, 128)
            t[f"{LP}{n}.lora_A.weight"] = (rng.standard_normal((r, in_)) * 0.05).astype(np.float32)
            t[f"{LP}{n}.lora_B.weight"] = (rng.standard_normal((out_, r)) * scale_b).astype(np.float32)
            tm.append(n)
    n = f"{Q4P}layers.1.mlp.experts"
    t[f"{LP}{n}.lora_A.weight"] = (rng.standard_normal((r * 4, 128)) * 0.05).astype(np.float32)
    t[f"{LP}{n}.lora_B.weight"] = (rng.standard_normal((256, r * 4)) * scale_b).astype(np.float32)
    _adapter(d, {"r": r, "lora_alpha": 2 * r, "target_modules": tm, "target_parameters": [n + ".down_proj"]}, t)


def _merge_ref(src, d):
    """an independent numpy reading of the PEFT rules (layer.py: Linear B @ A, ParamWrapper (out, r, E) reshape of B),
    in fp64 -> {tensor: fp64 merged}"""
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    A_ = st.Source(os.path.join(d, "adapter_model.safetensors"))
    S_ = st.Source(src)
    out = {}
    s = cfg["lora_alpha"] / cfg["r"]
    for k in A_.where:
        if not k.endswith("lora_A.weight"):
            continue
        mod = k[len(LP):-len(".lora_A.weight")]
        a, b = A_.get(k).astype(np.float64), A_.get(k.replace("lora_A", "lora_B")).astype(np.float64)
        if mod.endswith(".mlp.experts"):
            w = st.bf16_to_f32(S_.get(mod + ".down_proj")).astype(np.float64)
            E, r = w.shape[0], a.shape[0] // w.shape[0]
            for e in range(E):
                w[e] += s * np.einsum("or,ri->oi", b.reshape(b.shape[0], r, E)[:, :, e], a[e * r:(e + 1) * r])
            out[mod + ".down_proj"] = w
        else:
            out[mod + ".weight"] = st.bf16_to_f32(S_.get(mod + ".weight")).astype(np.float64) + s * (b @ a)
    A_.close()
    S_.close()
    return out


@case
def lora_f64_to_bf16_rounds_once():
    one, nxt = np.float64(1.0), np.float64(1.0078125)        # adjacent bf16 values
    mid = (one + nxt) / 2                                     # a bf16 tie, exact in fp32
    x = np.array([mid, mid + 1e-12, mid - 1e-12, -(mid + 1e-12), 3.0, 1e-30], np.float64)
    got = st.bf16_to_f32(srcview.f64_to_bf16(x)).astype(np.float64)
    assert list(got[:4]) == [1.0, 1.0078125, 1.0, -1.0078125], got
    r = np.random.default_rng(3).standard_normal(10000).astype(np.float32)
    assert np.array_equal(srcview.f64_to_bf16(r.astype(np.float64)), st.f32_to_bf16(r))


@case
def lora_refusals_before_any_write():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        n = f"{Q4P}layers.0.linear_attn.out_proj"
        good = {f"{LP}{n}.lora_A.weight": np.zeros((2, 256), np.float32),
                f"{LP}{n}.lora_B.weight": np.zeros((256, 2), np.float32)}
        ng = f"{Q4P}layers.1.ple.ple_embedding.ngram_embedding.shard_3"
        cases = [
            ({"use_dora": True, "target_modules": [n]}, good, "DoRA"),
            ({"target_modules": [n]}, dict(good, **{f"{LP}{n}.lora_magnitude_vector": np.ones(256, np.float32)}), "DoRA"),
            ({"peft_type": "LOHA", "target_modules": [n]}, good, "only LoRA adapters"),
            ({"target_modules": [ng]}, {f"{LP}{ng}.lora_embedding_A": np.zeros((2, 8), np.float32),
                                        f"{LP}{ng}.lora_embedding_B": np.zeros((128, 2), np.float32)}, "n-gram table"),
            ({"target_modules": [n], "r": 4}, good, "do not fit"),
            ({"target_modules": ["other_proj"]}, good, "not one of the config's target_modules"),
            ({"target_modules": [n], "lora_bias": True}, good, "lora_bias"),
            ({"target_modules": [n], "modules_to_save": ["lm_head"]}, good, "modules_to_save"),
            ({"target_modules": [f"{Q4P}layers.0.mlp.nothing"]},
             {f"{LP}{Q4P}layers.0.mlp.nothing.lora_A.weight": np.zeros((2, 256), np.float32),
              f"{LP}{Q4P}layers.0.mlp.nothing.lora_B.weight": np.zeros((256, 2), np.float32)}, "no tensor of the base"),
        ]
        for i, (cfg, t, needle) in enumerate(cases):
            d = os.path.join(td, f"ad{i}")
            _adapter(d, cfg, t)
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
            assert any(needle in r for r in P.refusals), (needle, P.refusals)
            assert P.backend is None
        d = os.path.join(td, "pickle")
        os.makedirs(d)
        json.dump({"peft_type": "LORA"}, open(os.path.join(d, "adapter_config.json"), "w"))
        open(os.path.join(d, "adapter_model.bin"), "wb").write(b"\x80\x04N.")
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert any("pickle" in r for r in P.refusals), P.refusals
        # (review N2) the plan wrote nothing: the adapter dir as it was, no partial or output dir anywhere
        assert sorted(os.listdir(os.path.join(td, "pickle"))) == ["adapter_config.json", "adapter_model.bin"]
        assert not [f for f in os.listdir(td) if f.endswith(".partial")], os.listdir(td)


@case
def lora_merge_fast_mode_touched_units_only():
    """an OpenUncensored-like adapter (plain modules + fused experts.down_proj): merged tensors equal an independent
    numpy reading of PEFT's rules after one bf16 rounding; only the touched units change in the output"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        d = os.path.join(td, "ad")
        _ou_like(d, np.random.default_rng(4))
        o = dict(opts, lora=d, lora_id="org/tiny-lora@1")
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", o))
        assert not P.refusals, P.refusals
        cls = {c["class"]: c for c in P.classes}
        assert cls["LoRA merge (PEFT)"]["count"] == 4, cls["LoRA merge (PEFT)"]
        assert "requantized-rtn 4" in cls["routed experts"]["note"], cls["routed experts"]["note"]
        assert "passthrough-source 3" in cls["GDN in_proj_qkv / in_proj_z / out_proj"]["note"] or \
            "passthrough-source" in cls["shared expert"]["note"]
        ref = _merge_ref(src, d)
        V = srcview.View(P.backend[1]["view"])
        for k, w in ref.items():
            got = V.get(k)
            assert np.array_equal(got, srcview.f64_to_bf16(w)), k
        V.close()
        out = os.path.join(td, "out")
        rec = _q4(lambda: qconv.convert(P, out, o, log=lambda *a: None))
        assert rec["adapter"]["id"] == "org/tiny-lora@1" and "+lora:org/tiny-lora@1" in rec["checkpoint_id"]
        b = Q4P + "layers.1.mlp.experts.down_proj"
        skip = {b + ".weight_packed", b + ".weight_scale"} | {k for k in ref if not k.endswith("down_proj")}
        _files_equal_except(out, base, skip)
        for k in ref:
            if k.endswith(".weight"):
                assert np.array_equal(_tensor_of(out, k), srcview.f64_to_bf16(ref[k])), k
        pk = _tensor_of(out, b + ".weight_packed")
        sc = _tensor_of(out, b + ".weight_scale")
        assert not np.array_equal(pk, _tensor_of(base, b + ".weight_packed"))
        dq = spec.lut4_g128(pk, sc, spec.kf_tag())
        assert rtn.rel_err(st.bf16_to_f32(srcview.f64_to_bf16(ref[b])), dq) < 0.2
        assert rec["requantized_check"]["routed experts"]["units"] == 4
        assert not _verify_tiny(out, full=True).errors


@case
def lora_merge_vs_peft_oracle():
    """PEFT's own merge (merge_and_unload, fp32 model) as the oracle: plain modules, an embedding, both fused expert
    parameters (nested ParamWrappers), rsLoRA, rank_pattern / alpha_pattern; ours = bf16(PEFT fp32 merge) bit for bit"""
    try:
        import torch
        from torch import nn
        import peft
    except ImportError:
        raise Skip("torch / peft not installed: the PEFT oracle did not run (QE_REQUIRE=peft makes this a failure)",
                   "peft") from None
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        tiny_q4_bf16(src, np.random.default_rng(7))
        S_ = st.Source(src)
        names = [k for k in S_.where if k.startswith(Q4P) and "ngram" not in k and not k.endswith(".layer_multipliers")]

        class Box(nn.Module):
            pass
        root = Box()

        def mod_at(path):
            m = root
            for p in path.split("."):
                if not hasattr(m, p):
                    m.add_module(p, Box())
                m = getattr(m, p)
            return m
        for k in names:
            v = torch.from_numpy(st.bf16_to_f32(S_.get(k)).copy())
            path, par = k.rsplit(".", 1)
            if par == "weight" and v.dim() == 2 and "embed_tokens" in path:
                parent, nm = path.rsplit(".", 1)
                e = nn.Embedding(v.shape[0], v.shape[1])
                e.weight.data.copy_(v)
                mod_at(parent).add_module(nm, e)
            elif par == "weight" and v.dim() == 2:
                parent, nm = path.rsplit(".", 1)
                lin = nn.Linear(v.shape[1], v.shape[0], bias=False)
                lin.weight.data.copy_(v)
                mod_at(parent).add_module(nm, lin)
            else:
                mod_at(path).register_parameter(par, nn.Parameter(v))
        S_.close()
        root.config = {"model_type": "custom"}
        ex = f"{Q4P}layers.1.mlp.experts"
        cfgs = [
            dict(r=2, lora_alpha=2, target_modules=[f"{Q4P}layers.0.linear_attn.out_proj",
                                                    f"{Q4P}layers.1.mlp.shared_expert.down_proj",
                                                    f"{Q4P}layers.1.self_attn.o_proj"],
                 target_parameters=[ex + ".down_proj"]),
            dict(r=4, lora_alpha=8, use_rslora=True, target_modules=["o_proj", "down_proj", "embed_tokens"],
                 target_parameters=[ex + ".gate_up_proj", ex + ".down_proj"],
                 rank_pattern={"shared_expert.down_proj": 2, "experts.down_proj": 3}, alpha_pattern={"o_proj": 3}),
        ]
        for ci, kw in enumerate(cfgs):
            torch.manual_seed(ci)
            model = __import__("copy").deepcopy(root)
            pm = peft.get_peft_model(model, peft.LoraConfig(init_lora_weights=False, **kw))
            with torch.no_grad():
                for n_, p_ in pm.named_parameters():
                    if "lora_" in n_:
                        p_.mul_(0.0).add_(torch.randn_like(p_) * 0.05)
            d = os.path.join(td, f"ad{ci}")
            pm.save_pretrained(d)
            merged = pm.merge_and_unload()
            want = {k: v.detach().numpy() for k, v in merged.state_dict().items()}
            plan, info, ref = qlora.plan_adapter(d, srcview.View(src))
            assert not ref, ref
            V = srcview.View({"dir": src, "lora": plan})
            touched = n_eq = n_all = n_far = 0
            for k in names:
                if k in plan["merges"]:
                    touched += 1
                    got = V.get(k)
                    exp = st.f32_to_bf16(want[k].astype(np.float32))
                    # PEFT adds in fp32, then bf16; ours rounds the exact sum once: at most one bf16 step apart
                    dist = np.abs(got.view(np.int16).astype(np.int32) - exp.view(np.int16).astype(np.int32))
                    # where the sum cancels (|W + dW| << |W|) PEFT's fp32 error of the operands is more than one
                    # bf16 step of the tiny result: allowed when it stays within 2^-20 of |W|
                    w0 = st.bf16_to_f32(st.Source(src).get(k))
                    far = (dist > 1) & (np.abs(st.bf16_to_f32(got) - want[k]) > np.abs(w0) * 2.0 ** -20)
                    assert not far.any(), (ci, k, int(far.sum()))
                    n_far += int((dist > 1).sum())

                    n_eq += int((dist == 0).sum())
                    n_all += dist.size
                else:
                    assert bytes(V.raw(k)) == bytes(st.Source(src).raw(k)), k
            V.close()
            assert touched == len(plan["merges"]) and touched >= (4 if ci == 0 else 6), (ci, touched, sorted(plan["merges"]))
            assert n_eq >= 0.99 * n_all, (ci, n_eq, n_all)
            print(f"     PEFT oracle case {ci}: {touched} tensors, {n_eq} of {n_all} values bit-identical, {n_far} more "
                  "than one bf16 step apart (cancellation, within PEFT's fp32 error), the rest one bf16 step")
            if ci == 1:
                ks = {p["key"]: (p["r"], p["scale"]) for m in plan["merges"].values() for p in m["parts"]}
                assert ks[f"{Q4P}layers.1.mlp.shared_expert.down_proj"][0] == 2
                assert ks[ex + ".down_proj"][0] == 3 and ks[ex + ".gate_up_proj"][0] == 4
                assert abs(ks[f"{Q4P}layers.1.self_attn.o_proj"][1] - 3 / 2.0) < 1e-12  # rsLoRA: 3 / sqrt(4)


# ---------------------------------------------------------------- R4: byo_r3_review fixes
def _per_expert(ts):
    """the tiny source in the per-expert layout (experts.<e>.{gate,up,down}_proj.weight)"""
    for L in range(2):
        pre = f"{Q4P}layers.{L}.mlp.experts."
        gu, dn = ts.pop(pre + "gate_up_proj")[0], ts.pop(pre + "down_proj")[0]
        for e in range(4):
            ts[f"{pre}{e}.gate_proj.weight"] = (gu[e, :128].copy(), "BF16")
            ts[f"{pre}{e}.up_proj.weight"] = (gu[e, 128:].copy(), "BF16")
            ts[f"{pre}{e}.down_proj.weight"] = (dn[e].copy(), "BF16")


def _text_only(ts):
    for k in [k for k in ts if k.startswith(Q4P)]:
        ts["model." + k[len(Q4P):]] = ts.pop(k)


@case
def lora_config_refusals_h1_l1_l2_n3():
    """H1 residual-base inits, L1 fan_in_fan_out, L2 exclude_modules / layers_pattern, N3 rank / alpha types, unknown
    variant configs, non-finite adapter values: refused before any write; true / gaussian / eva / orthogonal pass"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        n = f"{Q4P}layers.0.linear_attn.out_proj"
        good = {f"{LP}{n}.lora_A.weight": np.zeros((2, 256), np.float32) + 0.01,
                f"{LP}{n}.lora_B.weight": np.zeros((256, 2), np.float32) + 0.01}
        nanA = dict(good)
        nanA[f"{LP}{n}.lora_A.weight"] = good[f"{LP}{n}.lora_A.weight"].copy()
        nanA[f"{LP}{n}.lora_A.weight"][1, 7] = np.inf
        bad = [({"init_lora_weights": v}, good, "changes the base weights") for v in
               ("pissa", "pissa_niter_4", "olora", "corda", "lora_ga", "loftq", "PiSSA")]
        bad += [({"loftq_config": {"loftq_bits": 4}}, good, "residual-base"),
                ({"corda_config": {"cache_file": "x"}}, good, "residual-base"),
                ({"init_lora_weights": "something_new"}, good, "not an initialisation this version knows"),
                ({"astra_config": {"x": 1}}, good, "a LoRA variant this version does not know"),
                ({"fan_in_fan_out": True}, good, "fan_in_fan_out"),
                ({"exclude_modules": ["out_proj"]}, good, "exclude_modules"),
                ({"exclude_modules": ".*linear_attn.*"}, good, "exclude_modules"),
                ({"layers_pattern": "blocks"}, good, "layers_pattern"),
                ({"r": True}, good, "positive integer rank"),
                ({"lora_alpha": "2"}, good, "lora_alpha"),
                ({"rank_pattern": {"out_proj": 0}}, good, "rank_pattern"),
                ({"layers_to_transform": "1"}, good, "layers_to_transform"),
                ({"use_xyz": True}, good, "use_xyz is set: a LoRA variant"),  # (review L8 of R4)
                ({}, nanA, "NaN / Inf in the adapter")]
        for i, (cfg, t, needle) in enumerate(bad):
            d = os.path.join(td, f"b{i}")
            _adapter(d, dict({"target_modules": [n]}, **cfg), t)
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
            assert any(needle in r for r in P.refusals), (cfg, needle, P.refusals)
            assert P.backend is None
        d = os.path.join(td, "b0")
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert any("path_initial_model_for_weight_conversion" in r for r in P.refusals), P.refusals
        # (L2) a 2-D weight targeted with target_parameters merges like a Linear
        d = os.path.join(td, "p2d")
        _adapter(d, {"target_modules": [], "target_parameters": [n + ".weight"]}, good)
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert not P.refusals, P.refusals
        for i, v in enumerate((True, False, "gaussian", "eva", "orthogonal")):
            d = os.path.join(td, f"g{i}")
            _adapter(d, {"target_modules": [n], "init_lora_weights": v, "loftq_config": {},
                         "exclude_modules": ["shared_expert"], "layers_pattern": "layers", "use_xyz": False,
                         "use_rslora": True, "use_bdlora": None}, good)
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
            assert not P.refusals, (v, P.refusals)


@case
def lora_matching_regex_layers_and_per_expert_names():
    """regex target_modules, layers_to_transform, per-expert nn.Linear LoRA names placed on expert e of the fused
    tensors (review L2, M7): merged values equal an independent fp64 reading; untouched experts keep the official
    codes; the merge does not depend on the block size"""
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        ex = f"{Q4P}layers.1.mlp.experts"
        t = {f"{LP}{ex}.2.down_proj.lora_A.weight": (rng.standard_normal((2, 128)) * 0.05).astype(np.float32),
             f"{LP}{ex}.2.down_proj.lora_B.weight": (rng.standard_normal((256, 2)) * 0.5).astype(np.float32),
             f"{LP}{ex}.1.up_proj.lora_A.weight": (rng.standard_normal((2, 256)) * 0.05).astype(np.float32),
             f"{LP}{ex}.1.up_proj.lora_B.weight": (rng.standard_normal((128, 2)) * 0.5).astype(np.float32),
             f"{LP}{Q4P}layers.1.self_attn.o_proj.lora_A.weight": (rng.standard_normal((2, 256)) * 0.05).astype(np.float32),
             f"{LP}{Q4P}layers.1.self_attn.o_proj.lora_B.weight": (rng.standard_normal((256, 2)) * 0.5).astype(np.float32)}
        d = os.path.join(td, "ad")
        _adapter(d, {"r": 2, "lora_alpha": 4, "target_modules": r".*\.(o_proj|experts\.\d+\.(down|up)_proj)"}, t)
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert not P.refusals, P.refusals
        cls = {c["class"]: c for c in P.classes}
        assert "requantized-rtn 2" in cls["routed experts"]["note"], cls["routed experts"]["note"]
        lp = P.backend[1]["view"]["lora"]
        assert lp["merges"][ex + ".down_proj"]["kind"] == "experts" and lp["merges"][ex + ".gate_up_proj"]["kind"] == "experts"
        # independent fp64 reading: expert 2 down += 2 B A; expert 1 up rows (128..256 of gate_up) += 2 B A
        S_ = st.Source(src)
        A_ = st.Source(os.path.join(d, "adapter_model.safetensors"))
        dn = st.bf16_to_f32(S_.get(ex + ".down_proj")).astype(np.float64)
        dn[2] += 2.0 * A_.get(f"{LP}{ex}.2.down_proj.lora_B.weight").astype(np.float64) @ \
            A_.get(f"{LP}{ex}.2.down_proj.lora_A.weight").astype(np.float64)
        gu = st.bf16_to_f32(S_.get(ex + ".gate_up_proj")).astype(np.float64)
        gu[1, 128:] += 2.0 * A_.get(f"{LP}{ex}.1.up_proj.lora_B.weight").astype(np.float64) @ \
            A_.get(f"{LP}{ex}.1.up_proj.lora_A.weight").astype(np.float64)
        V = srcview.View(P.backend[1]["view"])
        assert np.array_equal(V.get(ex + ".down_proj"), srcview.f64_to_bf16(dn))
        assert np.array_equal(V.get(ex + ".gate_up_proj"), srcview.f64_to_bf16(gu))
        assert V.delta_zero(ex + ".down_proj", 0) and not V.delta_zero(ex + ".down_proj", 2)
        assert not hasattr(V, "_ac")  # (review M4: no adapter cache)
        k = f"{Q4P}layers.1.self_attn.o_proj.weight"
        assert b"".join(bytes(b) for b in V.blocks(k, None, rows=3)) == b"".join(bytes(b) for b in V.blocks(k, None))
        V.close()
        S_.close()
        A_.close()
        out = os.path.join(td, "out")
        rec = _q4(lambda: qconv.convert(P, out, dict(opts, lora=d), log=lambda *a: None))
        assert rec["requantized_check"]["routed experts"]["units"] == 2
        es = rec["edit_survival"]["tensors"]
        assert set(es) == {ex + ".down_proj", ex + ".gate_up_proj"} and es[ex + ".down_proj"]["unit_index"] == [2]
        assert all(0.5 < v["proj_mean"] < 1.5 for v in es.values()), es
        # layers_to_transform [0] refuses the layer-1 tensors; a regex that misses refuses
        lst = ["o_proj", "down_proj", "up_proj"]
        for cfg, needle in (({"layers_to_transform": [0], "target_modules": lst}, "outside the config's layers_to_tr"),
                            ({"layers_to_transform": [1]}, "PEFT refuses this combination"),
                            ({"target_modules": r".*\.q_proj"}, "not one of the config's target_modules")):
            d2 = os.path.join(td, "ad2" + needle[:9].replace(" ", "_").replace("'", ""))
            _adapter(d2, dict({"r": 2, "lora_alpha": 4, "target_modules": r".*\.(o_proj|experts\.\d+\.(down|up)_proj)"},
                              **cfg), t)
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d2)))
            assert any(needle in r for r in P.refusals), (needle, P.refusals)


@case
def lora_text_only_and_per_expert_sources_gate_up_end_to_end():
    """an OU-like adapter plus a fused gate_up_proj target_parameters LoRA on a text-only and a per-expert source: the
    output equals the one from the fused source (review M7)"""
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        d = os.path.join(td, "ad")
        _ou_like(d, np.random.default_rng(4))
        cfg = json.load(open(os.path.join(d, "adapter_config.json")))
        A_ = st.Source(os.path.join(d, "adapter_model.safetensors"))
        t = {k: A_.get(k) for k in A_.where}
        A_.close()
        ex = f"{Q4P}layers.1.mlp.experts"
        # nested wrappers: down_proj (outer) and gate_up_proj (base_layer)
        t[f"{LP}{ex}.base_layer.lora_A.weight"] = (rng.standard_normal((2 * 4, 256)) * 0.05).astype(np.float32)
        t[f"{LP}{ex}.base_layer.lora_B.weight"] = (rng.standard_normal((256, 2 * 4)) * 0.5).astype(np.float32)
        cfg["target_parameters"] = [ex + ".down_proj", ex + ".gate_up_proj"]
        _adapter(d, cfg, t)
        outs = []
        for i, ch in enumerate((None, _text_only, _per_expert)):
            s_ = src if ch is None else os.path.join(td, f"s{i}")
            if ch is not None:
                tiny_q4_bf16(s_, np.random.default_rng(7), change=ch)
            P = _q4(lambda: qconv.make_plan(s_, "qwen4:a-kf", "fast", dict(opts, lora=d)))
            assert not P.refusals, (i, P.refusals)
            cls = {c["class"]: c for c in P.classes}
            assert "requantized-rtn 8" in cls["routed experts"]["note"], (i, cls["routed experts"]["note"])
            out = os.path.join(td, f"o{i}")
            rec = _q4(lambda: qconv.convert(P, out, dict(opts, lora=d), log=lambda *a: None))
            assert rec["requantized_check"]["routed experts"]["units"] == 8
            outs.append(out)
        for o in outs[1:]:
            for fn in _tensor_files(outs[0]):
                assert _sha(os.path.join(o, fn)) == _sha(os.path.join(outs[0], fn)), (o, fn)


@case
def lora_wrong_source_and_adapter_tokenizer():
    """M2: a source that differs outside the adapter is refused; L9: another base model id is noted; M3: the adapter's
    tokenizer group / template; L5: alpha changes the checkpoint id"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        d = os.path.join(td, "ad")
        _ou_like(d, np.random.default_rng(4))

        def other(ts):
            k = f"{Q4P}layers.0.mlp.experts.down_proj"
            a = st.bf16_to_f32(ts[k][0]).copy()
            a[3] *= 1.25
            ts[k] = (st.f32_to_bf16(a), "BF16")
        s2 = os.path.join(td, "s2")
        tiny_q4_bf16(s2, np.random.default_rng(7), change=other)
        P = _q4(lambda: qconv.make_plan(s2, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert any("inside and outside the adapter's tensors" in r and "layers.0.mlp.experts.down_proj#3" in r
                   for r in P.refusals), P.refusals

        # (review M8 of R4) a change inside a touched tensor (an earlier fine-tune of the same tensors): refused too
        def inside(ts):
            k = f"{Q4P}layers.1.mlp.experts.down_proj"
            a = st.bf16_to_f32(ts[k][0]).copy()
            a[3] *= 1.25
            ts[k] = (st.f32_to_bf16(a), "BF16")
        s3 = os.path.join(td, "s3")
        tiny_q4_bf16(s3, np.random.default_rng(7), change=inside)
        P = _q4(lambda: qconv.make_plan(s3, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert any("layers.1.mlp.experts.down_proj#3" in r and "not the manifest's" in r for r in P.refusals), P.refusals
        # ... while the same source without --lora is a plain fine-tune: allowed
        assert not _q4(lambda: qconv.make_plan(s3, "qwen4:a-kf", "fast", opts)).refusals
        # L9
        cfg = json.load(open(os.path.join(d, "adapter_config.json")))
        json.dump(dict(cfg, base_model_name_or_path="someone/Other-Model"), open(os.path.join(d, "adapter_config.json"), "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert not P.refusals and any("Other-Model" in n for n in P.notes), P.notes
        id1 = qconv.checkpoint_id(P, {})
        # L5: alpha 2r -> 3r: another id
        json.dump(dict(cfg, lora_alpha=6), open(os.path.join(d, "adapter_config.json"), "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert qconv.checkpoint_id(P, {}) != id1
        json.dump(cfg, open(os.path.join(d, "adapter_config.json"), "w"))
        # M3: the adapter's own tokenizer group (same vocabulary) and template
        tj = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 2, "content": "<x>"}]}
        json.dump(dict(tj, version="1.0"), open(os.path.join(src, "tokenizer-compat", "tokenizer.json"), "w"))
        json.dump(dict(tj, version="1.0", normalizer=None), open(os.path.join(d, "tokenizer.json"), "w"))
        open(os.path.join(d, "chat_template.jinja"), "wb").write(b"{{ 'adapter template' }}\n")
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert not P.refusals, P.refusals
        out = os.path.join(td, "o")
        rec = _q4(lambda: qconv.convert(P, out, dict(opts, lora=d), log=lambda *a: None))
        assert rec["borrowed"]["side_files"]["tokenizer.json"] == "adapter"
        assert open(os.path.join(out, "chat_template.jinja"), "rb").read() == b"{{ 'adapter template' }}\n"
        # another vocabulary: refused
        json.dump(dict(tj, model={"type": "BPE", "vocab": {"a": 0, "c": 1}}), open(os.path.join(d, "tokenizer.json"), "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert any("another vocabulary" in r for r in P.refusals), P.refusals
        # (review L6 of R4) same vocabulary, other merges / pre-tokenizer: refused; another decoder: a note
        for extra, refuse in (({"model": dict(tj["model"], merges=["a b"])}, True),
                              ({"pre_tokenizer": {"type": "Whitespace"}}, True),
                              ({"decoder": {"type": "ByteLevel"}}, False)):
            json.dump(dict(tj, version="1.0", **extra), open(os.path.join(d, "tokenizer.json"), "w"))
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
            if refuse:
                assert any("tokenises text differently" in r for r in P.refusals), (extra, P.refusals)
            else:
                assert not P.refusals and any("differs from the source's in decoder" in n for n in P.notes), P.notes
        # (review L7 of R4) the template the output carries is part of the checkpoint id
        json.dump(dict(tj, version="1.0"), open(os.path.join(d, "tokenizer.json"), "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        id_a = qconv.checkpoint_id(P, {})
        open(os.path.join(d, "chat_template.jinja"), "wb").write(b"{{ 'another adapter template' }}\n")
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert qconv.checkpoint_id(P, {}) != id_a
        # a template only (in tokenizer_config.json): the template is the adapter's, the tokenizer the source's
        os.remove(os.path.join(d, "tokenizer.json"))
        os.remove(os.path.join(d, "chat_template.jinja"))
        json.dump({"chat_template": "{{ 'cfg template' }}\r\n"}, open(os.path.join(d, "tokenizer_config.json"), "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        out = os.path.join(td, "o2")
        rec = _q4(lambda: qconv.convert(P, out, dict(opts, lora=d), log=lambda *a: None))
        assert rec["borrowed"]["side_files"]["chat_template.jinja"].startswith("adapter tokenizer_config.json")
        assert rec["borrowed"]["side_files"]["tokenizer.json"] == "source tokenizer-compat"
        assert open(os.path.join(out, "chat_template.jinja"), "rb").read() == b"{{ 'cfg template' }}\r\n"  # (L8 bytes)
        # N4: named templates without a default: refused with the names
        json.dump({"chat_template": [{"name": "tool_use", "template": "x"}]}, open(os.path.join(d, "tokenizer_config.json"), "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert any("none named 'default'" in r and "tool_use" in r for r in P.refusals), P.refusals


@case
def base_files_hashed_m1_l7_n5():
    """M1: every base file the output copies (config.json, tokenizer group, template, side files) is hashed against
    the manifest; a file the manifest lacks is listed unchecked; L7: a base config without the id is refused; N5:
    Windows device names in a manifest are refused"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        open(os.path.join(base, "chat_template.jinja"), "w").write("base template")
        import shutil as sh_
        sh_.rmtree(os.path.join(src, "tokenizer-compat"))
        open(os.path.join(base, "tokenizer.json"), "w").write('{"tok": 1}')
        man = _q4(lambda: qconv.build_manifest(base, src, "qwen4:a-kf", man_p, source_id="org/tiny-bf16",
                                               log=lambda *a: None))
        assert {"config.json", "chat_template.jinja", "tokenizer.json"} <= set(man["side_files"])
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert not P.refusals and P.borrowed["side_files"]["chat_template.jinja"] == "base", (P.refusals, P.borrowed)
        open(os.path.join(base, "chat_template.jinja"), "w").write("hand-edited template")
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert any("chat_template.jinja: sha256 differs" in r for r in P.refusals), P.refusals
        open(os.path.join(base, "chat_template.jinja"), "w").write("base template")
        cfgp = os.path.join(base, "config.json")
        c0 = open(cfgp).read()
        json.dump(dict(json.loads(c0), rope_theta=1.0), open(cfgp, "w"))  # same id, edited body
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert any("config.json: sha256 differs" in r for r in P.refusals), P.refusals
        j = json.loads(c0)
        j.pop("qengine_checkpoint")
        json.dump(j, open(cfgp, "w"))
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert any("has no qengine_checkpoint" in r for r in P.refusals), P.refusals
        open(cfgp, "w").write(c0)
        open(os.path.join(base, "special_tokens_map.json"), "w").write("{}")  # not in the manifest
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert not P.refusals and any("not hashed against the manifest" in n and "special_tokens_map.json" in n
                                      for n in P.notes), P.notes
        for nm in ("nul.safetensors", "CON.safetensors", "com1.x.safetensors", "a.safetensors."):
            json.dump(dict(man, files={nm: {}}), open(os.path.join(td, "bad.json"), "w"))
            refused(lambda: qdelta.load_manifest(os.path.join(td, "bad.json")), "plain names")


@case
def manifest_accepts_a_later_revision():
    """a later published revision of the official checkpoint (same size and header, other bytes in a tensor file and
    in config.json) is refused by the manifest, accepted after manifest-accept, and the earlier one stays accepted;
    the output takes the given revision's bytes; a revision with another header is refused by manifest-accept"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        fn = sorted(f for f in os.listdir(base) if f.startswith("layer-") and f.endswith(".safetensors"))[-1]
        p0, cfgp = os.path.join(base, fn), os.path.join(base, "config.json")
        keep, c0 = open(p0, "rb").read(), open(cfgp, "rb").read()
        rev2 = bytearray(keep)
        rev2[-16:] = b"\0" * 16
        assert bytes(rev2) != keep
        open(p0, "wb").write(bytes(rev2))
        open(cfgp, "wb").write(c0 + b"\n")
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", opts))
        assert any(f"{fn}: sha256 differs" in r for r in P.refusals), P.refusals
        man2 = os.path.join(td, "man2.json")
        added = qdelta.accept_revision(man_p, base, man2, label="rev 2", workers=2, log=None)
        assert set(added) == {fn, "config.json"}, added
        m2 = json.load(open(man2))
        assert m2["revisions"] == [{"label": "rev 2", "files": sorted([fn, "config.json"])}]
        assert m2["units"] == json.load(open(man_p))["units"]
        o2 = dict(opts, manifest=man2)
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", o2))
        assert not P.refusals, P.refusals
        out = os.path.join(td, "o2")
        _q4(lambda: qconv.convert(P, out, o2, log=lambda *a: None))
        assert open(os.path.join(out, fn), "rb").read() == bytes(rev2)
        assert qdelta.accept_revision(man2, base, man2, workers=2, log=None) == {}  # nothing new
        open(p0, "wb").write(keep)
        open(cfgp, "wb").write(c0)
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", o2))
        assert not P.refusals, P.refusals
        out = os.path.join(td, "o1")
        _q4(lambda: qconv.convert(P, out, o2, log=lambda *a: None))
        assert open(os.path.join(out, fn), "rb").read() == keep
        open(p0, "ab").write(b"\0" * 8)  # another size
        refused(lambda: qdelta.accept_revision(man2, base, os.path.join(td, "m3.json"), workers=2, log=None),
                "not a revision of the manifest's checkpoint")
        open(p0, "wb").write(keep)


@case
def readback_catches_a_wrong_unit_and_survival_warns():
    """M7 / L4: a writer that zeroes one group of one unit fails the run (the per-unit bound alone would pass it);
    a scale off by 4x fails it; M6: an adapter far below the RTN noise is recorded and warned about; L6: a
    passthrough of another size is refused"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        d = os.path.join(td, "ad")
        _ou_like(d, np.random.default_rng(4))
        orig = qdelta._requant
        for mode, needle in (("zero", "a group (row) with relative error"), ("scale", "x its source's largest value")):
            def bad(w, r, sdt, _m=mode):
                out = orig(w, r, sdt)
                sc = out[".weight_scale"].copy()
                if _m == "zero":
                    sc[5, 0] = 0
                else:
                    sc[5, 0] = (sc[5, 0].astype(np.float32) * 4).astype(sc.dtype)
                out[".weight_scale"] = sc
                return out
            qdelta._requant = bad
            try:
                P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
                try:
                    _q4(lambda: qconv.convert(P, os.path.join(td, "o" + mode), dict(opts, lora=d), log=lambda *a: None))
                    raise AssertionError("not failed")
                except qconv.Failed as ex:
                    assert needle in str(ex), str(ex)
            finally:
                qdelta._requant = orig
        # the global bound alone would have passed the zeroed group (one group of 2 x 256 in a 256 x 128 unit)
        w = np.random.default_rng(1).standard_normal((256, 128)).astype(np.float32)
        dq = w.copy()
        dq[5, :] = 0
        assert rtn.rel_err(w, dq) < qdelta.BOUND["kf"] and qdelta.local_check(w, dq, "kf")[0] >= 1.0
        # M6: a tiny adapter (B x 1e-4): survival recorded, warning in the notes
        d2 = os.path.join(td, "tiny")
        _ou_like(d2, np.random.default_rng(4), scale_b=1e-4)
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d2)))
        assert any("lose the official GPTQ calibration" in n for n in P.notes), P.notes
        rec = _q4(lambda: qconv.convert(P, os.path.join(td, "otiny"), dict(opts, lora=d2), log=lambda *a: None))
        c = rec["edit_survival"]["classes"]["routed experts"]
        assert c["units"] == 4 and c["noise_over_delta_mean"] > qdelta.WARN_NOISE_OVER_DELTA, c
        assert any(n.startswith("warning: routed experts") for n in rec["notes"]), rec["notes"]
        # the strong adapter carries its change
        rec = _q4(lambda: qconv.convert(_q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d))),
                                        os.path.join(td, "ostrong"), dict(opts, lora=d), log=lambda *a: None))
        c = rec["edit_survival"]["classes"]["routed experts"]
        assert c["proj_mean"] > 0.8 and not any(n.startswith("warning:") for n in rec["notes"]), (c, rec["notes"])
        # L6
        class W:
            def write(self, b, label=None):
                pass
        S_ = srcview.View(src)
        try:
            qdelta._write_pass(W(), S_, {"kind": "pass"}, [[f"{Q4P}norm.weight", None]], 10, "x")
            raise AssertionError("not refused")
        except ValueError as ex:
            assert "the official unit has 10" in str(ex)
        S_.close()


@case
def lora_per_expert_vs_peft_oracle():
    """PEFT's merge as the oracle for per-expert nn.Linear experts with a regex target and layers_to_transform
    (review M7): our fused result = bf16(PEFT fp32 merge) within one bf16 step"""
    try:
        import torch
        from torch import nn
        import peft
    except ImportError:
        raise Skip("torch / peft not installed: the per-expert PEFT oracle did not run", "peft") from None
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        tiny_q4_bf16(src, np.random.default_rng(7), change=_per_expert)
        S_ = st.Source(src)
        names = [k for k in S_.where if k.startswith(Q4P) and "ngram" not in k and k.endswith(".weight")
                 and len(S_.shape(k)) == 2 and "embed" not in k]

        class Box(nn.Module):
            pass
        root = Box()

        def mod_at(path):
            m = root
            for p in path.split("."):
                if not hasattr(m, p):
                    m.add_module(p, Box())
                m = getattr(m, p)
            return m
        for k in names:
            v = torch.from_numpy(st.bf16_to_f32(S_.get(k)).copy())
            parent, nm = k[:-len(".weight")].rsplit(".", 1)
            lin = nn.Linear(v.shape[1], v.shape[0], bias=False)
            lin.weight.data.copy_(v)
            mod_at(parent).add_module(nm, lin)
        S_.close()
        root.config = {"model_type": "custom"}
        ex = f"{Q4P}layers.1.mlp.experts"
        n_eq = n_all = 0
        for ci, kw in enumerate((dict(target_modules=["o_proj", "gate_proj", "up_proj", "down_proj"],
                                      layers_to_transform=[1]),
                                 dict(target_modules=r".*layers\.1\.(self_attn\.o_proj|mlp\.experts\.[0-9]+\.(gate|up|down)_proj)"))):
            torch.manual_seed(3 + ci)
            pm = peft.get_peft_model(__import__("copy").deepcopy(root), peft.LoraConfig(
                init_lora_weights=False, r=2, lora_alpha=6, **kw))
            with torch.no_grad():
                for n_, p_ in pm.named_parameters():
                    if "lora_" in n_:
                        p_.mul_(0.0).add_(torch.randn_like(p_) * 0.05)
            d = os.path.join(td, f"ad{ci}")
            pm.save_pretrained(d)
            want = {k: v.detach().numpy() for k, v in pm.merge_and_unload().state_dict().items()}
            plan, info, ref = qlora.plan_adapter(d, srcview.View(src))
            assert not ref, ref
            assert info["expert_modules"] == 12 and info["modules"] == (4 if ci == 0 else 1), info
            assert f"{Q4P}layers.0.mlp.experts.down_proj" not in plan["merges"]  # (layer 0 untouched)
            V = srcview.View({"dir": src, "lora": plan})
            for e in range(4):
                got = np.frombuffer(V.unit(ex + ".gate_up_proj", e), np.uint16).reshape(256, 256)
                exp = st.f32_to_bf16(np.concatenate([want[f"{ex}.{e}.gate_proj.weight"],
                                                     want[f"{ex}.{e}.up_proj.weight"]]))
                got_d = np.frombuffer(V.unit(ex + ".down_proj", e), np.uint16).reshape(256, 128)
                exp_d = st.f32_to_bf16(want[f"{ex}.{e}.down_proj.weight"])
                for g, x in ((got, exp), (got_d, exp_d)):
                    dist = np.abs(g.view(np.int16).astype(np.int32) - x.view(np.int16).astype(np.int32))
                    assert dist.max() <= 1 or (dist > 1).sum() <= 2, (ci, e, int(dist.max()))
                    n_eq += int((dist == 0).sum())
                    n_all += dist.size
            V.close()
        assert n_eq >= 0.99 * n_all, (n_eq, n_all)
        print(f"     per-expert PEFT oracle: {n_eq} of {n_all} values bit-identical, the rest one bf16 step")


@case
def report_parsers_kl_oracle_and_rows():
    """qengine-convert report: the engine log lines (device and host MTP lines, review L1), the 391 match (N1), the
    chunked KL scorer against an independent oracle (scipy rel_entr / pure Python, review M9), reply-row scoring
    (M5), missing / non-finite cases (H2), the survived share (M3)"""
    from qformats import report as R
    t = ("dflash steps: 115 DFlash2 block 6, 9 MTP k=2 (tokens/step DFlash2 4.30, MTP 2.33)\n"
         "MTP k=2 (device loop): 124 steps, 4.15 tokens/step, 509.4 tok/s; cold group hits 0.00/step\n")
    m, d = R.RE_MTP.search(t), R.RE_DFL.search(t)
    assert (m.group(1), m.group(2), m.group(3)) == ("124", "4.15", "509.4")
    assert (d.group(3), d.group(4)) == ("4.30", "2.33")
    m = R.RE_MTP.search("MTP k=2: 200 steps, 2.31 tokens/step (accepted drafts 1.31), 301.5 tok/s\n")
    assert m and (m.group(1), m.group(2), m.group(3)) == ("200", "2.31", "301.5")
    assert R.RE_391.search("391") and R.RE_391.search("The answer is 391.") and not R.RE_391.search("3910") \
        and not R.RE_391.search("1391")
    # drafter recommendation by tok/s (L1)
    rec = R.drafter_recommendation
    assert rec({"code": {"drafter": "DFlash2", "tok_s": 500, "tokens_per_step": 4.0},
                "code_mtp_only": {"tok_s": 520, "tokens_per_step": 2.6}}) == "mtp"
    assert rec({"code": {"drafter": "DFlash2", "tok_s": 530}, "code_mtp_only": {"tok_s": 520}}) == "dflash2"
    assert rec({"code": {"error": "exit 3"}, "code_mtp_only": {"tok_s": 520}}).startswith("none: the default-drafter")
    assert rec({"code": {"drafter": "MTP", "tok_s": 400}, "code_mtp_only": {"tok_s": 400}}) == "mtp (no DFlash2 drafter)"
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as td:
        V = 40
        cases = [{"id": "a", "token_ids": [1, 5, 7, 2, 9, 3], "score_from": 0},
                 {"id": "b", "token_ids": [4, 4, 8, 1, 30], "score_from": 2}]
        os.makedirs(os.path.join(td, "ref"))
        eng = []
        for c in cases:
            x = rng.standard_normal((len(c["token_ids"]), V)) * 2
            lr = x - np.log(np.exp(x).sum(1, keepdims=True))
            np.save(os.path.join(td, "ref", c["id"] + ".npy"), lr.astype(np.float16))
            y = x + rng.standard_normal(x.shape) * 0.4
            eng.append((y - np.log(np.exp(y).sum(1, keepdims=True))).astype(np.float32))
        tf = os.path.join(td, "e.f32")
        np.concatenate(eng).tofile(tf)
        got = R.kl_score(cases, os.path.join(td, "ref"), tf, chunk=2)
        assert got == R.kl_score(cases, os.path.join(td, "ref"), tf, chunk=64)  # (chunking does not matter)
        # independent oracle: probabilities, sum p log(p / q) (scipy's rel_entr, else pure Python)
        try:
            from scipy.special import rel_entr
        except ImportError:
            rel_entr = None
        for ci, c in enumerate(cases):
            r16 = np.load(os.path.join(td, "ref", c["id"] + ".npy")).astype(np.float64)
            s0 = c["score_from"]
            vals, firsts = [], None
            for t_ in range(s0, len(c["token_ids"])):
                pr = np.exp(r16[t_]) / np.exp(r16[t_]).sum()
                q = np.exp(eng[ci][t_].astype(np.float64))
                if rel_entr is not None:
                    k = float(rel_entr(pr, q).sum())
                else:
                    import math
                    k = math.fsum(a * math.log(a / b) for a, b in zip(pr, q) if a > 0)
                vals.append(k)
            firsts = vals[0]
            assert abs(got[c["id"]]["kl"] - float(np.mean(vals))) < 1e-6, (got[c["id"]], np.mean(vals))
            assert abs(got[c["id"]]["kl_first"] - firsts) < 1e-6
            assert got[c["id"]]["rows"] == len(c["token_ids"]) - s0
        # NLL on the scored rows predicting the next token
        r16 = np.load(os.path.join(td, "ref", "b.npy")).astype(np.float64)
        lr = r16 - np.log(np.exp(r16).sum(1, keepdims=True))
        want = -np.mean([lr[t_, cases[1]["token_ids"][t_ + 1]] for t_ in (2, 3)])
        assert abs(got["b"]["nll_ref"] - want) < 1e-9
        assert not R.check_rows(got, ["a", "b"], "x")
        # a NaN engine row and a missing case are problems (H2)
        e2 = [x.copy() for x in eng]
        e2[1][3, 5] = np.nan
        np.concatenate(e2).tofile(tf)
        bad = R.kl_score(cases, os.path.join(td, "ref"), tf)
        pr_ = R.check_rows(bad, ["a", "b"], "x")
        assert any("case b: non-finite" in x and "1 engine rows" in x for x in pr_), pr_
        assert any("1 of 3 cases not scored" in x for x in R.check_rows(got, ["a", "b", "zz"], "x"))
        assert R.macro(got, ["a", "b", "zz"])["complete"] is False
        np.concatenate(eng)[:-1].tofile(tf)  # one row short
        try:
            R.kl_score(cases, os.path.join(td, "ref"), tf)
            raise AssertionError("short engine file not caught")
        except R.ReportFailure as ex:
            assert "the 2 cases need" in str(ex)
        # kl_refs: same rows, 0 for equal sets
        k0 = R.kl_refs(cases, os.path.join(td, "ref"), os.path.join(td, "ref"))
        assert all(v["kl"] < 1e-12 and v["top1"] == 1.0 for v in k0.values())
    # survived share (M3)
    s = R.survived({"kl": 0.07, "top1": 0.9}, {"kl": 0.10, "top1": 0.87}, {"kl": 0.072}, 0.07)
    assert abs(s["share"] - 0.03 / 0.028) < 1e-9 and s["level"] == "ok"
    s = R.survived({"kl": 0.099, "top1": 0.9}, {"kl": 0.10, "top1": 0.87}, {"kl": 0.072}, 0.07)
    assert s["level"] == "failed" and "most of the edit was lost" in s["note"]
    s = R.survived({"kl": 0.0725, "top1": 0.9}, {"kl": 0.0730, "top1": 0.87}, {"kl": 0.072}, 0.0005)
    assert s["status"] == "not measurable" and "below the quantisation noise" in s["note"]
    s = R.survived({"kl": 0.0717, "top1": 0.9}, {"kl": 0.0717, "top1": 0.9}, {"kl": 0.0717}, None)
    assert s["status"] == "no edit" and s["level"] == "ok" and abs(s["ratio"] - 1) < 1e-12
    s = R.survived({"kl": -0.5, "top1": 0.9}, {"kl": 0.10, "top1": 0.87}, {"kl": 0.072}, 0.07)
    assert s["level"] == "warn" and "outside" in s["note"]


FAKE_PY = r"""#!{exe}
import json, os, sys
import numpy as np
a = sys.argv[1:]
if a and a[0] == "-I":
    a = a[1:]
cnt = os.environ.get("FAKE_COUNT")
def note(x):
    if cnt:
        open(cnt, "a").write(x + "\n")
V = 64
def logits(ids, edit):
    out = []
    for t in range(len(ids)):
        r = np.random.default_rng(1000 + sum(ids[:t + 1]) * 31 + t)
        x = r.standard_normal(V) * 2
        g = np.random.default_rng(5000 + t).standard_normal(V)
        out.append(x + edit * g)
    return np.array(out)
if a[0] == "-c":  # the tokenize script: model probes_json out
    probes, outp = json.loads(a[3]), a[4]
    note("tokenize")
    res = []
    for cid, user, reply in probes:
        p = [1 + ord(ch) % 50 for ch in user[:6]]
        q = [1 + ord(ch) % 50 for ch in reply[:3]]
        res.append({{"id": cid, "token_ids": p + q, "score_from": len(p) - 1}})
    json.dump(res, open(outp, "w"))
    sys.exit(0)
args = dict(zip(a[2::2], a[3::2]))
cases = json.load(open(args["--cases"]))
lora = args.get("--lora")
edit = 0.0
if lora:
    edit = json.load(open(os.path.join(lora, "adapter_config.json")))["fake_edit"]
    if args.get("--lora-precision") == "bf16":
        edit *= 0.99
note("ref " + os.path.basename(args["--src"]) + " " + str(edit))
for c in cases:
    x = logits(c["token_ids"], edit)
    lp = x - np.log(np.exp(x).sum(1, keepdims=True))
    np.save(os.path.join(args["--out"], c["id"] + ".npy"), lp.astype(np.float16))
"""

FAKE_ENGINE = r"""#!{exe}
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.environ["FAKE_PY"]))
a = sys.argv[1:]
args = dict(zip(a[0::2], a[1::2]))
m = args["--model"]
cfg = json.load(open(os.path.join(m, "fake_engine.json")))
cnt = os.environ.get("FAKE_COUNT")
def note(x):
    if cnt:
        open(cnt, "a").write(x + "\n")
V = 64
if os.environ.get("FLASH_TF"):
    note("tf " + os.path.basename(m))
    out = []
    lines = [l for l in open(os.environ["FLASH_TF"]).read().splitlines() if l]
    for ci, l in enumerate(lines):
        ids = [int(v) for v in l.split(",")]
        if cfg.get("drop_last") and ci == len(lines) - 1:
            ids = ids[:-1]
        for t in range(len(ids)):
            r = np.random.default_rng(1000 + sum(ids[:t + 1]) * 31 + t)
            x = r.standard_normal(V) * 2
            g = np.random.default_rng(5000 + t).standard_normal(V)
            n = np.random.default_rng(9000 + t + 7 * ci + cfg.get("seed", 0)).standard_normal(V)
            y = x + cfg["edit"] * g + cfg["noise"] * n
            lp = y - np.log(np.exp(y).sum())
            if cfg.get("nan_case") == ci and t == 1:
                lp[3] = np.nan
            out.append(lp.astype(np.float32))
    np.concatenate(out).tofile(os.environ["FLASH_TF_OUT"])
    sys.exit(0)
dfl = os.path.isdir(os.path.join(m, "dflash2")) and os.environ.get("FLASH_DFLASH") != "0"
note("speed " + os.path.basename(m) + (" dflash" if dfl else " mtp"))
if os.path.exists(os.path.join(m, "fail_speed")):
    print("CUDA error: fake")
    sys.exit(3)
if dfl:
    print("dflash steps: 100 DFlash2 block 6, 10 MTP k=2 (tokens/step DFlash2 4.30, MTP 2.33)")
print("MTP k=2 (device loop): 110 steps, %.2f tokens/step, %.1f tok/s; cold" % (4.1 if dfl else 2.6, 500.0 if dfl else 390.0))
print("generated 1 2 3")
"""

FAKE_SERVER = r"""#!{exe}
import json, os, subprocess, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[1])
m = sys.argv[sys.argv.index("--model") + 1]
reply = open(os.path.join(m, "fake_reply")).read() if os.path.exists(os.path.join(m, "fake_reply")) else "391"
subprocess.Popen(["sleep", "300"])  # (a second member of the group, as replica workers)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); self.rfile.read(n)
        b = json.dumps({{"choices": [{{"message": {{"content": reply}}}}]}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b)
print("[server] ready: fake", flush=True)
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _exe(p, body):
    with open(p, "w") as f:
        f.write(body.format(exe=sys.executable))
    os.chmod(p, 0o755)


def _free_port():
    import socket
    with socket.socket() as s_:
        s_.bind(("127.0.0.1", 0))
        return s_.getsockname()[1]


def _fake_report_env(td):
    """a fake build (flash_run_q35, server/run.sh), a fake reference python, models, a LoRA, KL cases"""
    b = os.path.join(td, "build")
    os.makedirs(os.path.join(b, "build"))
    os.makedirs(os.path.join(b, "server"))
    fp = os.path.join(td, "fakepy")
    _exe(fp, FAKE_PY)
    _exe(os.path.join(b, "build", "flash_run_q35"), FAKE_ENGINE)
    _exe(os.path.join(b, "server", "run.sh"), FAKE_SERVER)
    pr = os.path.join(td, "prompts")
    os.makedirs(pr)
    for fn, ids in (("code_en.txt", "1,2,3"), ("narr_en.txt", "4,5,6")):
        open(os.path.join(pr, fn), "w").write(ids + "\n")
    lock = os.path.join(td, "gpu.lock")
    open(lock, "w").close()
    src = os.path.join(td, "bf16")
    os.makedirs(src)
    open(os.path.join(src, "w.safetensors"), "wb").write(b"src weights")

    def model(nm, edit, noise, base_id=None, ck=None, dflash=True):
        d = os.path.join(td, nm)
        os.makedirs(d, exist_ok=True)
        json.dump({"edit": edit, "noise": noise}, open(os.path.join(d, "fake_engine.json"), "w"))
        json.dump({"qengine_checkpoint": ck} if ck else {}, open(os.path.join(d, "config.json"), "w"))
        open(os.path.join(d, "tokenizer.json"), "w").write("{}")
        if base_id:
            json.dump({"checkpoint_id": nm + "-id", "base": {"id": base_id}},
                      open(os.path.join(d, "qengine_convert.json"), "w"))
        if dflash:
            os.makedirs(os.path.join(d, "dflash2"), exist_ok=True)
            open(os.path.join(d, "dflash2", "model.safetensors"), "wb").write(b"d")
        return d
    off = model("official", 0.0, 0.3, ck="off-id")
    conv = model("conv", 0.76, 0.3, base_id="off-id")
    ad = os.path.join(td, "a1", "final")
    os.makedirs(ad)
    json.dump({"fake_edit": 0.8}, open(os.path.join(ad, "adapter_config.json"), "w"))
    open(os.path.join(ad, "adapter_model.safetensors"), "wb").write(b"adapter 1")
    kc = os.path.join(td, "kl_cases.json")
    json.dump([{"id": "c1", "token_ids": [3, 9, 4, 1, 22, 7, 5]}, {"id": "c2", "token_ids": [8, 2, 6, 11, 4]}],
              open(kc, "w"))
    cnt = os.path.join(td, "count.txt")
    os.environ["FAKE_COUNT"], os.environ["FAKE_PY"] = cnt, fp
    return {"build": b, "py": fp, "prompts": pr, "lock": lock, "src": src, "official": off, "conv": conv,
            "lora": ad, "kl_cases": kc, "count": cnt, "model": model}


def _count(E):
    try:
        lines = open(E["count"]).read().splitlines()
    except OSError:
        lines = []
    open(E["count"], "w").close()
    return lines


@case
def report_run_orchestration_fake_engine():
    """report.run end to end on the CPU with a fake engine, server and reference (review M9): content-keyed caches
    (H1: reconversion into the same dir, an adapter with the same basename, failed runs never cached, --fresh), the
    verdict and exit code (M1), skipped parts named (M1), the previous report moved and the report written when a
    part fails or the run is interrupted (M2), the official checked against the conversion's base (L5), the server's
    second group member stopped (M7)"""
    from qformats import report as R
    R.HEALTH_POLL = 0.05
    with tempfile.TemporaryDirectory() as td:
        E = _fake_report_env(td)
        work = os.path.join(td, "work")
        kw = dict(build=E["build"], work=work, official=E["official"], src=E["src"], lora=E["lora"],
                  kl_cases=E["kl_cases"], py=E["py"], lock=E["lock"], prompts=E["prompts"], port=_free_port())

        def go(**k):
            return R.run(k.pop("model", E["conv"]), **dict(kw, **k))
        rec = go()
        c = _count(E)
        assert rec["verdict"] == "PASS" and rec["exit_code"] == 0, (rec["verdict"], rec["parts"])
        assert sorted(x.split()[0] for x in c).count("tf") == 2 and sum(x.startswith("ref") for x in c) == 2
        assert sum(x.startswith("speed") for x in c) == 6, c
        q = rec["quality"]
        sv = q["fine_tune_survived"]
        assert sv["kl_set"]["status"] == "measured" and 0.75 <= sv["kl_set"]["share"] <= 1.1, sv["kl_set"]
        assert q["kl_vs_source"]["converted"]["probes"]["rows"] == 4 * 4  # (reply rows: 3 reply tokens + 1)
        assert rec["server"]["391"] and rec["server"]["port_free_after"]
        assert rec["drafter_recommendation"] == "dflash2"
        md = open(os.path.join(E["conv"], "qengine_report.md")).read()
        assert "**Verdict: PASS**" in md and "(2 of 2)" in md and "(4 of 4)" in md, md
        # the same run again: everything reused, the old report moved away first
        rec = go()
        assert not [x for x in _count(E) if not x.startswith("tokenize")], "nothing should run again"
        assert rec["reused"] and rec["previous_report_moved_to"], rec
        assert "Reused from the work dir" in open(os.path.join(E["conv"], "qengine_report.md")).read()
        # reconversion into the same directory: the converted model's runs again, the official's reused
        json.dump({"edit": 0.0, "noise": 0.3}, open(os.path.join(E["conv"], "fake_engine.json"), "w"))
        rec = go()
        c = _count(E)
        assert c.count("tf conv") == 1 and "tf official" not in c and sum(x.startswith("speed conv") for x in c) == 3, c
        assert not any(x.startswith("ref") for x in c) and not any(x.startswith("speed official") for x in c), c
        assert rec["parts"]["fine_tune_survived"]["status"].startswith("failed"), rec["parts"]
        assert rec["verdict"] == "FAIL" and rec["exit_code"] == 1
        json.dump({"edit": 0.76, "noise": 0.3}, open(os.path.join(E["conv"], "fake_engine.json"), "w"))
        # another adapter with the same directory name: a new reference
        ad2 = os.path.join(td, "a2", "final")
        os.makedirs(ad2)
        json.dump({"fake_edit": 0.5}, open(os.path.join(ad2, "adapter_config.json"), "w"))
        open(os.path.join(ad2, "adapter_model.safetensors"), "wb").write(b"adapter 2")
        go(lora=ad2)
        c = _count(E)
        assert c.count("ref bf16 0.5") == 1, c
        # a failed speed run is reported and never cached
        open(os.path.join(E["conv"], "fail_speed"), "w").close()
        rec = go()
        assert rec["parts"]["speed"]["status"].startswith("failed") and rec["exit_code"] == 1
        assert rec["drafter_recommendation"].startswith("none: the default-drafter run failed")
        _count(E)
        rec = go()  # (same content: the failed runs run again)
        c = _count(E)
        assert sum(x.startswith("speed conv") for x in c) == 3 and rec["verdict"] == "FAIL", (c, rec["parts"])
        os.remove(os.path.join(E["conv"], "fail_speed"))
        rec = go()
        assert rec["verdict"] == "PASS", rec["parts"]
        _count(E)
        # --fresh: everything again
        go(fresh=True)
        c = _count(E)
        assert c.count("tf conv") == 1 and c.count("tf official") == 1 and sum(x.startswith("ref") for x in c) == 2
        assert sum(x.startswith("speed") for x in c) == 6
        # a non-finite engine row: the KL part fails loudly, the result is not cached
        json.dump({"edit": 0.76, "noise": 0.3, "nan_case": 1}, open(os.path.join(E["conv"], "fake_engine.json"), "w"))
        rec = go()
        assert rec["parts"]["quality"]["status"].startswith("failed") and "non-finite" in rec["parts"]["quality"]["status"]
        assert rec["parts"]["fine_tune_survived"]["status"].startswith("skipped"), rec["parts"]
        assert rec["verdict"] == "FAIL"
        # a missing case (the engine wrote one row fewer)
        json.dump({"edit": 0.76, "noise": 0.3, "drop_last": True}, open(os.path.join(E["conv"], "fake_engine.json"), "w"))
        rec = go()
        assert "values, the 6 cases need" in rec["parts"]["quality"]["status"], rec["parts"]["quality"]
        json.dump({"edit": 0.76, "noise": 0.3}, open(os.path.join(E["conv"], "fake_engine.json"), "w"))
        # --quick: the skipped parts are named
        rec = go(quick=True)
        md = open(os.path.join(E["conv"], "qengine_report.md")).read()
        assert rec["parts"]["quality"]["status"] == "skipped: --quick (no CPU reference, no KL)"
        assert "skipped: --quick" in md and "## Fine-tune survived" in md
        # no --official: survived skipped, by name
        rec = go(official=None)
        assert rec["parts"]["fine_tune_survived"]["status"] == "skipped: no --official checkpoint to compare with"
        # the server's reply without 391; the server's sleep child (same group) is gone after the stop
        open(os.path.join(E["conv"], "fake_reply"), "w").write("3910")
        rec = go(quick=True)
        assert rec["parts"]["server"]["status"].startswith("failed: no '391'") and rec["exit_code"] == 1
        os.remove(os.path.join(E["conv"], "fake_reply"))
        assert not R._LIVE
        # an interrupt during a part: the report is still written (verdict FAIL), and the exception goes on
        orig = R.server_check
        R.server_check = lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())
        try:
            go(quick=True)
            raise AssertionError("not raised")
        except KeyboardInterrupt:
            pass
        finally:
            R.server_check = orig
        r2 = json.load(open(os.path.join(E["conv"], "qengine_report.json")))
        assert r2["verdict"] == "FAIL" and "KeyboardInterrupt" in r2["interrupted"]
        assert not [f for f in os.listdir(E["conv"]) if f.endswith(".part")]
        # an official checkpoint that is not the conversion's base: refused before anything is written (L5)
        other = E["model"]("other", 0.0, 0.3, ck="other-id")
        before = sorted(os.listdir(E["conv"]))
        try:
            go(official=other)
            raise AssertionError("not refused")
        except R.Refusal as ex:
            assert "the conversion's base is 'off-id'" in str(ex)
        assert sorted(os.listdir(E["conv"])) == before
        # the self-test shape: no LoRA, the source is the base: "no edit", the raw ratio
        self_m = E["model"]("selftest", 0.0, 0.3, base_id="off-id")
        rec = go(model=self_m, lora=None)
        st_ = rec["quality"]["fine_tune_survived"]["kl_set"]
        assert st_["status"] == "no edit" and abs(st_["ratio"] - 1) < 1e-9 and rec["verdict"] == "PASS", st_
        assert rec["quality"]["edit_size"]["kl_set"] is None
        # --merge-loss (M4): the bf16-merged reference next to the fp32 one, and the KL between them
        _count(E)
        rec = go(merge_loss=True)
        assert _count(E).count("ref bf16 0.792") == 1
        ml = rec["quality"]["merge_rounding_loss"]["kl_set"]["kl"]
        assert ml > 0 and "converted" in rec["quality"]["kl_vs_source_bf16_merged"], rec["quality"].keys()
        assert "Merge rounding loss" in open(os.path.join(E["conv"], "qengine_report.md")).read()
        # the CLI: exit code 1 on FAIL, 2 when refused
        import qengine_convert as QC
        open(os.path.join(E["conv"], "fake_reply"), "w").write("no")
        a = ["report", "--model", E["conv"], "--build", E["build"], "--work", work, "--quick", "--gpu-lock", E["lock"],
             "--prompts", E["prompts"], "--port", str(kw["port"])]
        assert QC.main(a) == 1
        os.remove(os.path.join(E["conv"], "fake_reply"))
        assert QC.main(a) == 0
        assert QC.main(a + ["--official", other]) == 2
        plat = sys.platform
        sys.platform = "win32"
        try:
            assert QC.main(a) == 2  # (L10)
        finally:
            sys.platform = plat
    os.environ.pop("FAKE_COUNT", None)


@case
def report_reference_rows_meta_and_ref_base():
    """(review L3) reference rows carry a meta file: rows reused only for the same source and token ids; --ref-base
    rows with a meta are checked, without one their shape is checked (and the report says so)"""
    from qformats import report as R
    with tempfile.TemporaryDirectory() as td:
        E = _fake_report_env(td)
        H = R.Hashes(td)
        cases = [{"id": "c1", "token_ids": [1, 2, 3]}, {"id": "c2", "token_ids": [4, 5]}]
        rb = os.path.join(td, "stored")
        os.makedirs(rb)
        np.save(os.path.join(rb, "c1.npy"), np.zeros((3, 64), np.float16))
        np.save(os.path.join(rb, "c2.npy"), np.zeros((7, 64), np.float16))  # (another tokenisation: wrong rows)
        sid = H.dir(E["src"])
        out = os.path.join(td, "ref")
        _count(E)
        t, prov = R.reference(E["py"], cases, out, E["src"], sid, reuse=rb)
        assert prov["c1"].endswith("shape checked only)") and prov["c2"] == "computed", prov
        assert os.path.islink(os.path.join(out, "c1.npy"))
        assert sum(x.startswith("ref") for x in _count(E)) == 1
        t, prov = R.reference(E["py"], cases, out, E["src"], sid, reuse=rb)  # all reused
        assert not _count(E)
        cases[1]["token_ids"] = [4, 6]  # same id, other tokens: recomputed
        R.reference(E["py"], cases, out, E["src"], sid, reuse=rb)
        assert sum(x.startswith("ref") for x in _count(E)) == 1
        # a dangling link where a row should be: replaced (lexists), not an error
        os.remove(os.path.join(out, "c2.npy"))
        os.symlink(os.path.join(td, "nowhere.npy"), os.path.join(out, "c2.npy"))
        R.reference(E["py"], cases, out, E["src"], sid, reuse=rb)
        assert os.path.isfile(os.path.join(out, "c2.npy"))
        # --ref-base with its own meta of another source: not reused
        json.dump({"src_id": "another", "cases": {"c1": {"tokens_sha": R._tok_sha(cases[0])}}},
                  open(os.path.join(rb, R.REF_META), "w"))
        out2 = os.path.join(td, "ref2")
        _, prov = R.reference(E["py"], cases, out2, E["src"], sid, reuse=rb)
        assert prov["c1"] == "computed", prov
    os.environ.pop("FAKE_COUNT", None)


@case
def report_process_groups_lock_and_signals():
    """(review M7) _stop_group stops a group whose leader already exited (recorded PGID only); SIGTERM raises
    SystemExit inside the report so the groups are stopped; the GPU lock stops our groups before it is released;
    a missing lock file is refused; .gpu.priority makes the lock wait (L4)"""
    import signal
    import threading
    import time
    from qformats import report as R
    p = R._spawn(["sh", "-c", "sleep 60 & sleep 60 & exit 0"])
    p.wait(10)
    assert R._group_alive(p.pgid), "the sleeps should still be in the group"
    R._stop_group(p, 10)
    assert not R._group_alive(p.pgid) and p.pgid not in R._LIVE
    p = R._spawn(["sleep", "60"])
    R._stop_group(p, 10)
    assert p.returncode is not None and not R._group_alive(p.pgid)
    try:
        R._stop_group(type("X", (), {"poll": lambda s: None, "pid": os.getpid()})(), 1)
        raise AssertionError("an unrecorded group must be refused")
    except RuntimeError as ex:
        assert "not recorded" in str(ex)
    # SIGTERM inside the report: SystemExit, the handlers restored after
    old = signal.getsignal(signal.SIGTERM)
    try:
        with R._Signals():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1)
        raise AssertionError("no SystemExit")
    except SystemExit as ex:
        assert ex.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == old
    with tempfile.TemporaryDirectory() as td:
        try:
            with R.GpuLock(os.path.join(td, "missing.lock")):
                pass
            raise AssertionError("missing lock file not refused")
        except RuntimeError as ex:
            assert "missing" in str(ex)
        lk = os.path.join(td, "gpu.lock")
        open(lk, "w").close()
        try:
            with R.GpuLock(lk):
                q = R._spawn(["sleep", "60"])
                raise ValueError("boom")
        except ValueError:
            pass
        assert not R._group_alive(q.pgid), "the lock must stop our groups before it is released"
        open(os.path.join(td, ".gpu.priority"), "w").write("someone else")
        t0 = time.time()
        threading.Timer(0.5, lambda: os.remove(os.path.join(td, ".gpu.priority"))).start()
        with R.GpuLock(lk, poll=0.05):
            pass
        assert time.time() - t0 >= 0.45
        open(os.path.join(td, ".gpu.priority"), "w").write("qengine-convert report")
        t0 = time.time()
        with R.GpuLock(lk, poll=0.05):
            pass
        assert time.time() - t0 < 0.4


@case
def report_content_ids():
    """(review H1) the content id of a directory changes with any file's bytes (same size, same name), not with our
    own report files; the hash cache is keyed by size / mtime / inode"""
    import time
    from qformats import report as R
    with tempfile.TemporaryDirectory() as td:
        d = os.path.join(td, "m")
        os.makedirs(os.path.join(d, "dflash2"))
        open(os.path.join(d, "a.safetensors"), "wb").write(b"0123456789")
        open(os.path.join(d, "dflash2", "x"), "wb").write(b"x")
        H = R.Hashes(td)
        i0 = H.dir(d)
        open(os.path.join(d, "qengine_report.md"), "w").write("r")
        assert H.dir(d) == i0
        time.sleep(0.01)
        open(os.path.join(d, "a.safetensors"), "wb").write(b"0123456780")
        assert H.dir(d) != i0
        open(os.path.join(d, "dflash2", "x"), "wb").write(b"y")
        i2 = H.dir(d)
        assert R.Hashes(td).dir(d) == i2  # (from the saved cache)


def _multi_lora(td):
    """an adapter on the three slicing paths (embedding, fused experts, per-expert gate / up of expert 2) and an
    independent fp64 reading of the merged tensors"""
    rng = np.random.default_rng(21)
    src, base, man_p, opts = _setup(td)
    ex = f"{Q4P}layers.1.mlp.experts"
    emb = f"{Q4P}embed_tokens"
    t = {f"{LP}{emb}.lora_embedding_A": (rng.standard_normal((2, 16)) * 0.05).astype(np.float32),
         f"{LP}{emb}.lora_embedding_B": (rng.standard_normal((256, 2)) * 0.5).astype(np.float32),
         f"{LP}{ex}.lora_A.weight": (rng.standard_normal((2 * 4, 128)) * 0.05).astype(np.float32),
         f"{LP}{ex}.lora_B.weight": (rng.standard_normal((256, 2 * 4)) * 0.5).astype(np.float32),
         f"{LP}{ex}.2.gate_proj.lora_A.weight": (rng.standard_normal((2, 256)) * 0.05).astype(np.float32),
         f"{LP}{ex}.2.gate_proj.lora_B.weight": (rng.standard_normal((128, 2)) * 0.5).astype(np.float32),
         f"{LP}{ex}.2.up_proj.lora_A.weight": (rng.standard_normal((2, 256)) * 0.05).astype(np.float32),
         f"{LP}{ex}.2.up_proj.lora_B.weight": (rng.standard_normal((128, 2)) * 0.5).astype(np.float32)}
    d = os.path.join(td, "ad")
    _adapter(d, {"r": 2, "lora_alpha": 4, "target_modules": ["embed_tokens", "gate_proj", "up_proj"],
                 "target_parameters": [ex + ".down_proj"]}, t)
    S_ = st.Source(src)
    A_ = st.Source(os.path.join(d, "adapter_model.safetensors"))
    g = lambda n: A_.get(n).astype(np.float64)  # noqa: E731
    want = {}
    w = st.bf16_to_f32(S_.get(emb + ".weight")).astype(np.float64)
    want[emb + ".weight"] = w + 2.0 * (g(f"{LP}{emb}.lora_embedding_B") @ g(f"{LP}{emb}.lora_embedding_A")).T
    w = st.bf16_to_f32(S_.get(ex + ".down_proj")).astype(np.float64)
    Bf, Af = g(f"{LP}{ex}.lora_B.weight"), g(f"{LP}{ex}.lora_A.weight")
    for e in range(4):
        w[e] += 2.0 * Bf.reshape(256, 2, 4)[:, :, e] @ Af[e * 2:(e + 1) * 2]
    want[ex + ".down_proj"] = w
    w = st.bf16_to_f32(S_.get(ex + ".gate_up_proj")).astype(np.float64)
    w[2, :128] += 2.0 * g(f"{LP}{ex}.2.gate_proj.lora_B.weight") @ g(f"{LP}{ex}.2.gate_proj.lora_A.weight")
    w[2, 128:] += 2.0 * g(f"{LP}{ex}.2.up_proj.lora_B.weight") @ g(f"{LP}{ex}.2.up_proj.lora_A.weight")
    want[ex + ".gate_up_proj"] = w
    S_.close()
    A_.close()
    return src, d, opts, want


@case
def lora_multi_block_merges_and_fp32_view():
    """(review M9) the streaming merge with more than one row block on every slicing path: embedding (A[:, r0:r1].T),
    fused experts (B[r0:r1, e::E]) and a per-expert LoRA whose block straddles the gate / up boundary; equal to the
    one-block result and to an independent fp64 reading; the fp32 merge of the reference (M4: W + scale B A without
    a bf16 rounding) and the source-name check of q35_reference.py"""
    with tempfile.TemporaryDirectory() as td:
        src, d, opts, want = _multi_lora(td)
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "fast", dict(opts, lora=d)))
        assert not P.refusals, P.refusals
        V = srcview.View(P.backend[1]["view"])
        for k, wv in want.items():
            assert V.touched(k), k
            shp = V.shape(k)
            for e in (range(shp[0]) if len(shp) == 3 else [None]):
                one = b"".join(bytes(b) for b in V.blocks(k, e))
                three = b"".join(bytes(b) for b in V.blocks(k, e, rows=3))
                ref = np.ascontiguousarray(srcview.f64_to_bf16(wv if e is None else wv[e])).tobytes()
                assert one == three == ref, (k, e)
            f32 = V.merged_f32(k, rows=3)
            assert np.array_equal(f32, V.merged_f32(k)) and np.array_equal(f32, wv.astype(np.float32)), k
        # (the straddling block: rows 126..129 of expert 2 cover gate rows and up rows; the default is one block)
        assert V.block_rows(f"{Q4P}layers.1.mlp.experts.gate_up_proj") > 129
        S_ = st.Source(src)
        assert not srcview.name_problems(V, set(want), S_.where)
        S_.close()
        V.close()
        # a per-expert source is read under other names: q35_reference.py refuses it
        s2 = os.path.join(td, "s2")
        tiny_q4_bf16(s2, np.random.default_rng(7), change=_per_expert)
        plan, info, refs = qlora.plan_adapter(d, srcview.View(s2))
        assert not refs, refs
        V2 = srcview.View({"dir": s2, "lora": plan})
        S2 = st.Source(s2)
        pb = srcview.name_problems(V2, set(plan["merges"]), S2.where)
        assert any("gate_up_proj: stored in the source as per-expert tensors" in x for x in pb), pb
        V2.close()
        S2.close()


@case
def q35_reference_lora_src_fp32_and_bf16():
    """(review M4 / M9) tools/q35_reference.py LoraSrc: fp32 = W + scale B A (no bf16 rounding), bf16 = the converter's
    merged bits, rows() of a touched embedding, untouched tensors as stored (needs torch + the HF qwen4_exp modules)"""
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
        import q35_reference as QR
    except ImportError as ex_:
        raise Skip(f"torch / transformers qwen4_exp not importable ({ex_})", "ref")
    with tempfile.TemporaryDirectory() as td:
        src, d, opts, want = _multi_lora(td)
        L32 = QR.LoraSrc(src, d, "fp32")
        Lbf = QR.LoraSrc(src, d, "bf16")
        for k, wv in want.items():
            assert np.array_equal(L32.get(k).numpy(), wv.astype(np.float32)), k
            got = Lbf.get(k).view(QR.torch.int16).numpy().view(np.uint16)
            assert np.array_equal(got, srcview.f64_to_bf16(wv)), k
        emb = f"{Q4P}embed_tokens.weight"
        assert np.array_equal(L32.rows(emb, [3, 0, 15]).numpy(), want[emb][[3, 0, 15]].astype(np.float32))
        k_un = f"{Q4P}layers.0.linear_attn.out_proj.weight"
        S_ = st.Source(src)
        assert np.array_equal(L32.get(k_un).float().numpy(), st.bf16_to_f32(S_.get(k_un)))
        S_.close()


@case
def manifest_names_windows_n2():
    """(review N2 of R4) Windows device names (CONIN$, CLOCK$, COM¹), refused characters and case-only collisions"""
    for fn in ("CONIN$", "conout$.safetensors", "CLOCK$", "COM¹.safetensors", "lpt³", "a<b.safetensors",
               "a|b", "q?.safetensors", 'x".json', "t\x01.bin"):
        assert not qdelta._safe_name(fn), fn
    for fn in ("model-00001.safetensors", "console.json", "com10.safetensors", "a.b"):
        assert qdelta._safe_name(fn), fn
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        m = json.load(open(man_p))
        fn = next(iter(m["files"]))
        m["files"][fn.upper().replace(".SAFETENSORS", ".safetensors")] = m["files"][fn]
        json.dump(m, open(man_p, "w"))
        refused(lambda: qdelta.load_manifest(man_p), "differ only in case")


# ---------------------------------------------------------------- R5: quality mode (GPTQ core, calibration set)
from qformats import calib as qcalib, gptq as qgptq, quality as qquality  # noqa: E402


def _torch_or_skip():
    try:
        import torch
    except ImportError:
        raise Skip("torch not installed: the GPTQ core did not run (QE_REQUIRE=torch makes this a failure)",
                   "torch") from None
    torch.set_grad_enabled(False)
    return torch


def _ref_levels(fmt):
    """test-local grids, from the format rules (not gptq.grid): INT4 -8..7 (absmax / 7), INT6 -32..31 (/ 31), the
    NF4 table, kf = +-fp16(8 m) / 8"""
    if fmt == "int4":
        return np.arange(-8, 8, dtype=np.float64), 7.0
    if fmt == "int6":
        return np.arange(-32, 32, dtype=np.float64), 31.0
    if fmt == "nf4":
        return np.array(spec.NF4, np.float64), 1.0
    m = (8 * np.array([0.046, 0.1396, 0.2374, 0.3423, 0.458, 0.5914, 0.7577, 1.0])).astype(np.float16).astype(
        np.float64) / 8
    return np.concatenate([-m[::-1], m]), 1.0


def _ref_nearest(v, lev):
    """nearest level index; a value on a midpoint takes the lower level"""
    d = np.abs(v[..., None] - lev)
    i = d.argmin(-1)
    return i


def _ref_gptq(W, H, fmt, damp, sdt="F16", cands=None, signed=False, rint=False, damp_first=False):
    """textbook GPTQ in float64, written from the paper and the recipe text, apart from qformats.gptq: static g128
    scales from the H diagonal (the candidate list of the recipe, the first of equal errors wins), act-order by the
    diagonal, one column at a time with the explicit inverse Hessian (OBS update of the remaining columns, then the
    column removed from H^-1); no Cholesky, no lazy blocks"""
    lev, ref = _ref_levels(fmt)
    rnd = (lambda x: np.float64(np.float16(x))) if (sdt == "F16" or fmt != "int4") else \
        (lambda x: float(st.bf16_to_f32(st.f32_to_bf16(np.array([x], np.float32)))[0]))
    cands = cands or [(ref, 1.0 - 0.04 * i) for i in range(8)] + [(ref, 7 / 8 * c) for c in (1.0, 0.94, 0.88)]
    code = (lambda v: np.clip(np.rint(v), lev[0], lev[-1]).astype(np.int64) - int(lev[0])) if rint else \
        (lambda v: _ref_nearest(v, lev))
    W = np.array(W, np.float64)
    H = np.array(H, np.float64)
    N, K = W.shape
    d = np.diag(H).copy()
    dead = d <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    d = np.diag(H).copy()
    if damp_first:
        H = H + damp * d.mean() * np.eye(K)
        d = np.diag(H).copy()
    S = np.empty((N, K // 128))
    for n in range(N):
        for g in range(K // 128):
            x, hw = W[n, g * 128:(g + 1) * 128], d[g * 128:(g + 1) * 128]
            amax = max(np.abs(x).max(), 1e-12)
            best = None
            for sgn in ((1.0, -1.0) if signed else (1.0,)):
                for div, c in cands:
                    s = rnd(np.float32(np.float32(sgn * amax) / np.float32(div)) * np.float32(c))
                    s = s if (s > 0 or signed) else 1.0
                    e = float((((lev[code(x / s)] * s - x) ** 2) * hw).sum())
                    if best is None or e < best[0]:
                        best = (e, s)
            S[n, g] = best[1]
    order = list(np.argsort(-d, kind="stable"))
    Hinv = np.linalg.inv(H if damp_first else H + damp * d.mean() * np.eye(K))
    Q = np.zeros((N, K), np.int64)
    for step, i in enumerate(order):
        s = S[:, i // 128]
        Q[:, i] = code(W[:, i] / s)
        err = (W[:, i] - lev[Q[:, i]] * s) / Hinv[i, i]
        rest = order[step + 1:]
        W[:, rest] -= np.outer(err, Hinv[i, rest])
        Hinv = Hinv - np.outer(Hinv[:, i], Hinv[i, :]) / Hinv[i, i]
    return Q, S


def _oerr(W, Wq, H):
    d = Wq - W
    return float(np.einsum("nk,kl,nl->", d, H, d) / np.einsum("nk,kl,nl->", W, H, W))


@case
def gptq_core_vs_textbook_reference():
    """qformats.gptq against a float64 textbook GPTQ (explicit inverse, column by column) on correlated inputs with a
    dead column, every grid: codes and scales agree but for near-ties, output errors match, both beat plain RTN"""
    torch = _torch_or_skip()
    rng = np.random.default_rng(11)
    T, K, N = 700, 256, 24
    X = rng.standard_normal((T, K)) @ (np.eye(K) + 0.3 * rng.standard_normal((K, K)) / np.sqrt(K))
    X[:, 5] = 0.0                                       # a column no row touches
    X[:, 7] *= 6.0                                      # an outlier channel
    Hm = X.T @ X
    for fmt, sdt in (("int4", "F16"), ("int4", "BF16"), ("int6", "F16"), ("kf", "F16"), ("nf4", "F16")):
        W = (rng.standard_normal((2, N, K)) * 0.02).astype(np.float32)
        Hs = torch.from_numpy(np.stack([Hm, Hm * 1.7])).double()
        Q, S = qgptq.gptq(torch.from_numpy(W), Hs, fmt, 0.1, sdt)
        lev, ref = _ref_levels(fmt)
        agree = sc_eq = 0
        for e in range(2):
            Qr, Sr = _ref_gptq(W[e], Hs[e].numpy(), fmt, 0.1, sdt)
            agree += (Q[e].numpy() == Qr).mean() / 2
            sc_eq += (S[e].numpy() == Sr).mean() / 2
            wq = lev[Q[e].numpy().astype(np.int64)] * np.repeat(S[e].numpy(), 128, -1)
            wr = lev[Qr] * np.repeat(Sr, 128, -1)
            w64 = W[e].astype(np.float64)
            w64[:, 5] = 0.0
            eq, er = _oerr(w64, wq, Hs[e].numpy()), _oerr(w64, wr, Hs[e].numpy())
            amax = np.abs(w64.reshape(N, K // 128, 128)).max(-1, keepdims=True)
            s0 = np.where(amax > 0, amax / ref, 1.0)
            rt = lev[_ref_nearest(w64.reshape(N, K // 128, 128) / s0, lev)] * s0
            ertn = _oerr(w64, rt.reshape(N, K), Hs[e].numpy())
            assert abs(eq - er) <= 0.05 * er, (fmt, sdt, eq, er)
            assert eq < 0.8 * ertn and er < 0.8 * ertn, (fmt, sdt, eq, er, ertn)
            assert (Q[e, :, 5].numpy() == _ref_nearest(np.zeros(1), lev)[0]).all(), (fmt, "dead column not 0")
        assert agree >= 0.995 and sc_eq >= 0.99, (fmt, sdt, agree, sc_eq)
        assert Q.dtype == torch.uint8 and int(Q.max()) < len(lev)


@case
def gptq_recipes_vs_textbook_reference():
    """the Flash-Next and 27B recipe presets (absmax / 7 and / 8 candidates with round half to even; both scale signs,
    damping inside the scale search) against the textbook reference with the same knobs"""
    torch = _torch_or_skip()
    rng = np.random.default_rng(13)
    T, K, N = 600, 256, 24
    X = rng.standard_normal((T, K)) @ (np.eye(K) + 0.3 * rng.standard_normal((K, K)) / np.sqrt(K))
    Hm = X.T @ X
    W = (rng.standard_normal((1, N, K)) * 0.02).astype(np.float32)
    for rec, sdt, Hd, kw in ((qgptq.QFN, "F16", torch.from_numpy(Hm[None]).double(),
                              dict(cands=[(7.0, 1.0 - 0.04 * i) for i in range(8)] + [(8.0, c) for c in (1.0, .94, .88)],
                                   rint=True)),
                             (qgptq.Q27, "BF16", torch.from_numpy(Hm[None]).float(),
                              dict(cands=[(8.0 * f, 1.0) for f in (1.0, .97, .94, .91, .88, .85, .82, .79, .76, .73, .70)],
                                   rint=True, signed=True, damp_first=True))):
        Q, S = qgptq.gptq(torch.from_numpy(W), Hd, "int4", 0.01, sdt, recipe=rec)
        Qr, Sr = _ref_gptq(W[0], Hm, "int4", 0.01, sdt, **kw)
        assert (Q[0].numpy() == Qr).mean() >= 0.995 and (S[0].numpy() == Sr).mean() >= 0.99, rec.name
        if rec.signed:
            assert (S < 0).any() and (S > 0).any(), "the signed search picks both signs"
        lev = np.arange(-8, 8, dtype=np.float64)
        w64 = W[0].astype(np.float64)
        eq = _oerr(w64, lev[Q[0].numpy().astype(np.int64)] * np.repeat(S[0].numpy(), 128, -1), Hm)
        er = _oerr(w64, lev[Qr] * np.repeat(Sr, 128, -1), Hm)
        assert abs(eq - er) <= 0.05 * er, (rec.name, eq, er)
    try:
        qgptq.gptq(torch.from_numpy(W), torch.from_numpy(Hm[None]).double(), "kf", 0.1, recipe=qgptq.QFN)
        raise AssertionError("a rint recipe on a table grid must be refused")
    except ValueError:
        pass


@case
def gptq_hessians_vs_numpy():
    """routing (softmax, top-k, renormalised), the routed expert Hessians with their priors, the shared expert's gated
    Hessians and the layer-mean variant against float64 numpy formulas"""
    torch = _torch_or_skip()
    rng = np.random.default_rng(5)
    T, H, I_, E, k = 300, 256, 128, 4, 2
    x = (rng.standard_normal((T, H)) * 0.5).astype(np.float32)
    Wr = (rng.standard_normal((E, H)) * 0.1).astype(np.float32)
    Wgu = (rng.standard_normal((E, 2 * I_, H)) * 0.05).astype(np.float32)
    xt = torch.from_numpy(x)
    route, Hl, mw2, xs = qgptq.layer_prep(xt, torch.from_numpy(Wr), 3, nsamp=64, topk=k)
    lg = x.astype(np.float64) @ Wr.T.astype(np.float64)
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    ti = np.argsort(-p, 1)[:, :k]
    tv = np.take_along_axis(p, ti, 1)
    tv /= tv.sum(1, keepdims=True)
    assert np.array_equal(np.sort(route[1].numpy(), 1), np.sort(ti, 1))
    assert np.allclose(route[0].numpy(), tv, rtol=1e-5, atol=1e-6)
    x64 = x.astype(np.float64)
    assert np.allclose(Hl.numpy(), x64.T @ x64 / T, rtol=1e-5, atol=1e-6)
    assert abs(mw2 - float((tv ** 2).mean())) < 1e-6
    g = torch.Generator().manual_seed(3)
    want_xs = x[torch.randperm(T, generator=g)[:64].numpy()]
    assert np.array_equal(xs.numpy(), want_xs)
    Hg, Hd, cnt = qgptq.expert_hessians(xt, route, torch.from_numpy(Wgu), list(range(E)), Hl, mw2, xs)
    silu = lambda v: v / (1 + np.exp(-v))  # noqa: E731
    for e in range(E):
        m = (ti == e).any(1)
        w = (tv * (ti == e)).sum(1)[m]
        xe = x64[m]
        assert cnt[e] == int(m.sum())
        hg = (xe * w[:, None] ** 2).T @ xe + 16.0 * float((tv ** 2).mean()) * (x64.T @ x64 / T)
        gg, u = np.split(xe @ Wgu[e].T.astype(np.float64), 2, 1)
        h = silu(gg) * u
        gs, us = np.split(want_xs.astype(np.float64) @ Wgu[e].T.astype(np.float64), 2, 1)
        hs = silu(gs) * us
        hd = (h * w[:, None] ** 2).T @ h + 16.0 * float((tv ** 2).mean()) * (hs.T @ hs) / 64
        assert np.allclose(Hg[e].numpy(), hg, rtol=1e-4, atol=1e-5), e
        assert np.allclose(Hd[e].numpy(), hd, rtol=1e-4, atol=1e-6), e
    Lg, Ld = qgptq.layer_mean_hessians(xt, route, lambda es: torch.from_numpy(Wgu[es]), E, batch=3)
    wsum = (tv ** 2).sum(1)
    assert np.allclose(Lg.numpy(), (x64 * wsum[:, None]).T @ x64 / T, rtol=1e-4, atol=1e-6)
    ld = np.zeros((I_, I_))
    for e in range(E):
        m = (ti == e).any(1)
        w = (tv * (ti == e)).sum(1)[m]
        gg, u = np.split(x64[m] @ Wgu[e].T.astype(np.float64), 2, 1)
        h = silu(gg) * u
        ld += (h * w[:, None] ** 2).T @ h
    assert np.allclose(Ld.numpy(), ld / T, rtol=1e-4, atol=1e-7)
    Wg, Wu = (rng.standard_normal((I_, H)) * 0.05).astype(np.float32), (rng.standard_normal((I_, H)) * 0.05).astype(np.float32)
    gw_ = (rng.standard_normal((1, H)) * 0.1).astype(np.float32)
    Hm, Hsd = qgptq.shared_hessians(xt, torch.from_numpy(Wg), torch.from_numpy(Wu), torch.from_numpy(gw_))
    sg = 1 / (1 + np.exp(-(x64 @ gw_.T.astype(np.float64))[:, 0]))
    assert np.allclose(Hm.numpy(), (x64 * sg[:, None] ** 2).T @ x64, rtol=1e-4, atol=1e-5)
    hh = silu(x64 @ Wg.T.astype(np.float64)) * (x64 @ Wu.T.astype(np.float64))
    assert np.allclose(Hsd.numpy(), (hh * sg[:, None] ** 2).T @ hh, rtol=1e-4, atol=1e-7)


@case
def gptq_stored_arrays_decode_with_spec():
    """the stored form of GPTQ codes (packed words, scale dtype, kf / NF4 scale / 8, INT6 high bits) read back by the
    spec decoders gives the core's own dequantized values"""
    torch = _torch_or_skip()
    rng = np.random.default_rng(9)
    X = rng.standard_normal((400, 256))
    Hs = torch.from_numpy(np.stack([X.T @ X] * 2)).double()
    for fmt, sdt in (("int4", "F16"), ("int4", "BF16"), ("int6", "F16"), ("kf", "F16"), ("nf4", "F16")):
        W = torch.from_numpy((rng.standard_normal((2, 32, 256)) * 0.03).astype(np.float32))
        Q, S = qgptq.gptq(W, Hs, fmt, 0.1, sdt)
        want = qgptq.dequant(Q, S, fmt).numpy()
        p = qgptq.stored(Q, S, fmt, sdt)
        if fmt == "int4":
            got = spec.int4_g128(p[".weight_packed"], p[".weight_scale"], sdt)
            assert (p[".weight_scale"].dtype == np.float16) == (sdt == "F16")
        elif fmt == "int6":
            got = spec.int6_g128(p[".weight_packed"], p[".weight_hi"], p[".weight_scale"])
        else:
            got = spec.lut4_g128_exact(p[".weight_packed"], p[".weight_scale"],
                                        spec.kf_tag() if fmt == "kf" else spec.nf4_tag())
        if fmt == "nf4":  # (NF4's levels are not fp16-exact: the engine's table is fp16(8 x level), the recipe's GPTQ
            # runs on the exact levels, as the official A-NF4 build did)
            assert np.allclose(got, want, rtol=1e-3, atol=0), fmt
        else:
            assert np.array_equal(got.astype(np.float32), want), fmt
        assert p[".weight_packed"].dtype == np.int32 and p[".weight_packed"].shape == (2, 32, 256 // 8)
    try:
        qgptq.stored(Q, S * np.float32(1.0001), "kf")
        raise AssertionError("a scale that is not fp16-exact must be refused")
    except ValueError:
        pass


FWD_CALLS = []


def _fake_forward(rows_of):
    """a stand-in for tools/q35_reference.py calib (which needs the HF Qwen4 modules): synthetic MoE / PLE rows for
    the layers the command asks for, in its output directory, with calib.done under the --key it was given"""
    def fwd(cmd, logp, env):
        out, nl = cmd[cmd.index("--out") + 1], int(cmd[cmd.index("--layers") + 1])
        FWD_CALLS.append(cmd)
        os.makedirs(out, exist_ok=True)
        for L in range(nl):
            for nm, a in rows_of(L).items():
                st.f32_to_bf16(a).view(np.int16).tofile(os.path.join(out, f"{nm}_L{L:02d}.bf16"))
        json.dump({"key": cmd[cmd.index("--key") + 1], "layers": nl, "cases": 1, "rows": 512},
                  open(os.path.join(out, "calib.done"), "w"))
        open(logp, "w").write("fake forward\n")
        return 0
    return fwd


@case
def quality_mode_tiny_end_to_end():
    """--mode quality on the tiny Qwen4 layout: plan rows (requantized-gptq), the GPTQ step as a real child process
    (_gptq in this Python), the writer taking the stored codes, read-back bounds, record, verify; targets a-kf (routed
    experts) and a (+ shared expert + PLE k / v); the codes equal an in-process GPTQ on the same rows; refusals"""
    torch = _torch_or_skip()
    rng = np.random.default_rng(3)
    rows = {L: {"moe": (rng.standard_normal((512, 256)) * 0.4).astype(np.float32)} for L in range(2)}
    rows[1]["ple"] = (rng.standard_normal((512, 256)) * 0.4).astype(np.float32)
    old = qquality.FORWARD
    qquality.FORWARD = _fake_forward(lambda L: rows[L])
    try:
        for fmt, target in (("kf", "qwen4:a-kf"), ("a", "qwen4:a")):
            with tempfile.TemporaryDirectory() as td:
                gates = {f"{Q4P}layers.{L}.mlp.shared_expert_gate.weight": _bfr(rng, (1, 256)) for L in range(2)}
                src, base, man_p, opts = _setup(td, fmt, target, src_kw={"extra": gates})
                cj = os.path.join(td, "calib.json")
                json.dump([{"id": "c0", "token_ids": list(range(100))}], open(cj, "w"))
                opts = dict(opts, calib=cj, device="cpu", ref_python=sys.executable, requant=["routed experts"] + (
                    ["shared expert", "PLE key / value proj"] if fmt == "a" else []), threads=2)
                out = os.path.join(td, "out")
                opts["out"] = out
                P = _q4(lambda: qconv.make_plan(src, target, "quality", opts))
                assert not P.refusals, P.refusals
                cls = {c["class"]: c for c in P.classes}
                assert "gptq-" in cls["routed experts"]["method"], cls["routed experts"]
                if fmt == "a":
                    assert "gptq-int4" in cls["shared expert"]["method"] and "gptq-int4" in cls["PLE key / value proj"]["method"]
                rec = _q4(lambda: qconv.convert(P, out, opts, log=lambda *a: None))
                assert rec["mode"] == "quality" and rec["quality"]["units"] == (16 if fmt == "kf" else 16 + 4 + 2), rec["quality"]
                assert not os.path.exists(out + ".work"), "the work directory stays after success"
                assert not _verify_tiny(out, full=True).errors
                S_ = st.Source(src)
                for L in range(2):
                    pre = f"{Q4P}layers.{L}.mlp."
                    x = torch.from_numpy(st.bf16_to_f32(st.f32_to_bf16(rows[L]["moe"])))
                    route, Hl, mw2, xs = qgptq.layer_prep(x, torch.from_numpy(st.bf16_to_f32(S_.get(pre + "gate.weight"))), L,
                                                          topk=8)
                    Wgu = torch.from_numpy(st.bf16_to_f32(S_.get(pre + "experts.gate_up_proj")))
                    Hg, Hd, _ = qgptq.expert_hessians(x, route, Wgu, list(range(4)), Hl, mw2, xs)
                    ef = "kf" if fmt == "kf" else "int4"
                    rcp = qgptq.QWEN4 if fmt == "kf" else qgptq.QWEN4_INT4  # (review M2: target a = q35_gptq's recipe)
                    for nm, W, Hs, dmp in (("gate_up_proj", Wgu, Hg, 0.1),
                                           ("down_proj", torch.from_numpy(st.bf16_to_f32(S_.get(pre + "experts.down_proj"))), Hd, 1.0)):
                        Q, S = qgptq.gptq(W, Hs, ef, dmp, recipe=rcp)
                        want = qgptq.stored(Q, S, ef)
                        assert np.array_equal(_tensor_of(out, pre + f"experts.{nm}.weight_packed"), want[".weight_packed"]), (fmt, L, nm)
                        assert np.array_equal(_tensor_of(out, pre + f"experts.{nm}.weight_scale"), want[".weight_scale"]), (fmt, L, nm)
                        assert not np.array_equal(_tensor_of(out, pre + f"experts.{nm}.weight_packed"),
                                                  _tensor_of(base, pre + f"experts.{nm}.weight_packed"))
                    if fmt == "a":
                        sp = pre + "shared_expert."
                        Wg, Wu = (torch.from_numpy(st.bf16_to_f32(S_.get(sp + n + ".weight"))) for n in ("gate_proj", "up_proj"))
                        Hm, Hsd = qgptq.shared_hessians(x, Wg, Wu, torch.from_numpy(st.bf16_to_f32(S_.get(pre + "shared_expert_gate.weight"))))
                        for nm, W, Hs in (("gate_up_proj", torch.cat([Wg, Wu]), Hm),
                                          ("down_proj", torch.from_numpy(st.bf16_to_f32(S_.get(sp + "down_proj.weight"))), Hsd)):
                            Q, S = qgptq.gptq(W[None], Hs[None], "int4", 0.1, "F16", recipe=rcp)
                            want = qgptq.stored(Q[0], S[0], "int4", "F16")
                            assert np.array_equal(_tensor_of(out, sp + nm + ".weight_packed"), want[".weight_packed"]), (L, nm)
                            assert np.array_equal(_tensor_of(out, sp + nm + ".weight_scale"), want[".weight_scale"]), (L, nm)
                        if L == 1:
                            xp = torch.from_numpy(st.bf16_to_f32(st.f32_to_bf16(rows[1]["ple"])))
                            Wk = torch.from_numpy(st.bf16_to_f32(S_.get(f"{Q4P}layers.1.ple.key_proj.weight")))
                            Q, S = qgptq.gptq(Wk[None], qgptq.hess(xp)[None], "int4", 0.1, "BF16", recipe=rcp)
                            want = qgptq.stored(Q[0], S[0], "int4", "BF16")
                            assert np.array_equal(_tensor_of(out, f"{Q4P}layers.1.ple.key_proj.weight_packed"), want[".weight_packed"])
                            assert np.array_equal(_tensor_of(out, f"{Q4P}layers.1.ple.key_proj.weight_scale"), want[".weight_scale"])
                S_.close()
                qc = rec["requantized_check"]["routed experts"]
                assert qc["units"] == 16 and qc["rel_err_max"] < 0.35 and qc["group_bound"] == qdelta.GPTQ_GROUP_BOUND, qc
                assert 0 < qc["gptq_out_err_max"] < qdelta.GPTQ_OUT_BOUND, qc
                assert qc["gptq_out_err_mean"] < qc["rtn_out_err_mean"], qc  # (review M1)
                assert qc["max_ratio_bound"] == round(rcp.max_ratio(ef), 4), qc
                assert rec["quality"]["recipe"]["name"] == rcp.name, rec["quality"]["recipe"]
                if fmt == "kf":  # a GPTQ unit above its output-error bound fails the run
                    old_b = qdelta.GPTQ_OUT_BOUND
                    qdelta.GPTQ_OUT_BOUND = 1e-9
                    try:
                        P2 = _q4(lambda: qconv.make_plan(src, target, "quality", dict(opts, out=out + "2")))
                        _q4(lambda: qconv.convert(P2, out + "2", dict(opts, out=out + "2"), log=lambda *a: None))
                        raise AssertionError("the output-error bound did not fail the run")
                    except qconv.Failed as ex:
                        assert "GPTQ output error" in str(ex), ex
                    finally:
                        qdelta.GPTQ_OUT_BOUND = old_b
                    assert not os.path.exists(out + "2"), "a failed run must not create its output (review N6)"
                assert rec["quality"]["gptq"]["routed experts"]["units"] == 16
                assert rec["quality"]["calibration"]["sha256"] == qcalib.sha_file(cj)
                cfg = json.load(open(os.path.join(out, "config.json")))
                assert any("gptq-" in v for v in cfg["qengine_quant"]["classes"].values()), cfg["qengine_quant"]
        with tempfile.TemporaryDirectory() as td:  # refusals before anything is written
            src, base, man_p, opts = _setup(td)
            opts["ref_python"] = sys.executable
            bad = os.path.join(td, "bad.json")
            json.dump({"x": 1}, open(bad, "w"))
            cbad = os.path.join(td, "cbad.json")
            for cs_, needle in (([{"id": "a", "token_ids": []}], "0 tokens"),
                                ([{"id": "a", "token_ids": list(range(9000))}], "9000 tokens"),
                                ([{"id": "a", "token_ids": [1, 248320]}], "not integers in [0, 248320)"),
                                ([{"id": "a", "token_ids": [1, 2.5]}], "not integers"),
                                ([{"id": "a", "token_ids": [1, -1]}], "not integers"),
                                ([{"id": "a", "token_ids": [1]}, {"id": "a", "token_ids": [2]}], "not unique")):
                json.dump(cs_, open(cbad, "w"))  # (review L6)
                P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, calib=cbad)))
                assert P.refusals and needle in P.refusals[0], (cs_[:1], P.refusals)
            for o, needle in (({"calib": bad}, "not a calibration case file"),
                              ({"calib": os.path.join(td, "none.json")}, "no such file"),
                              ({"calib": bad, "device": "gpu0"}, "not a calibration case file"),
                              ({"calib": None}, "needs --calib")):
                P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, **o)))
                assert P.refusals and needle in P.refusals[0].lower(), (o, P.refusals)
            cj = os.path.join(td, "c.json")
            json.dump([{"id": "c0", "token_ids": [1, 2, 3]}], open(cj, "w"))
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, calib=cj, device="gpu0")))
            assert P.refusals and "cpu or cuda:n" in P.refusals[0].lower(), P.refusals
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, calib=cj, ref_python=os.path.join(td, "nopy"))))
            assert P.refusals and "is missing" in P.refusals[0], P.refusals
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, calib=cj, ref_python=sys.executable)))
            assert not P.refusals and any("nothing to calibrate" in n for n in P.notes), P.notes  # the base itself
            assert any("overlap with the evaluation sets is unknown" in n for n in P.notes), P.notes  # (review M4)
            wd = os.path.join(td, "foreign")  # (review M5) a non-empty work directory that is not ours
            os.makedirs(os.path.join(wd, "x"))
            open(os.path.join(wd, "x", "mine.txt"), "w").write("user data")
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, calib=cj, ref_python=sys.executable,
                                                                               work=wd)))
            assert P.refusals and "not a qengine-convert work directory" in P.refusals[0], P.refusals
            old_os = qconv.sys.platform  # (review N1) not Linux: refused first, before the Python path check
            qconv.sys.platform = "darwin"
            try:
                P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, calib=cj,
                                                                                   ref_python=os.path.join(td, "nopy"))))
                assert P.refusals and "needs Linux" in P.refusals[0], P.refusals
            finally:
                qconv.sys.platform = old_os
    finally:
        qquality.FORWARD = old


def _hessian_file(td, src, man_p, rows, kinds=None, source=None, name="h.safetensors"):
    """a shipped Hessian file of the tiny base from synthetic MoE / PLE rows (hessians.compute_layer + assemble)"""
    import torch
    from qformats import hessians as qhs
    V = srcview.View({"dir": src, "lora": None})
    parts = os.path.join(td, "hparts_" + name)
    os.makedirs(parts, exist_ok=True)
    f32 = lambda n, e=None: torch.from_numpy(np.ascontiguousarray(srcview.unit_f32(V, n, e)))  # noqa: E731
    for L in range(2):
        x = torch.from_numpy(st.bf16_to_f32(st.f32_to_bf16(rows[L]["moe"])))
        xp = torch.from_numpy(st.bf16_to_f32(st.f32_to_bf16(rows[L]["ple"]))) if "ple" in rows[L] else None
        hs = qhs.compute_layer(x, f32, lambda n: n in V, f"{Q4P}layers.{L}.mlp.", 4, 8, xp=xp)
        st.save_file({qhs.name(L, k): v.float().numpy() for k, v in hs.items()},
                     os.path.join(parts, f"hess_L{L:02d}.safetensors"), metadata={"rows": "512"})
    V.close()
    man = json.load(open(man_p))
    out = os.path.join(td, name)
    qhs.assemble(parts, 2, out, {"family": "qwen4-35b", "source": source or man["source"],
                                 "calibration": {"file": "c.json", "set": "test", "exclude": [
                                     {"file": "the report's chat probes (built in)", "sha256": qcalib.probe_sha()}]},
                                 "cases": "1"},
                 kinds=kinds or qhs.KINDS)
    return out


@case
def quality_shipped_hessians_tiny_end_to_end():
    """(R6) --mode quality --hessians FILE: no calibration forward; the codes = GPTQ on the file's layer-mean
    Hessians (routed experts: one per layer and projection; shared expert / PLE k, v: the layer's own); refusals: both
    --calib and --hessians, a file of another base, a file without a needed class, not a Hessian file"""
    torch = _torch_or_skip()
    from qformats import hessians as qhs
    rng = np.random.default_rng(5)
    rows = {L: {"moe": (rng.standard_normal((512, 256)) * 0.4).astype(np.float32)} for L in range(2)}
    rows[1]["ple"] = (rng.standard_normal((512, 256)) * 0.4).astype(np.float32)
    old = qquality.FORWARD
    qquality.FORWARD = lambda *a, **k: (_ for _ in ()).throw(AssertionError("no forward with --hessians"))
    try:
        for fmt, target in (("kf", "qwen4:a-kf"), ("a", "qwen4:a")):
            with tempfile.TemporaryDirectory() as td:
                gates = {f"{Q4P}layers.{L}.mlp.shared_expert_gate.weight": _bfr(rng, (1, 256)) for L in range(2)}
                src, base, man_p, opts = _setup(td, fmt, target, src_kw={"extra": gates})
                hf = _hessian_file(td, src, man_p, rows)
                info, bad = qhs.load_info(hf)
                assert not bad and info["rows"] == 512 and set(info["layers"][1]) == set(qhs.KINDS), (bad, info)
                opts = dict(opts, hessians=hf, device="cpu", ref_python=sys.executable, requant=["routed experts"] + (
                    ["shared expert", "PLE key / value proj"] if fmt == "a" else []), threads=2)
                out = os.path.join(td, "out")
                opts["out"] = out
                P = _q4(lambda: qconv.make_plan(src, target, "quality", opts))
                assert not P.refusals, P.refusals
                assert any("shipped layer-mean Hessians" in n for n in P.notes), P.notes
                rec = _q4(lambda: qconv.convert(P, out, opts, log=lambda *a: None))
                assert rec["quality"]["hessian"] == "shipped" and rec["quality"]["hessians"]["sha256"] == qcalib.sha_file(hf)
                assert rec["quality"]["units"] == (16 if fmt == "kf" else 16 + 4 + 2), rec["quality"]
                assert not _verify_tiny(out, full=True).errors
                rcp = qgptq.QWEN4 if fmt == "kf" else qgptq.QWEN4_INT4
                ef = "kf" if fmt == "kf" else "int4"
                HSf = st.Source(hf)
                S_ = st.Source(src)
                h64 = lambda L, k: torch.from_numpy(HSf.get(qhs.name(L, k)).astype(np.float64))  # noqa: E731
                for L in range(2):
                    pre = f"{Q4P}layers.{L}.mlp."
                    for nm, kind, dmp in (("gate_up_proj", "moe_gate_up", 0.1), ("down_proj", "moe_down", 1.0)):
                        W = torch.from_numpy(st.bf16_to_f32(S_.get(pre + "experts." + nm)))
                        Q, S = qgptq.gptq(W, h64(L, kind).unsqueeze(0).expand(4, -1, -1).contiguous(), ef, dmp, recipe=rcp)
                        want = qgptq.stored(Q, S, ef)
                        assert np.array_equal(_tensor_of(out, pre + f"experts.{nm}.weight_packed"), want[".weight_packed"]), (fmt, L, nm)
                        assert np.array_equal(_tensor_of(out, pre + f"experts.{nm}.weight_scale"), want[".weight_scale"]), (fmt, L, nm)
                    if fmt == "a":
                        sp = pre + "shared_expert."
                        Wg, Wu = (torch.from_numpy(st.bf16_to_f32(S_.get(sp + n + ".weight"))) for n in ("gate_proj", "up_proj"))
                        for nm, W, kind in (("gate_up_proj", torch.cat([Wg, Wu]), "shared_gate_up"),
                                            ("down_proj", torch.from_numpy(st.bf16_to_f32(S_.get(sp + "down_proj.weight"))), "shared_down")):
                            Q, S = qgptq.gptq(W[None], h64(L, kind)[None], "int4", 0.1, "F16", recipe=rcp)
                            want = qgptq.stored(Q[0], S[0], "int4", "F16")
                            assert np.array_equal(_tensor_of(out, sp + nm + ".weight_packed"), want[".weight_packed"]), (L, nm)
                        if L == 1:
                            Wk = torch.from_numpy(st.bf16_to_f32(S_.get(f"{Q4P}layers.1.ple.key_proj.weight")))
                            Q, S = qgptq.gptq(Wk[None], h64(1, "ple_kv")[None], "int4", 0.1, "BF16", recipe=rcp)
                            want = qgptq.stored(Q[0], S[0], "int4", "BF16")
                            assert np.array_equal(_tensor_of(out, f"{Q4P}layers.1.ple.key_proj.weight_packed"), want[".weight_packed"])
                HSf.close()
                S_.close()
                qc = rec["requantized_check"]["routed experts"]
                assert qc["gptq_out_err_mean"] < qc["rtn_out_err_mean"], qc
                from qformats import report as qrep  # the shipped set's exclusions reach the report's overlap part
                assert qrep.calibration_overlap(out, None).startswith("ok"), qrep.calibration_overlap(out, None)
                assert not any("overlap" in n for n in P.notes), P.notes
                # the full-forward layer-mean experiment and the shipped file give the same Hessians (float32 storage)
                x = torch.from_numpy(st.bf16_to_f32(st.f32_to_bf16(rows[0]["moe"])))
                S2 = st.Source(src)
                route = qgptq.route_of(x, torch.from_numpy(st.bf16_to_f32(S2.get(Q4P + "layers.0.mlp.gate.weight"))), 4)
                Hg, Hd = qgptq.layer_mean_hessians(x, route, lambda es: torch.from_numpy(
                    st.bf16_to_f32(S2.get(Q4P + "layers.0.mlp.experts.gate_up_proj"))[es]), 4)
                S2.close()
                assert torch.allclose(Hg, h64(0, "moe_gate_up"), rtol=1e-6) and torch.allclose(Hd, h64(0, "moe_down"), rtol=1e-6)
                if fmt == "a":  # refusals
                    cj = os.path.join(td, "c.json")
                    json.dump([{"id": "c0", "token_ids": [1, 2, 3]}], open(cj, "w"))
                    P = _q4(lambda: qconv.make_plan(src, target, "quality", dict(opts, calib=cj, out=out + "x")))
                    assert P.refusals and "give one" in P.refusals[0], P.refusals
                    other = _hessian_file(td, src, man_p, rows, source={"id": "org/other", "index_sha256": "0" * 64},
                                          name="o.safetensors")
                    P = _q4(lambda: qconv.make_plan(src, target, "quality", dict(opts, hessians=other, out=out + "x")))
                    assert P.refusals and "measured on 'org/other'" in P.refusals[0], P.refusals
                    part = _hessian_file(td, src, man_p, rows, kinds=("moe_gate_up", "moe_down"), name="p.safetensors")
                    P = _q4(lambda: qconv.make_plan(src, target, "quality", dict(opts, hessians=part, out=out + "x")))
                    assert P.refusals and any("no Hessian for shared expert" in r for r in P.refusals), P.refusals
                    assert any("no Hessian for PLE key / value proj" in r for r in P.refusals), P.refusals
                    P = _q4(lambda: qconv.make_plan(src, target, "quality", dict(opts, hessians=man_p, out=out + "x")))
                    assert P.refusals and "--hessians" in P.refusals[0], P.refusals
                    P = _q4(lambda: qconv.make_plan(src, target, "quality", dict(opts, hessians=hf, out=out + "x",
                                                                                 gptq_hessian="layer-mean")))
                    assert P.refusals and "layer-mean already" in P.refusals[0], P.refusals
                    assert not os.path.exists(out + "x")
    finally:
        qquality.FORWARD = old


@case
def index_rebuild_lists_every_file_tensor():
    """(R6, the R1 finding) qformats.index.rebuild: every tensor of every *.safetensors listed (linked files too), stale
    entries dropped, a duplicate name keeps the old file when it holds it, a link index is replaced, never written
    through; convert_flash_next.py writes its index with it"""
    from qformats import index as qix
    with tempfile.TemporaryDirectory() as td:
        d, other = os.path.join(td, "ck"), os.path.join(td, "other")
        os.makedirs(d)
        os.makedirs(other)
        st.save_file({"a.w": np.zeros(2, np.float32), "dup": np.ones(2, np.float32)}, os.path.join(d, "base.safetensors"))
        st.save_file({"e.w": np.zeros(2, np.float32)}, os.path.join(other, "experts-00.safetensors"))
        os.symlink(os.path.join(other, "experts-00.safetensors"), os.path.join(d, "experts-00.safetensors"))
        st.save_file({"m.w": np.zeros(2, np.float32), "dup": np.ones(2, np.float32)}, os.path.join(d, "mtp.safetensors"))
        os.symlink(os.path.join(td, "gone.safetensors"), os.path.join(d, "dangling.safetensors"))
        old = {"a.w": "base.safetensors", "dup": "mtp.safetensors", "x.w": "layer-00.safetensors",
               "m.w": "base.safetensors"}
        json.dump({"weight_map": old}, open(os.path.join(other, "index.json"), "w"))
        os.symlink(os.path.join(other, "index.json"), os.path.join(d, qix.NAME))
        wm, stt = qix.rebuild(d)
        assert wm == {"a.w": "base.safetensors", "dup": "mtp.safetensors", "e.w": "experts-00.safetensors",
                      "m.w": "mtp.safetensors"}, wm
        assert stt["stale_removed"] == 1 and stt["moved"] == 1 and stt["files"] == 3, stt
        qix.write(os.path.join(d, qix.NAME), wm)
        assert not os.path.islink(os.path.join(d, qix.NAME))
        assert json.load(open(os.path.join(other, "index.json")))["weight_map"] == old, "written through the link"
    import inspect
    import importlib
    try:
        cfn = importlib.import_module("convert_flash_next")
    except ImportError:
        return
    assert "qindex.rebuild(a.dst, wmap)" in inspect.getsource(cfn.main)


@case
def report_builtin_prompts_and_kl_ids():
    """(R6) the report's built-in speed prompts (Qwen4 chat markup ids) and --kl-ids over a {"cases": [...]} file"""
    from qformats import report as qrep
    with tempfile.TemporaryDirectory() as td:
        d = qrep.speed_prompts(td)
        for fn, (_, ids) in qrep.SPEED_PROMPTS.items():
            got = [int(x) for x in open(os.path.join(d, fn)).read().split(",")]
            assert got == ids and ids[:3] == [248045, 846, 198] and ids[-4:] == [248068, 271, 248069, 271]
        assert qrep.speed_prompts(td, "/x") == "/x"
        cs = {"cases": [{"id": i, "token_ids": [n, n + 1]} for n, i in enumerate(qrep.QWEN4_KL_IDS[::-1] + ["extra"])]}
        p = os.path.join(td, "all.json")
        json.dump(cs, open(p, "w"))
        got = qrep.load_kl_cases(p, ["qwen4"])
        assert [c["id"] for c in got] == qrep.QWEN4_KL_IDS and len(got) == 10
        assert len(qrep.load_kl_cases(p)) == 11
        try:
            qrep.load_kl_cases(p, ["nope"])
            raise AssertionError("unknown id accepted")
        except qrep.ReportFailure as ex:
            assert "nope" in str(ex)


def _private(*mods):
    """the private tools the recipe presets reproduce (not in the public export: a SKIP there; QE_REQUIRE=private makes
    it a failure)"""
    import importlib
    T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")
    for d in (T, os.path.join(T, "qfn_quant")):
        if d not in sys.path:
            sys.path.insert(0, d)
    try:
        return [importlib.import_module(m) for m in mods]
    except ImportError as ex:
        raise Skip(f"private tool not available ({ex})", "private") from None


def _rand_wh(rng, E, N, K, dead=3, T=2000):
    import torch
    X = rng.standard_normal((T, K)) @ (np.eye(K) + 0.2 * rng.standard_normal((K, K)) / np.sqrt(K))
    X[:, dead] = 0
    H = torch.stack([torch.from_numpy(X * (1 + 0.1 * e)).t() @ torch.from_numpy(X * (1 + 0.1 * e)) for e in range(E)])
    W = torch.from_numpy((rng.standard_normal((E, N, K)) * 0.02).astype(np.float32))
    return W, H.double()


@case
def gptq_recipes_bit_identical_to_private_tools():
    """review M2 / L5: every recipe preset against the private tool it replaces, on random inputs (CPU): codes and
    scales identical (Qwen4 A-KF grids vs q35_fmt4.gptq_fmt; Qwen4 A / B INT4 vs qfn_gptq.gptq as q35_gptq calls it,
    gate_up / down / PLE dampings; Flash-Next vs qfn_gptq.gptq; 27B vs q27b_quant.gptq4, also with an indefinite H
    that takes two Cholesky retries)"""
    torch = _torch_or_skip()
    F, QG, Q27m = _private("q35_fmt4", "qfn_gptq", "q27b_quant")
    rng = np.random.default_rng(21)
    W, H = _rand_wh(rng, 3, 48, 512)
    for fmt, f in (("kf", "kf_g128_h"), ("nf4", "nf4_g128_h"), ("int4", "u4_g128_h"), ("int6", "i6_g128_h")):
        ft = F.Fmt(f)
        lev, ref = F.fixed_levels(ft.grid)
        for dmp in (0.1, 1.0):
            qa, sa = F.gptq_fmt(W, H, ft, lev, ref, dmp)
            qb, sb = qgptq.gptq(W, H, fmt, dmp, recipe=qgptq.QWEN4)
            assert torch.equal(qa, qb) and torch.equal(sa, sb), ("qwen4", fmt, dmp)
    for rec, dmp, sdt, tdt in ((qgptq.QWEN4_INT4, 0.1, "F16", torch.float16), (qgptq.QWEN4_INT4, 1.0, "F16", torch.float16),
                               (qgptq.QWEN4_INT4, 0.1, "BF16", torch.bfloat16), (qgptq.QFN, 0.01, "F16", torch.float16),
                               (qgptq.QFN, 0.01, "BF16", torch.bfloat16)):
        qa, sa = QG.gptq(W, H, tdt, damp=dmp)
        qb, sb = qgptq.gptq(W, H, "int4", dmp, sdt, recipe=rec)
        assert torch.equal(qb.long() - 8, qa.long()) and torch.equal(sa, sb), (rec.name, dmp, sdt)
    assert qgptq.QWEN4_INT4.damp == {"gate_up": 0.1, "down": 1.0, "shared": 0.1, "ple": 0.1}  # (the official
    assert qgptq.QWEN4_INT4.batch == 8 and qgptq.QWEN4_INT4.floor == 0  # A / B run's settings)
    Q27m.log = lambda *a: None
    for e in range(3):
        qa, sa = Q27m.gptq4(W[e], H[e].float(), damp=0.01)
        qb, sb = qgptq.gptq(W[e:e + 1], H[e:e + 1].float(), "int4", 0.01, "BF16", recipe=qgptq.Q27)
        assert torch.equal(qb[0].long() - 8, qa.long()) and torch.equal(sa, sb[0]), ("27b", e)
    K = 256  # an indefinite H: the damped Cholesky fails twice (0.01, then + 0.1 x mean), passes at + 1.0 x mean
    Qm, _ = np.linalg.qr(rng.standard_normal((K, K)))
    lam = 1.0 + rng.random(K)
    lam[0] = -0.6
    Hi = torch.from_numpy((Qm * lam) @ Qm.T).float()[None]
    Wi = W[:1, :, :K].contiguous()
    stt = {}
    qb, sb = qgptq.gptq(Wi, Hi, "int4", 0.01, "BF16", recipe=qgptq.Q27, stats=stt)
    qa, sa = Q27m.gptq4(Wi[0], Hi[0], damp=0.01)
    assert stt["retries"] == 2, stt
    assert torch.equal(qb[0].long() - 8, qa.long()) and torch.equal(sa, sb[0]), "27b retry path"
    try:
        qgptq.gptq(Wi, Hi, "int4", 0.01, "BF16", recipe=qgptq.QFN)
        raise AssertionError("a recipe without retries must raise on an indefinite H")
    except RuntimeError:
        pass


@case
def gptq_hessians_and_rtn_bit_identical_to_private_tools():
    """review M2: the Hessians of each recipe and the RTN fallback against the private code: q35_gptq expert_hessians
    / route_of (A / B), q35_fmt4 expert_h (A-KF), qfn_gptq run_experts' own-rows down prior with eye(1e-6) for an
    expert without rows (Flash-Next), the shared expert's gate-weighted Hessians (q35_gptq gptq_dense), and
    convert_flash_next.rtn_int4 (the --floor fallback) -- all bit for bit"""
    torch = _torch_or_skip()
    F, QG, Q35, CF = _private("q35_fmt4", "qfn_gptq", "q35_gptq", "convert_flash_next")
    rng = np.random.default_rng(4)
    T, H_, I_, E = 3000, 256, 128, 6
    x = torch.from_numpy((np.abs(rng.standard_normal((T, H_))) * 0.5).astype(np.float32))
    Wr = torch.from_numpy((rng.standard_normal((E, H_)) * 0.1).astype(np.float32))
    Wr[5] = -1.0  # expert 5 is never routed (all rows positive)
    gu = torch.from_numpy((rng.standard_normal((E, 2 * I_, H_)) * 0.05).astype(np.float32))
    route, Hl, mw2, xs = qgptq.layer_prep(x, Wr, 2, nsamp=512, topk=2, route_cpu=True)
    old_topk = Q35.TOPK
    Q35.TOPK = 2
    try:
        r2 = Q35.route_of(x, Wr)
    finally:
        Q35.TOPK = old_topk
    assert torch.equal(route[0], r2[0]) and torch.equal(route[1], r2[1])
    assert torch.equal(Hl, Q35.hess(x) / T) and mw2 == float((r2[0] ** 2).mean())
    g = torch.Generator().manual_seed(2)
    assert torch.equal(xs, x[torch.randperm(T, generator=g)[:512]])
    es = list(range(E))
    cfg = Q35.Cfg(damp=0.1, damp_dn=1.0)
    Ha, Da, ca, _ = Q35.expert_hessians(x, Wr, gu, es, cfg, torch.device("cpu"), Hl, mw2, xs, route)
    Hb, Db, cb = qgptq.expert_hessians(x, route, gu, es, Hl, mw2, xs)
    assert torch.equal(Ha, Hb) and torch.equal(Da, Db) and ca == cb and cb[5] == 0, "q35_gptq Hessians"
    Hf, Df, cf_ = F.expert_h(x, route, gu, es, Hl, mw2, xs)
    assert torch.equal(Hf, Hb) and torch.equal(Df, Db) and cf_ == cb, "q35_fmt4 Hessians"
    # Flash-Next (qfn_gptq run_experts, transcribed around its own hess(): stable expert sort, own-rows down prior)
    tv, ti = route
    e_flat = ti.reshape(-1)
    order = torch.argsort(e_flat, stable=True)
    cnt = torch.bincount(e_flat, minlength=E)
    tok, wts = order // 2, tv.reshape(-1)[order]
    starts = torch.cumsum(cnt, 0) - cnt
    Hq, Dq = [], []
    for j, e in enumerate(es):
        s0, n = int(starts[e]), int(cnt[e])
        xe, we = x[tok[s0:s0 + n]], wts[s0:s0 + n]
        Hq.append(QG.hess(xe, we) + 16.0 * mw2 * Hl)
        a_, b_ = (xe @ gu[j].t()).chunk(2, dim=-1)
        he = torch.nn.functional.silu(a_) * b_
        hd = QG.hess(he, we)
        Dq.append(hd + 16.0 * mw2 * QG.hess(he) / n if n > 0 else hd + torch.eye(I_, dtype=torch.float64) * 1e-6)
    Hn, Dn, _ = qgptq.expert_hessians(x, route, gu, es, Hl, mw2, xs, prior=qgptq.QFN.prior,
                                      prior_dn=qgptq.QFN.prior_dn, prior_dn_rows=qgptq.QFN.prior_dn_rows)
    assert torch.equal(torch.stack(Hq), Hn) and torch.equal(torch.stack(Dq), Dn), "qfn_gptq Hessians"
    Wg, Wu = gu[0, :I_], gu[0, I_:]
    gate = torch.from_numpy((rng.standard_normal((1, H_)) * 0.1).astype(np.float32))
    gw = torch.sigmoid(x @ gate.t()).squeeze(1)
    Hm, Hsd = qgptq.shared_hessians(x, Wg, Wu, gate)
    assert torch.equal(Hm, QG.hess(x, gw)) and torch.equal(Hsd, QG.hess(torch.nn.functional.silu(x @ Wg.t()) *
                                                                         (x @ Wu.t()), gw)), "shared Hessians"
    w = gu[1].clone()
    w[3, :128] = 0
    w[4, 128:] *= 1e-3
    for sdt, tdt in (("F16", torch.float16), ("BF16", torch.bfloat16)):
        q_, s_, _ = CF.rtn_int4(w, tdt)
        Qr, Sr = qgptq.rtn(w[None], "int4", sdt)
        assert np.array_equal(qgptq.stored(Qr, Sr, "int4", sdt)[".weight_packed"][0], q_.numpy()), sdt
        assert torch.equal(Sr[0], s_.float()), sdt


@case
def gptq_edge_cases_and_writer_checks():
    """review L2 (an all-zero unit: output error 0), L3 (kf / NF4 groups whose s / 8 is fp16-subnormal store
    exactly), L5 (the recipe's max ratio: 27B's signed scales reach 1 / 0.7), M1 (the writer's GPTQ checks: an
    all-zero source group that decodes to non-zeros, a group above the loose bound, GPTQ not below RTN; an RTN
    fallback unit takes the RTN bounds)"""
    torch = _torch_or_skip()
    rng = np.random.default_rng(8)
    X = rng.standard_normal((500, 256))
    Hs = torch.from_numpy(X.T @ X)[None]
    Z = torch.zeros(1, 16, 256)
    for fmt in ("int4", "kf", "int6"):
        Q, S = qgptq.gptq(Z, Hs, fmt, 0.1)
        assert qgptq.out_err(Z, qgptq.dequant(Q, S, fmt), Hs) == [0.0], fmt
        qgptq.stored(Q, S, fmt)
    W = torch.from_numpy((rng.standard_normal((1, 16, 256)) * 0.02).astype(np.float32))
    W[0, :4, :128] *= 1e-3  # absmax ~ 6e-5: s / 8 fp16-subnormal
    for fmt in ("kf", "nf4"):
        Q, S = qgptq.gptq(W, Hs, fmt, 0.1)
        p_ = qgptq.stored(Q, S, fmt)
        d_ = spec.lut4_g128_exact(p_[".weight_packed"], p_[".weight_scale"], spec.kf_tag() if fmt == "kf" else spec.nf4_tag())
        assert (S[0, :4, 0] < 8 * 2.0 ** -14).all(), S[0, :4, 0]  # (these groups' s / 8 is fp16-subnormal)
        assert np.allclose(d_, qgptq.dequant(Q, S, fmt).numpy(), rtol=1e-3 if fmt == "nf4" else 0, atol=0), fmt
    assert abs(qgptq.Q27.max_ratio("int4") - 1.01 / 0.70) < 1e-9
    assert abs(qgptq.QWEN4.max_ratio("int4") - 1.01 * 8 / 7) < 1e-9 and abs(qgptq.QWEN4.max_ratio("kf") - 1.01) < 1e-9
    assert abs(qgptq.QWEN4_INT4.max_ratio("int4") - 1.01 * 8 / 7) < 1e-9
    w = (rng.standard_normal((8, 256)) * 0.02).astype(np.float32)
    w[2, :128] = 0
    r = {"class": "routed experts"}
    ok = w.copy()
    zg = ok.copy()
    zg[2, :128] = 1e-3  # the all-zero source group decodes to non-zeros
    for qe, deq, want in (([0.01, 0.02, 0, 0, 100], ok, None),
                          ([0.01, 0.02, 0, 0, 100], zg, "group"),
                          ([0.03, 0.02, 0, 0, 100], ok, "not below the unit's RTN"),
                          ([0.0, 0.0, 0, 0, 100], ok, None),
                          ([0.03, 0.02, 1, 0, 3], ok, None)):
        c = qdelta._Checks()
        c.unit(r, "t", "u", w, deq, "int4", qe, 1.155)
        bad = c.cls["routed experts"]["bad"]
        assert (not bad) if want is None else (bad and want in bad[0]), (qe, want, bad)
    far = ok.copy()
    far[5, 128:] = ok[5, 128:] + 4 * np.abs(ok[5, 128:]).max()  # a group off by 4 x its norm (above 3.0)
    c = qdelta._Checks()
    c.unit(r, "t", "u", w, far, "int4", [0.01, 0.02, 0, 0, 100], 9.9)
    assert any("group bound 3.0" in b for b in c.cls["routed experts"]["bad"]), c.cls["routed experts"]["bad"]


@case
def quality_keys_resume_and_work_dir():
    """review H1 / M5 / L1 / N6: the forward key covers the source's content (a source rewritten in place at the same
    path is calibrated again and its codes follow the new weights; stale store files are refused), the adapter's
    config, the device; the work directory: only listed files are removed; an expert batch with a subset changed
    (gate_up of one expert, down_proj only of another); layer-mean Hessians through the writer; NaN rows stop the run"""
    torch = _torch_or_skip()
    rng = np.random.default_rng(31)
    rows = {L: {"moe": (rng.standard_normal((512, 256)) * 0.4).astype(np.float32)} for L in range(2)}
    k1 = qquality.forward_key("c" * 64, {"a": "1"}, None, "cpu", "v")
    assert k1 != qquality.forward_key("c" * 64, {"a": "2"}, None, "cpu", "v")
    assert k1 != qquality.forward_key("c" * 64, {"a": "1"}, {"weights_sha256": "w", "config_sha256": "x"}, "cpu", "v")
    assert qquality.forward_key("c" * 64, {"a": "1"}, {"weights_sha256": "w", "config_sha256": "x"}, "cpu", "v") != \
        qquality.forward_key("c" * 64, {"a": "1"}, {"weights_sha256": "w", "config_sha256": "y"}, "cpu", "v")
    assert k1 != qquality.forward_key("c" * 64, {"a": "1"}, None, "cuda:0", "v")
    old = qquality.FORWARD
    qquality.FORWARD = _fake_forward(lambda L: rows[L])
    E0 = Q4P + "layers.0.mlp.experts."

    def codes(out, nm):
        return _tensor_of(out, E0 + nm + ".weight_packed"), _tensor_of(out, E0 + nm + ".weight_scale")

    def want(src, es, nm, hess="full"):
        S_ = st.Source(src)
        x = torch.from_numpy(st.bf16_to_f32(st.f32_to_bf16(rows[0]["moe"])))
        route, Hl, mw2, xs = qgptq.layer_prep(x, torch.from_numpy(st.bf16_to_f32(S_.get(Q4P + "layers.0.mlp.gate.weight"))),
                                              0, topk=8)
        gu = torch.from_numpy(st.bf16_to_f32(S_.get(E0 + "gate_up_proj")))
        W = gu if nm == "gate_up_proj" else torch.from_numpy(st.bf16_to_f32(S_.get(E0 + "down_proj")))
        S_.close()
        if hess == "full":
            Hg, Hd, _ = qgptq.expert_hessians(x, route, gu[es], es, Hl, mw2, xs)
        else:
            lg, ld = qgptq.layer_mean_hessians(x, route, lambda e_: gu[e_], 4)
            Hg, Hd = lg[None].expand(len(es), -1, -1), ld[None].expand(len(es), -1, -1)
        Hs = Hg if nm == "gate_up_proj" else Hd
        return Hs, W[es]
    try:
        with tempfile.TemporaryDirectory() as td:
            src, base, man_p, opts = _setup(td)
            cj = os.path.join(td, "calib.json")
            json.dump([{"id": "c0", "token_ids": list(range(100))}], open(cj, "w"))
            work = os.path.join(td, "w")
            opts = dict(opts, calib=cj, device="cpu", ref_python=sys.executable, requant=["routed experts"], threads=2,
                        work=work, keep_work=True)
            del FWD_CALLS[:]
            o1 = os.path.join(td, "o1")
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, out=o1)))
            assert not P.refusals, P.refusals
            _q4(lambda: qconv.convert(P, o1, dict(opts, out=o1), log=lambda *a: None))
            m = json.load(open(os.path.join(work, qquality.MARKER)))
            assert "calib_rows/moe_L00.bf16" in m["files"] and "gptq_store/L01.safetensors" in m["files"]
            st1 = os.path.join(work, "gptq_store", "L00.safetensors")
            key1 = st.read_header(st1)[1]["key"]
            try:  # a store file is only read under its own job's key
                qquality.Store({"dir": os.path.dirname(st1), "keys": {"0": "0" * 64}, "recipe": "qwen4"}).parts(E0 + "gate_up_proj", 0)
                raise AssertionError("a store file of another job was read")
            except ValueError as ex:
                assert "another job" in str(ex), ex
            # the source rewritten in place (same path): expert 0 changed
            gates = {}
            tiny_q4_bf16(src, np.random.default_rng(7), change=lambda ts: ts.__setitem__(
                E0 + "gate_up_proj", _bfr(np.random.default_rng(99), (4, 256, 256))), extra=gates)
            o2 = os.path.join(td, "o2")
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, out=o2)))
            assert not P.refusals, P.refusals
            _q4(lambda: qconv.convert(P, o2, dict(opts, out=o2), log=lambda *a: None))
            keys = [c[c.index("--key") + 1] for c in FWD_CALLS]
            assert len(keys) == 2 and keys[0] != keys[1], keys
            assert st.read_header(st1)[1]["key"] != key1
            Hs, W = want(src, [0, 1, 2, 3], "gate_up_proj")
            Q, S = qgptq.gptq(W, Hs, "kf", 0.1)
            w_ = qgptq.stored(Q, S, "kf")
            got = codes(o2, "gate_up_proj")
            assert np.array_equal(got[0], w_[".weight_packed"]) and np.array_equal(got[1], w_[".weight_scale"])
            assert not np.array_equal(got[0], codes(o1, "gate_up_proj")[0]), "stale codes reused"
            # a foreign file inside the work directory survives the cleanup; the run's own files go
            open(os.path.join(work, "calib_rows", "user.txt"), "w").write("mine")
            o3 = os.path.join(td, "o3")
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", dict(opts, out=o3, keep_work=False)))
            _q4(lambda: qconv.convert(P, o3, dict(opts, out=o3, keep_work=False), log=lambda *a: None))
            left = sorted(os.path.relpath(os.path.join(r_, f), work) for r_, _, fs in os.walk(work) for f in fs)
            assert left == ["calib_rows/user.txt"], left
        with tempfile.TemporaryDirectory() as td:  # a subset of a batch: gate_up of expert 1, down_proj only of 2
            src, base, man_p, opts = _setup(td)
            src2 = os.path.join(td, "src2")

            def ch(ts):
                g_ = ts[E0 + "gate_up_proj"][0].copy()
                g_[1] = _bfr(np.random.default_rng(5), (256, 256))[0]
                d_ = ts[E0 + "down_proj"][0].copy()
                d_[2] = _bfr(np.random.default_rng(6), (256, 128))[0]
                ts[E0 + "gate_up_proj"] = (g_, "BF16")
                ts[E0 + "down_proj"] = (d_, "BF16")
            tiny_q4_bf16(src2, np.random.default_rng(7), change=ch)
            cj = os.path.join(td, "calib.json")
            json.dump([{"id": "c0", "token_ids": list(range(100))}], open(cj, "w"))
            for hm in ("full", "layer-mean"):
                out = os.path.join(td, "o_" + hm)
                o_ = dict(opts, calib=cj, device="cpu", ref_python=sys.executable, threads=2, out=out, gptq_hessian=hm)
                P = _q4(lambda: qconv.make_plan(src2, "qwen4:a-kf", "quality", o_))
                assert not P.refusals, P.refusals
                rec = _q4(lambda: qconv.convert(P, out, o_, log=lambda *a: None))
                assert rec["quality"]["units"] == 2, rec["quality"]
                for nm, e in (("gate_up_proj", 1), ("down_proj", 2)):
                    Hs, W = want(src2, [1, 2], nm, hm)
                    j = [1, 2].index(e)
                    Q, S = qgptq.gptq(W[j:j + 1], Hs[j:j + 1].contiguous(), "kf", 0.1 if nm == "gate_up_proj" else 1.0)
                    w_ = qgptq.stored(Q, S, "kf")
                    got = codes(out, nm)
                    assert np.array_equal(got[0][e], w_[".weight_packed"][0]), (hm, nm)
                    assert np.array_equal(got[1][e], w_[".weight_scale"][0]), (hm, nm)
                    off = codes(base, nm)
                    for o in range(4):
                        if o != e:
                            assert np.array_equal(got[0][o], off[0][o]), (hm, nm, o, "not official bytes")
            rows[1]["moe"][7, 3] = np.nan  # NaN rows: the GPTQ step stops with the layer
            out = os.path.join(td, "o_nan")
            o_ = dict(opts, calib=cj, device="cpu", ref_python=sys.executable, threads=2, out=out,
                      requant=["routed experts"])
            P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "quality", o_))
            try:
                _q4(lambda: qconv.convert(P, out, o_, log=lambda *a: None))
                raise AssertionError("NaN calibration rows did not stop the run")
            except qconv.Failed as ex:
                assert "non-finite" in str(ex), ex
            assert not os.path.exists(out)
    finally:
        qquality.FORWARD = old


@case
def quality_work_dir_claim_and_clean():
    """review M5: claim_work marks a new or empty directory, refuses a foreign non-empty one; clean_work removes only
    the listed files and the directories the run made; a directory the user made stays"""
    with tempfile.TemporaryDirectory() as td:
        new = os.path.join(td, "new")
        qquality.claim_work(new, ["calib_rows/a.bf16", "gptq_job.json"])
        os.makedirs(os.path.join(new, "calib_rows"))
        open(os.path.join(new, "calib_rows", "a.bf16"), "w").write("x")
        open(os.path.join(new, "gptq_job.json"), "w").write("{}")
        assert qquality.clean_work(new) == [] and not os.path.exists(new)
        mine = os.path.join(td, "mine")
        os.makedirs(mine)
        qquality.claim_work(mine, ["gptq.log"])
        open(os.path.join(mine, "gptq.log"), "w").write("x")
        assert qquality.clean_work(mine) == [] and os.path.isdir(mine) and not os.listdir(mine)
        open(os.path.join(mine, "keep.txt"), "w").write("x")
        assert "not a qengine-convert work directory" in qquality.work_problem(mine)
        try:
            qquality.claim_work(mine, ["x"])
            raise AssertionError("a foreign non-empty directory was claimed")
        except ValueError:
            pass
        assert qquality.clean_work(mine) == [mine] and os.path.isfile(os.path.join(mine, "keep.txt"))


@case
def report_calibration_overlap_part():
    """review M4: the report marks a quality conversion whose calibration set did not exclude the KL case file or the
    chat probes (part calibration_overlap, warn), ok when both were excluded, nothing for a fast-mode conversion"""
    from qformats import report as qreport
    with tempfile.TemporaryDirectory() as td:
        kl = os.path.join(td, "kl.json")
        json.dump([{"id": "k", "token_ids": [1, 2]}], open(kl, "w"))
        assert qreport.calibration_overlap(td, kl) is None
        for exc, want in (([], "warn"), ([{"sha256": qcalib.probe_sha()}], "warn"),
                          ([{"sha256": qcalib.probe_sha()}, {"sha256": qcalib.sha_file(kl)}], "ok")):
            json.dump({"quality": {"calibration": {"set": "x", "exclude": exc}}}, open(os.path.join(td, "qengine_convert.json"), "w"))
            assert qreport.calibration_overlap(td, kl).startswith(want), (exc, qreport.calibration_overlap(td, kl))
        json.dump({"quality": {"calibration": {"file": "own.json"}}}, open(os.path.join(td, "qengine_convert.json"), "w"))
        assert "unknown" in qreport.calibration_overlap(td, kl)
        json.dump({"mode": "fast"}, open(os.path.join(td, "qengine_convert.json"), "w"))
        assert qreport.calibration_overlap(td, kl) is None


def _tiny_tokenizer(p):
    """a word-level tokenizer with the chat markup tokens (tokenizers library)"""
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {"[UNK]": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    words = [f"w{i}" for i in range(4000)]
    t.add_tokens(words)
    t.save(p)
    return t


@case
def calib_fetch_and_build_tiny():
    """the calibration set from stand-in files (no network): fetch refuses a foreign directory and a size mismatch,
    records sha256; build reads every pool, fills the quotas, drops sequences sharing a 12-gram with an --exclude file,
    parts are disjoint; a changed file is refused"""
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        raise Skip("tokenizers not installed", "tokenizers") from None
    import gzip
    import io
    rng = np.random.default_rng(1)
    text = lambda n: " ".join(f"w{int(i)}" for i in rng.integers(3, 4000, n))  # noqa: E731
    body = {}
    for name, repo, rev, file, size, sha in qcalib.FILES:
        if name.startswith("c4_"):
            raw = "".join(json.dumps({"text": text(400), "url": "u"}) + "\n" for _ in range(30)).encode()
        elif name == "oasst2":
            raw = "".join(json.dumps({"prompt": {"role": "prompter", "text": text(30), "replies": [
                {"role": "assistant", "text": text(60), "rank": 1, "replies": []},
                {"role": "assistant", "text": text(60), "rank": 0, "replies": []}]}}) + "\n" for _ in range(40)).encode()
        elif name == "code_alpaca":
            raw = json.dumps([{"instruction": text(20), "input": "", "output": text(80)} for _ in range(40)]).encode()
        elif name == "magicoder":
            raw = "".join(json.dumps({"problem": text(40), "solution": text(120)}) + "\n" for _ in range(40)).encode()
        elif name == "codeparrot":
            raw = "".join(json.dumps({"repo_name": "r", "path": "p.py", "content": text(400)}) + "\n" for _ in range(30)).encode()
        elif name.startswith("hermes"):
            raw = json.dumps([{"conversations": [{"from": "system", "value": text(20)}, {"from": "human", "value": text(20)},
                                                 {"from": "gpt", "value": text(60)}]} for _ in range(40)]).encode()
        else:
            raw = json.dumps([{"instruction": text(30), "output": text(90)} for _ in range(40)]).encode()
        if file.endswith(".gz"):
            raw = gzip.compress(raw)
        body[f"{repo}@{rev}/{file}"] = raw

    class R:
        def __init__(self, b):
            self.b = io.BytesIO(b)

        def read(self, n=-1):
            return self.b.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    import hashlib
    pin = {k: (len(b), hashlib.sha256(b).hexdigest()) for k, b in body.items()}
    old = qcalib.FILES
    assert all(len(x) == 6 and isinstance(x[4], int) and len(x[5]) == 64 for x in old), "every file pinned (review M3)"
    qcalib.FILES = [(n, r, v, f) + pin[f"{r}@{v}/{f}"] for n, r, v, f, _, _ in old]
    try:
        def opener(req, timeout=None):
            u = req.full_url.split("/datasets/", 1)[1]
            repo, rest = u.split("/resolve/", 1)
            rev, f = rest.split("/", 1)
            assert req.full_url.startswith("https://huggingface.co/datasets/"), req.full_url
            return R(body[f"{repo}@{rev}/{f}"])
        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "raw")
            os.makedirs(raw)
            open(os.path.join(raw, "other.txt"), "w").write("x")
            try:
                qcalib.fetch(raw, log=lambda *a: None, opener=opener)
                raise AssertionError("a directory with other files must be refused")
            except ValueError as ex:
                assert "new, empty directory" in str(ex)
            os.remove(os.path.join(raw, "other.txt"))
            srcs = qcalib.fetch(raw, log=lambda *a: None, opener=opener)
            assert len(srcs) == len(qcalib.FILES) and all(len(s["sha256"]) == 64 for s in srcs)
            json.dump([dict(x, sha256="0" * 64) for x in srcs], open(os.path.join(raw, "sources.json"), "w"))
            tokp = os.path.join(td, "tokenizer.json")
            tok = _tiny_tokenizer(tokp)
            out = os.path.join(td, "calib.json")
            rec = qcalib.build(raw, tokp, out, budget=6000, maxlen=256, log=lambda *a: None)  # (sources.json ignored)
            cases = json.load(open(out))
            assert [e["sha256"] for e in rec["exclude"]] == [qcalib.probe_sha()], rec["exclude"]  # (review M4)
            assert qcalib.overlap_note(rec) is None and "this KL case file" in qcalib.overlap_note(rec, "f" * 64)
            assert rec["sequences"] == len(cases) and set(rec["tokens_per_pool"]) == set(qcalib.QUOTA), rec["tokens_per_pool"]
            assert all(len(c["token_ids"]) <= 256 for c in cases)
            assert rec["tokens"] >= 0.9 * 6000, rec["tokens"]
            im = tok.token_to_id("<|im_start|>")
            assert any(im in c["token_ids"] for c in cases) and any(im not in c["token_ids"] for c in cases)
            ex = os.path.join(td, "kl.json")  # an evaluation case sharing 12 tokens with one calibration sequence
            json.dump({"cases": [{"id": "k", "token_ids": [7, 7] + cases[3]["token_ids"][20:32] + [9]}]}, open(ex, "w"))
            out2 = os.path.join(td, "calib2.json")
            rec2 = qcalib.build(raw, tokp, out2, budget=6000, maxlen=256, exclude=[ex], log=lambda *a: None)
            assert sum(rec2["dropped_12gram"].values()) >= 1, rec2["dropped_12gram"]
            k3 = cases[3]["src"]  # (review N5) the drop is refilled: the pool still meets its quota
            assert rec2["tokens_per_pool"][k3] >= qcalib.QUOTA[k3] * 6000 or k3 in rec2["quota_shortfall_tokens"], rec2
            assert rec2["tokens"] >= rec["tokens"] - 256, (rec2["tokens"], rec["tokens"])
            assert qcalib.overlap_note(rec2, qcalib.sha_file(ex)) is None
            nok = os.path.join(td, "nok.json")  # (review N3) an exclude file without token ids: a clear refusal
            json.dump([{"id": "a", "text": "x"}], open(nok, "w"))
            try:
                qcalib.build(raw, tokp, out2, budget=6000, maxlen=256, exclude=[nok], log=lambda *a: None)
                raise AssertionError("an exclude file without token_ids must be refused")
            except ValueError as ex_:
                assert "not a case file" in str(ex_), ex_
            from qformats import report as qreport  # the built-in probes drop a sequence that holds their text
            old_pr = qreport.PROBES
            qreport.PROBES = [("p", " ".join(tok.id_to_token(i) for i in cases[5]["token_ids"][30:44]), "w1 w2")]
            try:
                rec3 = qcalib.build(raw, tokp, os.path.join(td, "calib3.json"), budget=6000, maxlen=256, log=lambda *a: None)
                assert sum(rec3["dropped_12gram"].values()) >= 1, rec3["dropped_12gram"]
                assert rec3["exclude"][0]["sha256"] == qcalib.probe_sha()
                rec4 = qcalib.build(raw, tokp, os.path.join(td, "calib3.json"), budget=6000, maxlen=256, log=lambda *a: None, default_exclude=False)
                assert not rec4["dropped_12gram"] and not rec4["exclude"]
                assert "chat probes" in qcalib.overlap_note(rec4)
            finally:
                qreport.PROBES = old_pr
            g = qcalib.grams([{"token_ids": [7, 7] + cases[3]["token_ids"][20:32] + [9]}])
            assert not any(tuple(c["token_ids"][i:i + 12]) in g for c in json.load(open(out2))
                           for i in range(len(c["token_ids"]) - 11))
            pa, pb = os.path.join(td, "a.json"), os.path.join(td, "b.json")
            qcalib.build(raw, tokp, pa, budget=6000, maxlen=256, part=(0, 2), log=lambda *a: None)
            qcalib.build(raw, tokp, pb, budget=6000, maxlen=256, part=(1, 2), log=lambda *a: None)
            ia = [c["token_ids"] for c in json.load(open(pa))]
            ib = [c["token_ids"] for c in json.load(open(pb))]
            assert sorted(map(tuple, ia + ib)) == sorted(tuple(c["token_ids"]) for c in cases) and not set(map(tuple, ia)) & set(map(tuple, ib))
            n, t, r = qquality.calib_info(out)
            assert n == len(cases) and r["cases_sha256"] == qcalib.sha_file(out)
            with open(os.path.join(raw, qcalib.local_name("code_alpaca", "code_alpaca_20k.json")), "ab") as f:
                f.write(b" ")
            try:
                qcalib.build(raw, tokp, out, budget=6000, maxlen=256, log=lambda *a: None)
                raise AssertionError("a changed file must be refused")
            except ValueError as ex:
                assert "not the pinned file" in str(ex), ex
        good = list(qcalib.FILES)
        for what, files in (("bytes", [(n, r, v, f, s + 1, h) for n, r, v, f, s, h in good]),
                            ("sha256", [(n, r, v, f, s, "0" * 64) for n, r, v, f, s, _ in good])):
            with tempfile.TemporaryDirectory() as td:  # a download that is not the pinned file is never kept
                qcalib.FILES = files
                try:
                    qcalib.fetch(td, log=lambda *a: None, opener=opener)
                    raise AssertionError(f"a {what} mismatch must be refused")
                except ValueError as ex:
                    assert "the pinned file has" in str(ex) and "not kept" in str(ex), ex
                assert not [x for x in os.listdir(td) if x != "sources.json"], os.listdir(td)
    finally:
        qcalib.FILES = old


@case
def assets_subfolder_and_asset_files_skipped():
    """(review H1 of R6) release assets live in BASE/qengine-assets/ (the default manifest path); a qengine_* file in
    the checkpoint root is no checkpoint file: official_files / manifest / index / verify skip it (verify warns: the
    engine maps every top-level *.safetensors); a fast conversion finds the manifest in the subfolder"""
    from qformats import index as qix
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        files0 = qdelta.official_files(base)
        stray = os.path.join(base, "qengine_hessians.safetensors")
        st.save_file({"model.language_model.layers.0.moe_gate_up": np.eye(4, dtype=np.float32)}, stray,
                     metadata={"format": "qengine-hessians"})
        assert qdelta.official_files(base) == files0 and "qengine_hessians.safetensors" not in st.tensor_files(base)
        wm, _ = qix.rebuild(base)
        assert not any(k.endswith(".moe_gate_up") for k in wm) and "qengine_hessians.safetensors" not in set(wm.values())
        qix.write(os.path.join(base, qix.NAME), wm)
        man2 = os.path.join(td, "man2.json")  # the manifest still builds (no "tensor no rule places" refusal)
        _q4(lambda: qconv.build_manifest(base, src, "qwen4:a-kf", man2, source_id="org/tiny-bf16", log=lambda *a: None))
        assert "qengine_hessians.safetensors" not in json.load(open(man2))["files"]
        r = _verify_tiny(base)
        assert not r.errors, r.errors
        assert any("qengine_hessians.safetensors in the checkpoint root" in w for w in r.warnings), r.warnings
        os.remove(stray)
        assert qdelta.default_manifest(base) == os.path.join(base, st.ASSET_DIR, "qengine_manifest.json")
        os.makedirs(os.path.join(base, st.ASSET_DIR))
        os.replace(man_p, os.path.join(base, st.ASSET_DIR, "qengine_manifest.json"))
        st.save_file({"x": np.zeros(2, np.float32)}, os.path.join(base, st.ASSET_DIR, "qengine_hessians.safetensors"))
        o = {k: v for k, v in opts.items() if k != "manifest"}
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "auto", o))
        assert not P.refusals and P.borrowed["base"]["manifest"] == "qengine_manifest.json", P.refusals
        assert qdelta.official_files(base) == files0
        assert not any("qengine" in w for w in _verify_tiny(base).warnings)
        os.replace(os.path.join(base, st.ASSET_DIR, "qengine_manifest.json"), os.path.join(base, "qengine_manifest.json"))
        assert qdelta.default_manifest(base) == os.path.join(base, "qengine_manifest.json")  # (a local manifest)


@case
def quality_inputs_refused_outside_quality_mode():
    """(review M2 of R6) --calib / --hessians / --device / --work ... in mode auto / fast: refused, never ignored"""
    with tempfile.TemporaryDirectory() as td:
        src, base, man_p, opts = _setup(td)
        for extra in ({"hessians": "/x/h.safetensors"}, {"calib": "/x/c.json"}, {"device": "cuda:0"},
                      {"work": os.path.join(td, "w")}, {"keep_work": True}, {"threads": 4}):
            for mode in ("auto", "fast"):
                P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", mode, dict(opts, **extra)))
                assert P.refusals and "quality-mode input" in P.refusals[0] and "--mode quality" in P.refusals[0], \
                    (extra, mode, P.refusals)
        P = _q4(lambda: qconv.make_plan(src, "qwen4:a-kf", "auto", dict(opts, device="")))
        assert not P.refusals, P.refusals


@case
def hessian_source_by_index_sha_widths_and_nan():
    """(review M1 / L2 of R6) the Hessian file's BF16 source is matched by its index sha256 (ids are labels: a note
    when they differ); another sha is refused with advice both ways; a wrong shared_down width and NaN in a needed
    matrix are refused at plan time"""
    from qformats import hessians as qhs
    sha = "a" * 64
    info = {"family": "qwen4-35b", "form": "layer-mean", "source": {"id": "Qwen/Qwen4-35B-A3B", "index_sha256": sha},
            "layers": {0: {"moe_gate_up": 8, "moe_down": 4, "shared_gate_up": 8, "shared_down": 6}}}
    man = {"source": {"id": "Qwen4-35B-A3B", "index_sha256": sha}}
    jobs = {0: [{"bname": Q4P + "layers.0.mlp.experts.gate_up_proj", "class": "routed experts"},
                {"bname": Q4P + "layers.0.mlp.shared_expert.down_proj", "class": "shared expert"}]}
    w = {"moe_gate_up": 8, "moe_down": 4, "shared_gate_up": 8, "shared_down": 6}
    bad, notes = qhs.check(info, man, "qwen4-35b", jobs, w)
    assert not bad and len(notes) == 1 and "index sha256 equal" in notes[0], (bad, notes)
    bad, _ = qhs.check(info, {"source": {"id": "Qwen/Qwen4-35B-A3B", "index_sha256": "b" * 64}}, "qwen4-35b", jobs, w)
    assert bad and "another BF16 checkpoint" in bad[0] and "qengine-assets" in bad[0], bad
    bad, _ = qhs.check(info, {"source": {"id": "other", "index_sha256": None}}, "qwen4-35b", jobs, w)
    assert bad and "no index sha256" in bad[0], bad
    bad, _ = qhs.check(info, man, "qwen4-35b", jobs, dict(w, shared_down=7))
    assert bad and "shared_down is [6, 6], the model needs [7, 7]" in bad[0], bad
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "h.safetensors")
        h = np.eye(8, dtype=np.float32)
        h[1, 2] = np.nan
        st.save_file({qhs.name(0, "moe_gate_up"): h, qhs.name(0, "shared_down"): np.eye(6, dtype=np.float32)}, p)
        assert qhs.nonfinite(p, {0: jobs[0][1:]}) == []
        r = qhs.nonfinite(p, jobs)
        assert r and "non-finite values in " + qhs.name(0, "moe_gate_up") in r[0], r
    import inspect
    src_ = inspect.getsource(qhs.assemble)
    assert "time.strftime" not in src_, "the Hessian file must carry no build date by default"


@case
def kl_ids_keep_score_from_and_report_refusals_first():
    """(review L5 / L12 of R6) --kl-ids keeps each case's score_from; --kl-ids without --kl-cases and a wrong
    --official are refused before the work directory is created"""
    from qformats import report as qrep
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "c.json")
        json.dump([{"id": "a", "token_ids": [1, 2, 3], "score_from": 1}, {"id": "b", "token_ids": [4, 5]}], open(p, "w"))
        assert qrep.load_kl_cases(p) == qrep.load_kl_cases(p, ["a", "b"])
        assert qrep.load_kl_cases(p, ["a"])[0]["score_from"] == 1
        work = os.path.join(td, "work")
        try:
            qrep.run(td, td, work, src=td, kl_ids=["qwen4"])
            raise AssertionError("--kl-ids without --kl-cases accepted")
        except qrep.Refusal as ex:
            assert "--kl-cases" in str(ex), ex
        assert not os.path.exists(work), "the work directory was created before the refusal"


def _release_tools():
    """tools/release (export_public, public_guard): private, not in the public export (a counted SKIP there)"""
    import importlib
    R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "release")
    if not os.path.isfile(os.path.join(R, "export_public.py")):
        raise Skip("tools/release not in this tree", "private")
    sys.path.insert(0, R)
    try:
        return importlib.import_module("export_public"), importlib.import_module("public_guard")
    finally:
        sys.path.remove(R)


@case
def export_scrub_ast_check_required_rules_and_guard():
    """(review L1 / M3 / L11 of R6) the export's generic scrub may change comments / docstrings only (Python: AST
    without docstrings compared; other code: only after a comment marker); a "required" clean rule without its match
    stops the export; the guard catches /dataN/, any /home/<user>/ and the local user name. (The private strings are
    built by concatenation: this file is exported and scanned itself.)"""
    ex, guard = _release_tools()
    r1, r2, D2, HM = "c32_fix" + ".md", "flash_next_port" + ".md", "/da" + "ta2/", "/ho" + "me/"
    py = f'def f():\n    """doc (see {r1})"""\n    x = 1  # see {r2}\n    return open("model_card" + ".md").read()\n'
    py = py.replace('"model_card" + ".md"', '"model_' + 'card.md"')
    out = ex.generic_scrub(py)
    assert out != py
    bad = ex.scrub_check("t.py", py, out)
    assert bad and "changed code" in bad[0], bad
    ok = f'def f():\n    """doc (see {r1})"""\n    return 1  # ({r2})\n'
    assert ex.generic_scrub(ok) != ok and ex.scrub_check("t.py", ok, ex.generic_scrub(ok)) == []
    cpp = f'int x = f(1);  // see {r2}\nint y = g(); // ({r1})\n'
    assert ex.generic_scrub(cpp) != cpp and ex.scrub_check("t.cpp", cpp, ex.generic_scrub(cpp)) == []
    cpp1 = f'int x = f("a_{r1}");  // see {r2}\n'
    assert ex.scrub_check("t.cpp", cpp1, ex.generic_scrub(cpp1)), "a code string changed by the scrub must be caught"
    cpp2 = 'auto p = open_file(); /* x */\nint y = g();\n'
    assert ex.scrub_check("t.cpp", cpp2, cpp2.replace("open_file()", "open_file")) != []
    ex.FATAL.clear()
    rp = "tools/q35_reference.py"
    rules = {rp: [{"path": rp, "old": f'SRC = "{D2}x"\n', "new": 'SRC = ""\n', "required": True}]}
    ex.clean(rp, f'SRC = "{D2}y"\n'.encode(), rules, [])
    assert ex.FATAL and "required clean rule" in ex.FATAL[0], ex.FATAL
    ex.FATAL.clear()
    ex.clean(rp, f'SRC = "{D2}x"\n'.encode(), rules, [])
    assert not ex.FATAL, ex.FATAL
    for t, want in ((f'SRC = "{D2}models/x"', True), ("cd /da" + "ta/x", True), ("/da" + "ta3/a/b", True),
                    (HM + "bob/models", True), ("squeue -u " + "kr" + "is", True), ("/mnt/qe-swap", False),
                    ("Copyright (c) 2026 Krzysztof", False), ("models/data/x", False), ("~" + D2 + "x", False)):
        got = bool(guard.check_content("a.py", t.encode()))
        assert got == want, (t, got)


@case
def assets_bases_ids_and_public_excludes():
    """(review L3 / N5 of R6) assets: one --base per target and directory, Qwen4 targets only, a published id each
    (A-NF4 has none: --base-id); folders by target; private exclusion file names never shipped"""
    from qformats import assets as qas
    assert qas.check_bases([("qwen4:a-kf", "/a"), ("qwen4:a", "/b")]) == []
    assert any("given twice" in r for r in qas.check_bases([("qwen4:a-kf", "/a"), ("qwen4:a-kf", "/b")]))
    assert any("same directory" in r for r in qas.check_bases([("qwen4:a-kf", "/a"), ("qwen4:a", "/a")]))
    assert any("--base-id qwen4:a-nf4" in r for r in qas.check_bases([("qwen4:a-nf4", "/a")]))
    assert qas.check_bases([("qwen4:a-nf4", "/a")], {"qwen4:a-nf4": "me/A-NF4"}) == []
    assert any("a Qwen4 target" in r for r in qas.check_bases([("qfn:d2", "/a")]))
    assert qas.folder_of("qwen4:a-kf") == "qwen4-a-kf"
    ex = qas.public_exclude([{"file": "cases.json", "sha256": "1"}, {"file": "all-cases.json", "sha256": "2"},
                             {"file": "the report's chat probes (built in)", "sha256": "3"}])
    assert [e["file"] for e in ex] == ["an evaluation case file (sha256 only)", "all-cases.json",
                                       "the report's chat probes (built in)"] and [e["sha256"] for e in ex] == ["1", "2", "3"]


# ---------------------------------------------------------------- tools/convert_flash_next.py / convert_ngram_fp8.py
# (need torch, as the converter does; skipped without it)
try:
    import contextlib
    import io
    import subprocess
    import torch  # noqa: F401
    import convert_flash_next as cfn
except ImportError:
    cfn = None


def converter_case(fn):
    if cfn is None:
        print(f"skip {fn.__name__} (no torch)")
        return fn

    def run():  # the converter refuses with SystemExit: a failed case, not the end of the run
        try:
            fn()
        except SystemExit as ex:
            raise AssertionError(f"SystemExit: {ex}") from None
    run.__name__ = fn.__name__
    case(run)
    return fn


class TinyQwen4(families.Qwen4_35B):
    """Qwen4-35B-A3B names with 4 experts, H 256, I 128 (the converter's module constants are patched to these)"""
    NE, H, I = 4, 256, 128
    LAYERS = 1


@contextlib.contextmanager
def tiny_converter():
    f = TinyQwen4()
    new = {"FAM": f, "NE": f.NE, "H": f.H, "I": f.I, "P": f.P, "GPTQ_DENSE": f.GPTQ_DENSE, "RTN_BF16": f.RTN_BF16}
    old = {k: getattr(cfn, k) for k in new}
    for k, v in new.items():
        setattr(cfn, k, v)
    try:
        yield f
    finally:
        for k, v in old.items():
            setattr(cfn, k, v)


Q4_CFG = {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}
Q4_ATTN = {"q_proj": (512, 256), "k_proj": (128, 256), "v_proj": (128, 256), "o_proj": (256, 256)}


def bf16_rand(*shape):
    return st.f32_to_bf16((RNG.standard_normal(shape) * 0.02).astype(np.float32)), "BF16"


def mtp_src(d, qkvo=(), edit=None):
    """a tiny Qwen4 source: the trunk's full-attention q/k/v/o (BF16, they fix the MTP shapes) and an MTP layer with
    quantized per-expert experts (auto_gptq v1, negative fp16 scales), a BF16 shared expert, q/k/v/o (quantized: qkvo),
    fc_*, router and a norm. edit(ts) changes the tensors before they are written. Returns {(e, m): (tensors, q, s)}."""
    f = TinyQwen4
    ts, ref = {}, {}
    for m, (n, k) in Q4_ATTN.items():
        ts[f"{f.P}layers.0.self_attn.{m}.weight"] = bf16_rand(n, k)
    for e in range(f.NE):
        for m, (n, k) in (("gate_proj", (f.I, f.H)), ("up_proj", (f.I, f.H)), ("down_proj", (f.H, f.I))):
            t, q, s = gptq_tensors(n, k)
            ts.update({f"mtp.layers.0.mlp.experts.{e}.{m}.{x}": v for x, v in t.items()})
            ref[(e, m)] = (t, q, s)
    for m, (n, k) in (("gate_proj", (f.I, f.H)), ("up_proj", (f.I, f.H)), ("down_proj", (f.H, f.I))):
        ts[f"mtp.layers.0.mlp.shared_expert.{m}.weight"] = bf16_rand(n, k)
    for m, (n, k) in Q4_ATTN.items():
        if m in qkvo:
            t, q, s = gptq_tensors(n, k)
            ts.update({f"mtp.layers.0.self_attn.{m}.{x}": v for x, v in t.items()})
            ref[("attn", m)] = (t, q, s)
        else:
            ts[f"mtp.layers.0.self_attn.{m}.weight"] = bf16_rand(n, k)
    ts["mtp.fc_embedding.weight"], ts["mtp.fc_hidden.weight"] = bf16_rand(256, 256), bf16_rand(256, 256)
    ts["mtp.layers.0.mlp.gate.weight"] = bf16_rand(f.NE, 256)
    ts["mtp.layers.0.input_layernorm.weight"] = (st.f32_to_bf16(np.ones(256, np.float32)), "BF16")
    if edit:
        edit(ts)
    write_src(d, ts, Q4_CFG, qcfg=GPTQ_CFG)
    return ref


class NoPool:
    """stands in for main()'s worker pool: every run_main call expects a refusal or --config-only, so reaching the pool
    fails the case at once (a forked worker of this torch process could hang instead)"""
    def __init__(self, *a, **k):
        raise AssertionError("main() reached the worker pool: a refusal or --config-only was expected")


def run_main(src, dst, *extra):
    """convert_flash_next.main() on src -> dst: (SystemExit message or None, stdout). QE_NGRAM_EXTERNAL from the shell is
    set aside (the fixtures have no n-gram table)"""
    argv, out, ng, pool = sys.argv, io.StringIO(), os.environ.pop("QE_NGRAM_EXTERNAL", None), cfn.ProcessPoolExecutor
    sys.argv = ["convert_flash_next.py", "--src", src, "--dst", dst, "--workers", "1", "--layers", "0", *extra]
    cfn.ProcessPoolExecutor = NoPool
    try:
        with contextlib.redirect_stdout(out):
            cfn.main()
        return None, out.getvalue()
    except SystemExit as ex:
        return str(ex), out.getvalue()
    finally:
        sys.argv, cfn.ProcessPoolExecutor = argv, pool
        if ng is not None:
            os.environ["QE_NGRAM_EXTERNAL"] = ng


def gptq_ref_dequant(q, s):
    """the codes q [N, K] times the group scales s [K/128, N] -> fp32 [N, K]"""
    return (q * np.repeat(s.T, 128, axis=1)).astype(np.float32)


@converter_case
def mtp_quantized_repack_bitexact():
    with tiny_converter() as f, tempfile.TemporaryDirectory() as td:
        src, dst, d0 = (os.path.join(td, x) for x in ("src", "dst", "d0"))
        ref = mtp_src(src)
        os.makedirs(dst)
        _, _, stats, _ = cfn.conv_mtp((src, dst, 2))
        assert stats["mtp.experts_bitexact"] is True and stats["mtp.experts_verified"] == 6, stats
        O = st.Source(os.path.join(dst, "mtp-int4.safetensors"))
        pre = "mtp.layers.0.mlp.experts."
        gq, gs = O.get(pre + "gate_up_proj.weight_packed"), O.get(pre + "gate_up_proj.weight_scale")
        dq, ds = O.get(pre + "down_proj.weight_packed"), O.get(pre + "down_proj.weight_scale")
        for e in range(f.NE):  # the source words and fp16 scales as they are (transposed), negative scales included
            for m, qq, ss, r0 in (("gate_proj", gq, gs, 0), ("up_proj", gq, gs, f.I), ("down_proj", dq, ds, 0)):
                t, q, s = ref[(e, m)]
                n = q.shape[0]
                assert np.array_equal(qq[e, r0:r0 + n], t["qweight"].T), (e, m)
                assert np.array_equal(ss[e, r0:r0 + n].view(np.uint16), t["scales"].T.view(np.uint16)), (e, m)
                mine = cfn.dequant_ours(torch.from_numpy(np.ascontiguousarray(qq[e, r0:r0 + n])),
                                        torch.from_numpy(np.ascontiguousarray(ss[e, r0:r0 + n]))).numpy()
                assert np.array_equal(mine, gptq_ref_dequant(q, s)), (e, m)
        assert (gs.astype(np.float32) < 0).any(), "the fixture has no negative scale"
        os.makedirs(d0)
        _, _, st0, _ = cfn.conv_mtp((src, d0, 0))
        assert st0["mtp.experts_bitexact"] == "not checked" and st0["mtp.experts_verified"] == 0, st0


@converter_case
def mtp_bf16_writes_bf16_qkvo_and_shared_names_match():
    with tiny_converter(), tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
        ref = mtp_src(src, qkvo=("q_proj", "k_proj", "v_proj", "o_proj"))
        os.makedirs(dst)
        cfn.conv_mtp_bf16((src, dst))
        cfn.conv_mtp((src, dst, 1))
        A = st.Source(os.path.join(dst, "mtp.safetensors"))
        B = st.Source(os.path.join(dst, "mtp-int4.safetensors"))
        for m in Q4_ATTN:
            k = f"mtp.layers.0.self_attn.{m}.weight"
            _, q, s = ref[("attn", m)]
            assert A.dtype(k) == "BF16" and np.array_equal(A.get(k).view(np.uint16), st.f32_to_bf16(gptq_ref_dequant(q, s))), m
            assert f"mtp.layers.0.self_attn.{m}.weight_packed" not in B, f"an INT4 copy of the quantized {m}"
        assert not any(".mlp.experts." in k for k in A.where), "quantized MTP experts in mtp.safetensors"
        both = sorted(set(A.where) & set(B.where))
        assert both, "no tensor in both files"
        for k in both:
            assert A.dtype(k) == B.dtype(k) and A.get(k).tobytes() == B.get(k).tobytes(), k


@converter_case
def converter_refuses_before_writing():
    P_MTP = "mtp.layers.0."

    def shared_q(ts):
        del ts[P_MTP + "mlp.shared_expert.gate_proj.weight"]
        t, _, _ = gptq_tensors(128, 256)
        ts.update({f"{P_MTP}mlp.shared_expert.gate_proj.{x}": v for x, v in t.items()})

    def fused_q(ts):
        for k in [k for k in ts if k.startswith(P_MTP + "mlp.experts.")]:
            del ts[k]
        t, _, _ = gptq_tensors(256, 256)
        ts.update({f"{P_MTP}mlp.experts.gate_up_proj.{x}": v for x, v in t.items()})

    def fc_q(ts):
        del ts["mtp.fc_embedding.weight"]
        t, _, _ = gptq_tensors(256, 256)
        ts.update({f"mtp.fc_embedding.{x}": v for x, v in t.items()})

    def orphan(ts):
        ts[P_MTP + "self_attn.q_proj.scales"] = np.zeros((2, 512), np.float16)

    def expert_shape(ts):
        t, _, _ = gptq_tensors(128, 128)  # gate_proj with K 128 instead of H 256
        ts.update({f"{P_MTP}mlp.experts.1.gate_proj.{x}": v for x, v in t.items()})

    def attn_shape(ts):
        del ts[P_MTP + "self_attn.q_proj.weight"]
        t, _, _ = gptq_tensors(256, 256)  # q_proj with N 256, the trunk's is 512
        ts.update({f"{P_MTP}self_attn.q_proj.{x}": v for x, v in t.items()})

    def incomplete(ts):
        for x in ("qweight", "qzeros", "scales"):
            del ts[f"{P_MTP}mlp.experts.3.down_proj.{x}"]

    def other_q(ts):  # a quantized MTP router
        del ts[P_MTP + "mlp.gate.weight"]
        ts.update({f"{P_MTP}mlp.gate.{x}": v for x, v in gptq_tensors(128, 256)[0].items()})

    def mixed_fused(ts):  # quantized per-expert experts and a fused BF16 down_proj
        ts[P_MTP + "mlp.experts.down_proj"] = bf16_rand(TinyQwen4.NE, TinyQwen4.H, TinyQwen4.I)

    def fused_half(ts):  # fused BF16 experts: down_proj without gate_up_proj
        for k in [k for k in ts if k.startswith(P_MTP + "mlp.experts.")]:
            del ts[k]
        ts[P_MTP + "mlp.experts.down_proj"] = bf16_rand(TinyQwen4.NE, TinyQwen4.H, TinyQwen4.I)

    def both(ts):  # q_proj as .weight and as .qweight
        ts.update({f"{P_MTP}self_attn.q_proj.{x}": v for x, v in gptq_tensors(512, 256)[0].items()})

    def expert_name(ts):  # experts.01 next to experts.1
        ts.update({f"{P_MTP}mlp.experts.01.gate_proj.{x}": v for x, v in gptq_tensors(128, 256)[0].items()})

    def attn_rank(ts):  # a 3-D k_proj.qweight
        del ts[P_MTP + "self_attn.k_proj.weight"]
        t = gptq_tensors(128, 256)[0]
        t["qweight"] = t["qweight"][None]
        ts.update({f"{P_MTP}self_attn.k_proj.{x}": v for x, v in t.items()})

    def expert_ne(ts):  # experts.4 with NE 4
        ts.update({f"{P_MTP}mlp.experts.4.gate_proj.{x}": v for x, v in gptq_tensors(128, 256)[0].items()})

    def f32_scales(ts):
        ts.update({f"{P_MTP}mlp.experts.2.up_proj.{x}": v for x, v in gptq_tensors(128, 256, scale_dtype=np.float32)[0].items()})

    def no_trunk_ref(ts):  # a quantized MTP q_proj, and no trunk q_proj to compare it with
        del ts[TinyQwen4.P + "layers.0.self_attn.q_proj.weight"], ts[P_MTP + "self_attn.q_proj.weight"]
        ts.update({f"{P_MTP}self_attn.q_proj.{x}": v for x, v in gptq_tensors(512, 256)[0].items()})

    def fused_shape(ts):  # fused BF16 experts, gate_up_proj [NE, I, H] instead of [NE, 2I, H]
        for k in [k for k in ts if k.startswith(P_MTP + "mlp.experts.")]:
            del ts[k]
        ts[P_MTP + "mlp.experts.gate_up_proj"] = bf16_rand(TinyQwen4.NE, TinyQwen4.I, TinyQwen4.H)
        ts[P_MTP + "mlp.experts.down_proj"] = bf16_rand(TinyQwen4.NE, TinyQwen4.H, TinyQwen4.I)

    def no_shared(ts):
        del ts[P_MTP + "mlp.shared_expert.down_proj.weight"]

    def mtp_f16(ts):  # an F16 MTP norm: the engine would read it as BF16
        ts[P_MTP + "input_layernorm.weight"] = np.ones(256, np.float16)

    def mtp_f32(ts):
        ts["mtp.fc_embedding.weight"] = (RNG.standard_normal((256, 256)) * 0.02).astype(np.float32)

    def trunk_e16(ts):  # a BF16 routed expert in the trunk: no RTN route for routed experts
        ts[TinyQwen4.P + "layers.0.mlp.experts.0.gate_proj.weight"] = bf16_rand(TinyQwen4.I, TinyQwen4.H)

    def trunk_fused(ts):  # fused BF16 trunk experts
        ts[TinyQwen4.P + "layers.0.mlp.experts.gate_up_proj"] = bf16_rand(TinyQwen4.NE, 2 * TinyQwen4.I, TinyQwen4.H)
        ts[TinyQwen4.P + "layers.0.mlp.experts.down_proj"] = bf16_rand(TinyQwen4.NE, TinyQwen4.H, TinyQwen4.I)

    with tiny_converter(), tempfile.TemporaryDirectory() as td:
        for i, (name, edit, needle) in enumerate((
                ("expert ne", expert_ne, "experts.4.gate_proj: expert 4, the family has experts 0..3"),
                ("f32 scales", f32_scales, "experts.2.up_proj.scales: F32, the expert kernels read fp16 scales"),
                ("no trunk ref", no_trunk_ref, "the trunk has no self_attn.q_proj to check its shape against"),
                ("fused shape", fused_shape, "experts.gate_up_proj: [4, 128, 256], fused MTP experts need [4, 256, 256]"),
                ("no shared", no_shared, "shared_expert.down_proj.weight: missing"),
                ("shared", shared_q, "quantized MTP shared expert"), ("fused", fused_q, "fused quantized"),
                ("fc", fc_q, "fc_embedding"), ("orphan", orphan, "without its .qweight"),
                ("expert shape", expert_shape, "experts.1.gate_proj: [N, K] = [128, 128]"),
                ("attn shape", attn_shape, "the trunk's self_attn.q_proj is [512, 256]"),
                ("incomplete", incomplete, "incomplete"),
                ("other", other_q, "mlp.gate: a quantized MTP tensor this converter does not handle"),
                ("mixed fused", mixed_fused, "both quantized and 16-bit in the source (e.g. mtp.layers.0.mlp.experts.down_proj)"),
                ("fused half", fused_half, "experts.gate_up_proj: missing, fused MTP experts need"),
                ("both", both, "self_attn.q_proj: both .weight and .qweight"),
                ("expert name", expert_name, "experts.01.gate_proj: expert 01, the family has experts 0..3"),
                ("attn rank", attn_rank, "not GPTQ int32 packing"),
                ("mtp f16", mtp_f16, "mtp.layers.0.input_layernorm.weight: F16 in the source, the engine reads MTP tensors as BF16"),
                ("mtp f32", mtp_f32, "mtp.fc_embedding.weight: F32 in the source, the engine reads MTP tensors as BF16"),
                ("trunk e16", trunk_e16, "layers.0.mlp.experts.0.gate_proj.weight: 16-bit routed experts in the source (1 tensors)"),
                ("trunk fused", trunk_fused, "layers.0.mlp.experts.down_proj: 16-bit routed experts in the source (2 tensors)"))):
            src, dst = os.path.join(td, f"s{i}"), os.path.join(td, f"d{i}")
            mtp_src(src, edit=edit)
            msg, _ = run_main(src, dst)
            assert msg and needle in msg, (name, msg)
            assert not os.path.exists(dst), (name, "files written before the refusal")
        # --mtp-int4 on an MTP block without experts; --skip-mtp leaves the MTP block out of the checks
        src, dst = os.path.join(td, "s_nx"), os.path.join(td, "d_nx")
        mtp_src(src, edit=lambda ts: [ts.pop(k) for k in [k for k in ts if k.startswith(P_MTP + "mlp.experts.")]])
        msg, _ = run_main(src, dst, "--mtp-int4")
        assert msg and "--mtp-int4: the source has no MTP experts;" in msg and not os.path.exists(dst), msg
        src, dst = os.path.join(td, "s_sk"), os.path.join(td, "d_sk")
        mtp_src(src, edit=both)
        msg, _ = run_main(src, dst, "--skip-mtp", "--config-only")
        assert msg is None, msg
        # 16-bit routed experts with --experts-gptq: the calibrated files replace them, nothing refused
        src, dst = os.path.join(td, "s_eg"), os.path.join(td, "d_eg")
        mtp_src(src, edit=trunk_fused)
        msg, _ = run_main(src, dst, "--experts-gptq", os.path.join(td, "experts_calib"), "--config-only")
        assert msg is None, msg
        qq = json.load(open(os.path.join(dst, "config.json")))["qengine_quant"]
        assert qq["experts"] == "linked per-layer files from experts_calib", qq["experts"]
        # quantized MTP experts without --mtp-int4: implied (the only output the Qwen4 server can load), with a log line
        src, dst = os.path.join(td, "s_ok"), os.path.join(td, "d_ok")
        mtp_src(src, qkvo=("q_proj",))
        msg, out = run_main(src, dst, "--config-only")
        assert msg is None and "--mtp-int4 implied" in out, (msg, out)
        qq = json.load(open(os.path.join(dst, "config.json")))["qengine_quant"]
        assert qq["mtp.experts"].startswith("INT4: the source grid repacked losslessly"), qq
        assert qq["mtp.self_attn.q_proj"].startswith("BF16 dequantized from the source INT4"), qq
        assert qq["mtp.self_attn.k_proj"].startswith("BF16 passed through"), qq

        def fused_bf16(ts):  # BF16 fused MTP experts (no quantized ones)
            for k in [k for k in ts if k.startswith(P_MTP + "mlp.experts.")]:
                del ts[k]
            ts[P_MTP + "mlp.experts.gate_up_proj"] = bf16_rand(TinyQwen4.NE, 2 * TinyQwen4.I, TinyQwen4.H)
            ts[P_MTP + "mlp.experts.down_proj"] = bf16_rand(TinyQwen4.NE, TinyQwen4.H, TinyQwen4.I)
        src = os.path.join(td, "s_bf")
        mtp_src(src, edit=fused_bf16)
        for extra, want in ((("--mtp-int4",), "INT4: RTN from 16-bit (the fused source split per expert) (mtp-int4.safetensors, "
                             "fp16 scales); the BF16 experts also in mtp.safetensors"), ((), "BF16 split per expert (mtp.safetensors)")):
            dst = os.path.join(td, "d_bf" + str(len(extra)))
            msg, out = run_main(src, dst, "--config-only", *extra)
            qq = json.load(open(os.path.join(dst, "config.json")))["qengine_quant"]
            assert msg is None and "implied" not in out and qq["mtp.experts"] == want, (extra, msg, qq.get("mtp.experts"))


def trunk_src(d, edit=None):
    """a tiny Qwen4 trunk layer 0: quantized routed experts, a BF16 shared expert and a norm (no MTP)"""
    f = TinyQwen4
    ts = {}
    for e in range(f.NE):
        for m, (n, k) in (("gate_proj", (f.I, f.H)), ("up_proj", (f.I, f.H)), ("down_proj", (f.H, f.I))):
            t, _, _ = gptq_tensors(n, k)
            ts.update({f"{f.P}layers.0.mlp.experts.{e}.{m}.{x}": v for x, v in t.items()})
    for m, (n, k) in (("gate_proj", (f.I, f.H)), ("up_proj", (f.I, f.H)), ("down_proj", (f.H, f.I))):
        ts[f"{f.P}layers.0.mlp.shared_expert.{m}.weight"] = bf16_rand(n, k)
    ts[f"{f.P}layers.0.input_layernorm.weight"] = (st.f32_to_bf16(np.ones(256, np.float32)), "BF16")
    if edit:
        edit(ts)
    write_src(d, ts, Q4_CFG, qcfg=GPTQ_CFG)


@converter_case
def trunk_verify0_and_orphans():
    with tiny_converter() as f, tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        trunk_src(src)
        for nv, want in ((2, True), (0, "not checked")):
            dst = os.path.join(td, f"d{nv}")
            os.makedirs(dst)
            _, _, _, stats, _ = cfn.conv_layer((0, src, dst, nv, "", "", (), ()))
            assert stats["experts_bitexact"] == want and stats["experts_verified"] == 3 * nv, (nv, stats)
        gdn = f"{f.P}layers.0.linear_attn.out_proj"

        def shared_q(ts):  # a quantized trunk shared expert
            del ts[f"{f.P}layers.0.mlp.shared_expert.up_proj.weight"]
            ts.update({f"{f.P}layers.0.mlp.shared_expert.up_proj.{x}": v for x, v in gptq_tensors(128, 256)[0].items()})

        def act_order(ts):  # a quantized GDN out_proj with a reversed g_idx
            ts.update({f"{gdn}.{x}": v for x, v in gptq_tensors(256, 256)[0].items()})
            ts[gdn + ".g_idx"] = (np.arange(256) // 128)[::-1].astype(np.int32)

        for i, (name, edit, needle) in enumerate((
                ("orphan", lambda ts: ts.__setitem__(gdn + ".scales", np.zeros((2, 256), np.float16)),
                 "out_proj.scales: a GPTQ tensor without its .qweight"),
                ("shared q", shared_q, "shared_expert.up_proj: quantized in the source"),
                ("base q", lambda ts: ts.update({f"lm_head.{x}": v for x, v in gptq_tensors(128, 256)[0].items()}),
                 "lm_head: quantized in the source, not handled by this converter (only decoder layers"),
                ("base orphan", lambda ts: ts.__setitem__("lm_head.scales", np.zeros((2, 256), np.float16)),
                 "lm_head.scales: a GPTQ tensor without its .qweight"),
                ("expert 4", lambda ts: ts.update({f"{f.P}layers.0.mlp.experts.4.gate_proj.{x}": v
                                                   for x, v in gptq_tensors(128, 256)[0].items()}),
                 "experts.4.gate_proj: expert 4, the family has experts 0..3"),
                ("act order", act_order, "out_proj.g_idx: act-order"),
                ("v2 zeros", lambda ts: ts.update({f"{gdn}.{x}": v for x, v in gptq_tensors(256, 256, zero=9)[0].items()}),
                 "out_proj: qzeros 0x88888888 (zero 8 stored as is): GPTQ v2 packing"))):
            s2, d2 = os.path.join(td, f"s_r{i}"), os.path.join(td, f"d_r{i}")
            trunk_src(s2, edit=edit)
            msg, _ = run_main(s2, d2, "--skip-mtp")
            assert msg and needle in msg, (name, msg)
            assert not os.path.exists(d2), (name, "files written before the refusal")
        try:  # the last check on each written file also knows .scales
            cfn.assert_no_gptq({"lm_head.scales": None}, "base.safetensors")
        except SystemExit as ex:
            assert "lm_head.scales" in str(ex), ex
        else:
            raise AssertionError("assert_no_gptq passed lm_head.scales")
        # a source without an MTP block: --mtp-int4 refused, no MTP entries in config.json otherwise
        msg, _ = run_main(src, os.path.join(td, "d_m4"), "--mtp-int4")
        assert msg and "--mtp-int4: the source has no MTP experts (no mtp.* tensors)" in msg and not os.path.exists(os.path.join(td, "d_m4")), msg
        msg, _ = run_main(src, os.path.join(td, "d_nm"), "--config-only")
        qq = json.load(open(os.path.join(td, "d_nm", "config.json")))["qengine_quant"]
        assert msg is None and not any(k.startswith("mtp.") for k in qq), (msg, qq)
        assert qq["ngram_table"] == "the source's BF16 shards, linked", qq["ngram_table"]
        # config.json names what conv_layer does to a sym g128 GDN projection, with and without --dense-gptq
        s3 = os.path.join(td, "s_gdn")
        trunk_src(s3, edit=lambda ts: ts.update({f"{gdn}.{x}": v for x, v in gptq_tensors(256, 256)[0].items()}))
        for extra, want in (((), "INT4: the source grid repacked (bf16 scales)"),
                            (("--dense-gptq", os.path.join(td, "none")), "calibrated GPTQ INT4 (--dense-gptq) where its files "
                             "carry it, else INT4: the source grid repacked (bf16 scales)")):
            d3 = os.path.join(td, "d_gdn" + str(len(extra)))
            msg, _ = run_main(s3, d3, "--skip-mtp", "--config-only", *extra)
            qq = json.load(open(os.path.join(d3, "config.json")))["qengine_quant"]
            assert msg is None and qq["linear_attn.out_proj"] == want, (extra, msg, qq.get("linear_attn.out_proj"))


@converter_case
def keep_bf16_ple_qwen4_only():
    ple = ("ple.key_proj", "ple.value_proj")
    cfn.check_lists(ple, (), families.Qwen4_35B())
    for keep, fam in ((ple, families.QwenFlashNext()), (("ple.key_proj",), families.Qwen4_35B())):
        try:
            cfn.check_lists(keep, (), fam)
        except SystemExit as ex:
            assert "--keep-bf16" in str(ex), ex
            continue
        raise AssertionError(f"--keep-bf16 {keep} accepted on {fam.name}")
    with tiny_converter(), tempfile.TemporaryDirectory() as td:  # the same through main(), before anything is written
        src = os.path.join(td, "src")
        trunk_src(src)
        msg, _ = run_main(src, os.path.join(td, "d4"), "--skip-mtp", "--config-only", "--keep-bf16", ",".join(ple))
        assert msg is None, msg
        cfn.FAM = families.QwenFlashNext()  # tiny_converter() puts the Qwen4 family back
        msg, _ = run_main(src, os.path.join(td, "dfn"), "--skip-mtp", "--config-only", "--keep-bf16", ",".join(ple))
        assert msg and "--keep-bf16" in msg and not os.path.exists(os.path.join(td, "dfn")), msg


def run_ngram_tool(model, out, layout=None):
    """tools/convert_ngram_fp8.py --model model --out out in a subprocess; layout (rows, dim) is added to its known
    layouts first (the real tables are 26-52 GB). python -c, not the script: its spawn workers re-import the main module"""
    tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")
    code = ("import sys; sys.path.insert(0, %r); import convert_ngram_fp8 as m; " % tools +
            ("m.LAYOUTS[%r] = 'test'; " % (layout,) if layout else "") + "m.main()")
    return subprocess.run([sys.executable, "-c", code, "--model", model, "--out", out, "--workers", "2"],
                          capture_output=True, text=True)


def ngram_model(d, rows, dim, scale):
    """an FP8 n-gram table of 128 random [rows, dim] shards (no NaN codes) and a BF16 global scale; returns the shards"""
    pre = "model.language_model.layers.1.ple.ple_embedding."
    raw = []
    for i in range(128):
        b = RNG.integers(0, 256, size=(rows, dim), dtype=np.uint8)
        b[(b & 0x7F) == 0x7F] = 0x3C  # no NaN codes (S.1111.111)
        raw.append(b)
    ts = {f"{pre}ngram_embedding.shard_{i}.weight": (raw[i], "F8_E4M3") for i in range(128)}
    ts[f"{pre}ngram_embedding.weight_scale"] = (st.f32_to_bf16(np.array([scale], np.float32)), "BF16")
    os.makedirs(d)
    st.save_file(ts, os.path.join(d, "ng.safetensors"))
    json.dump({"weight_map": {k: "ng.safetensors" for k in ts}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    return raw


@converter_case
def ngram_fp8_matches_numpy():
    rows, dim, pre = 24, 16, "model.language_model.layers.1.ple.ple_embedding."
    with tempfile.TemporaryDirectory() as td:
        model, out = os.path.join(td, "m"), os.path.join(td, "ngram_int8.safetensors")
        raw = []
        for i in range(128):
            b = RNG.integers(0, 256, size=(rows, dim), dtype=np.uint8)
            b[(b & 0x7F) == 0x7F] = 0x3C  # no NaN codes (S.1111.111)
            if i == 0:
                b[0] = 0  # an all-zero row: scale 1
            raw.append(b)
        g = st.f32_to_bf16(np.array([0.37], np.float32))
        ts = {f"{pre}ngram_embedding.shard_{i}.weight": (raw[i], "F8_E4M3") for i in range(128)}
        ts[f"{pre}ngram_embedding.weight_scale"] = (g, "BF16")
        os.makedirs(model)
        st.save_file(ts, os.path.join(model, "ng.safetensors"))
        json.dump({"weight_map": {k: "ng.safetensors" for k in ts}}, open(os.path.join(model, "model.safetensors.index.json"), "w"))
        r = run_ngram_tool(model, out, (rows, dim))
        assert r.returncode == 0, r.stderr[-800:]
        O = st.Source(out)
        gs = (g.astype(np.uint32) << 16).view(np.float32)[0]
        for i in range(128):
            x = torch.from_numpy(raw[i]).view(torch.float8_e4m3fn).float().numpy() * np.float32(gs)  # torch's E4M3 decode
            sf = np.abs(x).max(axis=1) / np.float32(127.0)
            sf[sf == 0] = 1.0
            q = np.clip(np.rint(x / sf[:, None]), -127, 127).astype(np.int8)
            o = O.get(f"{pre}ngram_q8.shard_{i}")
            assert o.shape == (rows, dim + 2), o.shape
            assert np.array_equal(o[:, :dim].view(np.int8), q), i
            assert np.array_equal(o[:, dim:].copy().view(np.float16).reshape(-1), sf.astype(np.float16)), i



@converter_case
def ngram_fp8_refuses_before_writing():
    """an unknown table shape and a global scale that is not finite and > 0 are refused before the output exists"""
    with tempfile.TemporaryDirectory() as td:
        for i, (layout, scale, needle) in enumerate((
                (None, 0.37, "[24, 16], not a known n-gram table (Flash-Next [2500012, 160], Qwen4-35B-A3B [1250028, 128])"),
                ((24, 16), 0.0, "the global FP8 scale must be finite and > 0"),
                ((24, 16), -0.37, "the global FP8 scale must be finite and > 0"),
                ((24, 16), float("inf"), "the global FP8 scale must be finite and > 0"),
                ((24, 16), float("nan"), "the global FP8 scale must be finite and > 0"))):
            model, out = os.path.join(td, f"m{i}"), os.path.join(td, f"o{i}.safetensors")
            ngram_model(model, 24, 16, scale)
            r = run_ngram_tool(model, out, layout)
            assert r.returncode != 0 and needle in r.stderr, (layout, scale, r.returncode, r.stderr[-400:])
            assert not os.path.exists(out), (layout, scale, "output written before the refusal")


CT_SWIFT = {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {
    "group_0": {"targets": ["Linear"], "format": "pack-quantized", "weights": {
        "num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 128}},
    "group_1": {"targets": ["re:^mtp\\..*\\.experts\\..*"], "format": "pack-quantized", "weights": {
        "num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 128}}},
    "ignore": ["lm_head"]}


def ct_cfg(mtp_g=128):
    c = json.loads(json.dumps(CT_SWIFT))
    c["config_groups"]["group_1"]["weights"]["group_size"] = mtp_g
    return c


def to_ct(src, dst, mtp_g=128, edit=None):
    """the tiny GPTQ checkpoint src rewritten as compressed-tensors pack-quantized: codes packed again from their values;
    mtp_g 32 / 64: every MTP expert gets fresh BF16 scales of that group (returned: {module: (codes, scales f32)})"""
    S = st.Source(src)
    ts, ref = {}, {}
    for k in S.where:
        b, _, part = k.rpartition(".")
        if part == "qweight":
            q = np.stack([(S.get(k).view(np.uint32) >> np.uint32(4 * j)) & 15 for j in range(8)], axis=1)  # [K/8, 8, N]
            u = q.reshape(-1, q.shape[2]).T.astype(np.uint8)
            ts[b + ".weight_packed"] = sources.pack_rows(u, 4)
            ts[b + ".weight_shape"] = np.array(u.shape, dtype=np.int64)
            if mtp_g != 128 and ".experts." in b and b.startswith("mtp."):
                s = st.f32_to_bf16((RNG.random((u.shape[0], u.shape[1] // mtp_g)) * 0.01 + 0.001).astype(np.float32))
                ts[b + ".weight_scale"] = (s, "BF16")
                ref[b] = (u.astype(np.int64) - 8, st.bf16_to_f32(s))
            else:
                ts[b + ".weight_scale"] = np.ascontiguousarray(S.get(b + ".scales").T)
        elif part not in ("qzeros", "scales"):
            ts[k] = (S.get(k), S.dtype(k))
    cfg = ct_cfg(mtp_g)
    if edit:
        edit(ts, cfg)
    write_src(dst, ts, json.load(open(os.path.join(src, "config.json"))), qcfg=cfg)
    return ref


@converter_case
def ct_pack_same_files_as_gptq():
    """(issue #208) one set of codes and scales as auto_gptq v1 and as compressed-tensors pack-quantized (Swift-Qwen4's
    layout: g128 trunk): the converter writes the same bytes, for the trunk and for g128 MTP experts"""
    with tiny_converter() as f, tempfile.TemporaryDirectory() as td:
        gdn = f"{f.P}layers.0.linear_attn.out_proj"
        attn = f"{f.P}layers.0.self_attn.q_proj"

        def more(ts):  # a GDN projection (grid kept) and an attention one (dequantized) of the trunk
            ts.pop(attn + ".weight", None)
            ts.update({f"{gdn}.{x}": v for x, v in gptq_tensors(256, 256)[0].items()})
            ts.update({f"{attn}.{x}": v for x, v in gptq_tensors(512, 256)[0].items()})
        for name, make, run in (
                ("trunk", lambda d: trunk_src(d, edit=more), lambda s, d: cfn.conv_layer((0, s, d, 4, "", "", (), ()))[3]),
                ("mtp", lambda d: mtp_src(d, qkvo=("q_proj",)), lambda s, d: (cfn.conv_mtp_bf16((s, d)), cfn.conv_mtp((s, d, 4)))[1][2])):
            g, c, dg, dc = (os.path.join(td, name + x) for x in ("_g", "_c", "_dg", "_dc"))
            make(g)
            to_ct(g, c)
            assert not any(k.endswith(".qweight") for k in st.Source(c).where)
            os.makedirs(dg)
            os.makedirs(dc)
            sg, sc = run(g, dg), run(c, dc)
            assert sg.get("experts_bitexact", sg.get("mtp.experts_bitexact")) is True and sc == sg, (name, sg, sc)
            fs = sorted(os.listdir(dg))
            assert fs and fs == sorted(os.listdir(dc)), (fs, os.listdir(dc))
            for fn in fs:
                assert _sha(os.path.join(dg, fn)) == _sha(os.path.join(dc, fn)), (name, fn)
        # a GPTQ source is read by the same object as before: no view in between
        assert type(cfn.Src(os.path.join(td, "trunk_g")).q) is st.Source
        # the bit-exactness check decodes the source itself: a view that hands out a wrong word is caught
        real = sources.CtAsGptq.get

        def off(self, k):
            a = real(self, k)
            if k.endswith("experts.0.gate_proj.qweight"):
                a[0, 0] ^= 1
            return a
        sources.CtAsGptq.get = off
        try:
            os.makedirs(os.path.join(td, "bad"))
            assert cfn.conv_layer((0, os.path.join(td, "trunk_c"), os.path.join(td, "bad"), 4, "", "", (), ()))[3]["experts_bitexact"] is False
        finally:
            sources.CtAsGptq.get = real


@converter_case
def ct_pack_mtp_group32_is_requantized():
    """MTP experts of group 32 / 64 (BF16 scales): dequantized by the format's formula, then the BF16 path's RTN; named as
    lossy in the log, config.json and the report"""
    with tiny_converter() as f, tempfile.TemporaryDirectory() as td:
        g = os.path.join(td, "g")
        mtp_src(g)
        for mg in (32, 64):
            c, d = os.path.join(td, f"c{mg}"), os.path.join(td, f"d{mg}")
            ref = to_ct(g, c, mtp_g=mg)
            assert len(ref) == 3 * f.NE
            os.makedirs(d)
            _, _, stats, _ = cfn.conv_mtp((c, d, 4))
            cfn.conv_mtp_bf16((c, d))
            assert f"group {mg}" in stats["mtp.experts_source"] and "lossy" in stats["mtp.experts_source"], stats
            assert 0 < stats["mtp.experts.gate_proj"]["rel_err_mean"] < 0.2, stats
            O = st.Source(os.path.join(d, "mtp-int4.safetensors"))
            pre = "mtp.layers.0.mlp.experts."
            for e in range(f.NE):
                for m, n, r0 in (("gate_proj", "gate_up_proj", 0), ("up_proj", "gate_up_proj", f.I), ("down_proj", "down_proj", 0)):
                    q, s = ref[f"{pre}{e}.{m}"]
                    w = (q * np.repeat(s, mg, axis=1)).astype(np.float32)
                    wq, ws, _ = cfn.rtn_int4(torch.from_numpy(w), torch.float16)
                    R = w.shape[0]
                    assert np.array_equal(O.get(f"{pre}{n}.weight_packed")[e, r0:r0 + R], wq.numpy()), (mg, e, m)
                    assert np.array_equal(O.get(f"{pre}{n}.weight_scale")[e, r0:r0 + R], ws.numpy()), (mg, e, m)
            assert not any(".mlp.experts." in k for k in st.Source(os.path.join(d, "mtp.safetensors")).where)
            msg, log = run_main(c, os.path.join(td, f"cfg{mg}"), "--config-only")
            qq = json.load(open(os.path.join(td, f"cfg{mg}", "config.json")))["qengine_quant"]
            assert msg is None and f"groups of {mg}" in log and "lossy" in log, (msg, log)
            assert f"group {mg} (lossy)" in qq["mtp.experts"], qq["mtp.experts"]


@converter_case
def ct_pack_refusals_before_writing():
    """what the converter does not take from a compressed-tensors source is named before a byte is written"""
    with tiny_converter() as f, tempfile.TemporaryDirectory() as td:
        tg, mg = os.path.join(td, "tg"), os.path.join(td, "mg")
        trunk_src(tg)
        mtp_src(mg)
        ex, mx = f"{f.P}layers.0.mlp.experts.2.up_proj", "mtp.layers.0.mlp.experts.1.down_proj"

        def group(b, g):
            def edit(ts, cfg):
                n, w = ts[b + ".weight_packed"].shape
                ts[b + ".weight_scale"] = np.full((n, w * 8 // g), 0.01, np.float16)
                cfg["config_groups"]["group_x"] = {"targets": [b], "weights": dict(cfg["config_groups"]["group_0"]["weights"], group_size=g)}
            return edit

        def config_says(ts, cfg):
            cfg["config_groups"]["group_0"]["weights"]["group_size"] = 32

        def bits8(ts, cfg):
            n, w = ts[ex + ".weight_packed"].shape
            ts[ex + ".weight_shape"] = np.array([n, w * 4], dtype=np.int64)
            ts[ex + ".weight_scale"] = np.full((n, 1), 0.01, np.float16)
        for i, (base, edit, needle, extra) in enumerate((
                (tg, group(ex, 32), f"{ex}: group size 32", ("--skip-mtp",)),
                (tg, group(ex, 64), f"{ex}: group size 64", ("--skip-mtp",)),
                (tg, config_says, "config says group 32", ("--skip-mtp",)),
                (tg, bits8, f"{ex}: 8-bit compressed-tensors", ("--skip-mtp",)),
                (tg, lambda ts, cfg: ts.__setitem__(ex + ".weight_zero_point", np.zeros((1, 1), np.int8)), f"{ex}: asymmetric", ("--skip-mtp",)),
                (tg, lambda ts, cfg: ts.__setitem__(ex + ".weight_g_idx", np.arange(256, dtype=np.int32)[::-1] // 128), f"{ex}: act-order", ("--skip-mtp",)),
                (tg, lambda ts, cfg: cfg.update(format="nvfp4-pack-quantized"), "NVFP4", ("--skip-mtp",)),
                (tg, lambda ts, cfg: ts.__setitem__(f"{f.P}layers.0.linear_attn.out_proj.weight_scale", (st.f32_to_bf16(np.ones((256, 2), np.float32)), "BF16")),
                 "out_proj.weight_scale: its .weight_packed is missing", ("--skip-mtp",)),
                (mg, group(mx, 32), "MTP experts of more than one group size", ()),
                (mg, group(mx, 16), f"{mx}: group size 16", ()))):
            s, d = os.path.join(td, f"s{i}"), os.path.join(td, f"d{i}")
            to_ct(base, s, edit=edit)
            msg, _ = run_main(s, d, *extra)
            assert msg and needle in msg, (needle, msg)
            assert not os.path.exists(d), (needle, "files written before the refusal")
        # BF16 n-gram shards in a file with packed tensors: linking it would give the engine the packed names twice
        s, d = os.path.join(td, "ng"), os.path.join(td, "ngd")
        to_ct(tg, s, edit=lambda ts, cfg: ts.__setitem__(f"{f.P}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", bf16_rand(8, 128)))
        msg, _ = run_main(s, d, "--skip-mtp")
        assert msg and "in the same file as BF16 n-gram shards" in msg and not os.path.exists(d), msg


@case
def plan_ct_pack_swift_layout():
    """(issue #208) the plan of a compressed-tensors Qwen4 export: routed experts exact, g32 MTP experts named as lossy;
    a wrong group size refused with the tensor's name"""
    _need_flash_backend()
    with tempfile.TemporaryDirectory() as td:
        mq = {}
        for e in range(4):
            for nm, N, K in (("gate_proj", 128, 256), ("up_proj", 128, 256), ("down_proj", 256, 128)):
                mq.update({f"mtp.layers.0.mlp.experts.{e}.{nm}.{k}": v for k, v in gptq_tensors(N, K)[0].items()})
        g = os.path.join(td, "g")
        tiny_flash_autoround(g, ngram="F8x128", q4=True, extra=mq, mtp16=False)
        ex = "model.language_model.layers.1.mlp.experts.3.down_proj"

        def bad(ts, cfg):
            ts[ex + ".weight_scale"] = np.full((256, 4), 0.01, np.float16)
            cfg["config_groups"]["group_x"] = {"targets": [ex], "weights": dict(cfg["config_groups"]["group_0"]["weights"], group_size=32)}

        def mixed(ts, cfg):
            b = "mtp.layers.0.mlp.experts.1.up_proj"
            ts[b + ".weight_scale"] = np.full((128, 2), 0.01, np.float16)
            cfg["config_groups"]["group_x"] = {"targets": [b], "weights": dict(cfg["config_groups"]["group_0"]["weights"])}
        plans = {}
        old = qconv.FAMILY_OF_TYPE
        qconv.FAMILY_OF_TYPE = (("qwen4_moe", TinyQ4),)
        try:
            for name, m, edit in (("g128", 128, None), ("g32", 32, None), ("bad", 128, bad), ("mixed", 32, mixed)):
                to_ct(g, os.path.join(td, name), mtp_g=m, edit=edit)
                plans[name] = qconv.make_plan(os.path.join(td, name))
            plans["gptq"] = qconv.make_plan(g)
        finally:
            qconv.FAMILY_OF_TYPE = old
        P = plans["g128"]
        assert P.target == "qwen4:w4a16" and P.mode == "exact" and not P.refusals, P.refusals
        key = lambda p: [(c["class"], c["count"], c["method"], c["target"], c["lossless"]) for c in p.classes]  # noqa: E731
        assert key(P) == key(plans["gptq"]), (key(P), key(plans["gptq"]))
        P = plans["g32"]
        cls = {c["class"]: c for c in P.classes}
        assert not P.refusals and cls["routed experts"]["lossless"] and cls["routed experts"]["count"] == 24, P.refusals
        m = cls["MTP routed experts (W4A16)"]
        assert m["count"] == 12 and not m["lossless"] and m["note"].startswith("LOSSY") and "sym g32" in m["source"], m
        assert any("rounded a second time" in n for n in P.notes) and any("LOSSY" in x for x in P.lines())
        assert any(r.startswith(f"{ex}: group size 32") for r in plans["bad"].refusals), plans["bad"].refusals
        assert any("group sizes [32, 128]" in r for r in plans["mixed"].refusals), plans["mixed"].refusals


# pytest entry points (the cases above already ran at import; these report their outcome)
def test_all_cases():
    assert not FAILS, FAILS


def test_skipped_cases():
    if SKIPS:
        import pytest
        pytest.skip("; ".join(SKIPS))


@case
def flash_exact_source_without_tokenizer_json():
    """a source with tiktoken.model only (Swift W4A16): refused without --base, the base's files checked and taken"""
    kept = [*range(33, 127), *range(161, 173), *range(174, 256)]
    with tempfile.TemporaryDirectory() as td:
        src, base = os.path.join(td, "src"), os.path.join(td, "base")
        os.makedirs(src)
        os.makedirs(base)
        open(os.path.join(src, "tiktoken.model"), "wb").write(
            b"".join(base64.b64encode(bytes([b])) + b" %d\n" % n for n, b in enumerate(kept)))
        json.dump({"added_tokens_decoder": {"200": {"content": "<e>"}}}, open(os.path.join(src, "tokenizer_config.json"), "w"))
        tj = {"model": {"vocab": {chr(b): n for n, b in enumerate(kept)}}, "added_tokens": [{"content": "<e>", "id": 200}]}

        def plan(opts):
            P = qconv.Plan(src, "qwen4:w4a16", "exact")
            return P, qconv.plan_flash_tokenizer(P, src, opts)

        def put(t):
            json.dump(t, open(os.path.join(base, "tokenizer.json"), "w"))

        P, _ = plan({})
        assert any("--base" in r for r in P.refusals), P.refusals
        put(tj)
        P, _ = plan({"base": base})
        assert any("chat template" in r for r in P.refusals), P.refusals
        open(os.path.join(base, "chat_template.jinja"), "w").write("x")
        P, side = plan({"base": base})
        assert not P.refusals and {"tokenizer.json", "chat_template.jinja"} <= set(side), (P.refusals, side)
        put(dict(tj, added_tokens=[{"content": "<e>", "id": 201}]))
        assert any("added tokens" in r for r in plan({"base": base})[0].refusals)
        put(dict(tj, model={"vocab": {"a": 0}}))
        assert any("vocabulary" in r for r in plan({"base": base})[0].refusals)
        # vocab.json and merges.txt in place of tiktoken.model: the same tokens joined in another order are another tokenizer
        os.remove(os.path.join(src, "tiktoken.model"))
        voc = {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4}
        json.dump(voc, open(os.path.join(src, "vocab.json"), "w"))
        open(os.path.join(src, "merges.txt"), "w", newline="").write("#version: 0.2\r\na b\r\nb c\r\n")
        for merges, ok in ((["a b", "b c"], True), ([["a", "b"], ["b", "c"]], True), (["b c", "a b"], False), (["a b"], False)):
            put(dict(tj, model={"vocab": voc, "merges": merges}))
            P, side = plan({"base": base})
            assert bool(side) == ok and (not P.refusals if ok else any("merges" in r for r in P.refusals)), (merges, P.refusals)
        # a source that does not list its added tokens in tokenizer_config.json: added_tokens.json, or the plan says that nobody compared them
        put(dict(tj, model={"vocab": voc, "merges": ["a b", "b c"]}))
        json.dump({}, open(os.path.join(src, "tokenizer_config.json"), "w"))
        assert any("NOT compared" in n for n in plan({"base": base})[0].notes)
        for i, ok in ((200, True), (201, False)):
            json.dump({"<e>": i}, open(os.path.join(src, "added_tokens.json"), "w"))
            P, side = plan({"base": base})
            assert bool(side) == ok and not any("NOT compared" in n for n in P.notes), (i, P.refusals, P.notes)
        _need_flash_backend()
        g = os.path.join(td, "g")
        tiny_flash_autoround(g, ngram="F8x128", q4=True)
        open(os.path.join(g, "tiktoken.model"), "wb").write(base64.b64encode(b"a") + b" 0\n")
        old = qconv.FAMILY_OF_TYPE
        qconv.FAMILY_OF_TYPE = (("qwen4_moe", TinyQ4),)
        try:  # the plan itself refuses, before anything is written
            P = qconv.make_plan(g)
        finally:
            qconv.FAMILY_OF_TYPE = old
        assert not P.backend and any("tokenizer.json" in r for r in P.refusals), P.refusals


if __name__ == "__main__":
    n = len(PASSES) + len(SKIPS) + len(FAILS)
    print(f"{len(PASSES)} of {n} passed, {len(SKIPS)} skipped" + (f" ({'; '.join(SKIPS)})" if SKIPS else "")
          + f", {len(FAILS)} failed" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)
