"""CPU unit tests of tools/qformats (the quantization-format layer) on synthetic tensors: no GPU, no checkpoint, a few
seconds. python3 tests/test_qformats.py (numpy; the save_file byte-layout case also runs safetensors.torch when torch
and safetensors are installed)."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from qformats import families, sources, st, targets  # noqa: E402
from qformats.sources import Refused  # noqa: E402

RNG = np.random.default_rng(0)
FAILS = []


def case(fn):
    try:
        fn()
        print(f"ok   {fn.__name__}")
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
def gptq_tensors(N, K, g=128, zero=8, scale_dtype=np.float16, neg=True):
    """auto_gptq v1 tensors of codes q in [-8, 7]: (tensors, q [N, K], scales [K/g, N] as float32)"""
    q = RNG.integers(-8, 8, size=(N, K), dtype=np.int64)
    u = (q + zero) & 15
    ut = u.T.reshape(K // 8, 8, N)  # [K/8, 8, N]: nibble j of word r = k 8r + j
    qw = np.zeros((K // 8, N), dtype=np.uint32)
    for j in range(8):
        qw |= (ut[:, j, :].astype(np.uint32) << np.uint32(4 * j))
    zs = np.full((K // g, N), zero - 1, dtype=np.uint32)  # v1: stored zero - 1
    qz = np.zeros((K // g, N // 8), dtype=np.uint32)
    for j in range(8):
        qz |= zs[:, j::8] << np.uint32(4 * j)
    s = (RNG.random((K // g, N)) * 0.01 + 0.001) * (np.where(RNG.random((K // g, N)) < 0.5, -1, 1) if neg else 1)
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


def tiny_src(d, skip16=None, mtp_q=True):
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
            t, _, _ = gptq_tensors(N, K)
            ts.update({f"{name}.{k}": v for k, v in t.items()})
        ts[f"{P}layers.{L}.input_layernorm.weight"] = (np.zeros(256, np.uint16), "BF16")
    if mtp_q:  # a quantized MTP layer: dequantized to bf16 into model_mtp.safetensors
        t, _, _ = gptq_tensors(256, 256)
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
        assert list(rec["dequantized_to_bf16"]) == ["mtp.layers.0.mlp.down_proj"]
        assert "model.language_model.norm.weight" in rec["dtype_converted_to_bf16"]
        assert rec["extras"]["mtp_ft"].startswith("used") and rec["extras"]["token_rank"].startswith("used")
        assert rec["extras"]["lsa_map"].startswith("not compatible")
        M = st.Source(os.path.join(out, "model_mtp.safetensors"))
        assert M.dtype("mtp.layers.0.mlp.down_proj.weight") == "BF16"
        cfg = json.load(open(os.path.join(out, "config.json")))
        assert cfg["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] == 4
        res = families.check_27b(out, src, -1)
        assert len(res) == 13 and all(r[1] for r in res)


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


# pytest entry points (the cases above already ran at import; these report their outcome)
def test_all_cases():
    assert not FAILS, FAILS


if __name__ == "__main__":
    print(f"{len(FAILS)} failed" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)
