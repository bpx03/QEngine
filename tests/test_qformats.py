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

# pytest entry points (the cases above already ran at import; these report their outcome)
def test_all_cases():
    assert not FAILS, FAILS


if __name__ == "__main__":
    print(f"{len(FAILS)} failed" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)
