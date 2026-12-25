#!/usr/bin/env python3
"""CPU-only model-free tests for Mistral 5 Flash profile detection, server arg resolution,
COMMON env mapping, and M5FlashEngine adapter contract (prefix reuse, chunked prefill,
content-hashed multimodal vision embeddings, vram_lend, time-sliced concurrency, grammar
masking, and cancel/abort). No GPU or model checkpoint required."""
import contextlib
import ctypes
import json
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "server"))
for v in ("QE_LIB", "QE_M5FLASH_LIB", "QE_DEVICES", "CUDA_VISIBLE_DEVICES"):
    os.environ.pop(v, None)

from core import args as A  # noqa: E402
import formats  # noqa: E402
import m5flash_engine as M5E  # noqa: E402
import model_profile as MP  # noqa: E402


def test_profile_detection_and_args():
    with tempfile.TemporaryDirectory() as d:
        nano_dir = os.path.join(d, "nano")
        flash_dir = os.path.join(d, "flash")
        os.makedirs(nano_dir)
        os.makedirs(flash_dir)
        json.dump({"gdp": {}, "dim": 3072, "n_layers": 40, "vocab_size": 131072,
                   "max_position_embeddings": 1048576, "moe": {"num_experts": 128}},
                  open(os.path.join(nano_dir, "params.json"), "w"))
        json.dump({}, open(os.path.join(nano_dir, "tekken.json"), "w"))
        json.dump({"gdp": {}, "dim": 5632, "n_layers": 92, "vocab_size": 262144,
                   "max_position_embeddings": 1048576, "moe": {"num_experts": 512},
                   "mtp": {"n_layers": 1, "depth": 3}},
                  open(os.path.join(flash_dir, "params.json"), "w"))
        json.dump({}, open(os.path.join(flash_dir, "tekken.json"), "w"))

        p_nano = MP.Profile(nano_dir)
        p_flash = MP.Profile(flash_dir)
        assert p_nano.family == "mistral5" and p_nano.is_mistral5 and not p_nano.is_mistral5_flash
        assert p_flash.family == "mistral5-flash" and p_flash.is_mistral5 and p_flash.is_mistral5_flash
        assert p_flash.vocab_size == 262144 and p_flash.max_position == 1048576 and p_flash.mtp_layers == 1
        assert p_flash.defaults["adapter"] == "m5flash_engine:M5FlashEngine"
        assert p_flash.defaults["tool_format"] == "mistral"
        assert p_flash.defaults["served_name"] == "mistral-5-flash-qengine"
        assert formats.of_profile(p_flash).Parser.__name__ == "MistralParser"

        # Card sampling defaults match Mistral 5 model card
        samp = p_flash.sampling(True)
        assert samp == {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005, "presence_penalty": 0.0}, samp

        # Library resolution works for 1, 3, 4, 8 GPUs (unlike Nano's 2/3/4 build split)
        old_root = A.ROOT
        try:
            A.ROOT = d
            lib_dir = os.path.join(d, "build_mistral5_flash")
            os.makedirs(lib_dir)
            lib_path = os.path.join(lib_dir, "libqm5flash.so")
            open(lib_path, "w").close()
            for devs in ("0", "0,1,2", "0,1,2,3", "0,1,2,3,4,5,6,7"):
                ns = types.SimpleNamespace(
                    model=flash_dir, devices=devs, split=None, served_name=None, mtp_k=None,
                    prefill_chunk=None, prefill_chunk_idle=None, engine_lib=None, max_ctx=262144,
                    max_ctx_given=False, drop_empty_turns=None, merge_system=None, template=None,
                    vision=1, stats_file=A.STATS_DEFAULT, given={},
                )
                A.resolve_model_args(ns)
                assert ns.engine_lib == lib_path
                assert ns.max_ctx == 1048576
                assert ns.prefill_chunk == 8192
                assert ns.vision == 1
                assert ns.mtp_k == 3
            # Explicit --max-ctx above 1M (NoPE lazy unified KV): allowed up to 4M, capped above 4M
            for req_ctx, exp_ctx in ((2097152, 2097152), (4194304, 4194304), (8388608, 4194304)):
                ns2 = types.SimpleNamespace(
                    model=flash_dir, devices="0,1,2,3", split=None, served_name=None, mtp_k=None,
                    prefill_chunk=None, prefill_chunk_idle=None, engine_lib=None, max_ctx=req_ctx,
                    max_ctx_given=True, drop_empty_turns=None, merge_system=None, template=None,
                    vision=1, stats_file=A.STATS_DEFAULT, given={"max_ctx": req_ctx},
                )
                A.resolve_model_args(ns2)
                assert ns2.max_ctx == exp_ctx, (req_ctx, ns2.max_ctx, exp_ctx)
                assert ns2.ink_lines, f"expected informational note for --max-ctx {req_ctx}"
            # Mistral 5 Nano stays capped at 1M
            ns_nano = types.SimpleNamespace(
                model=nano_dir, devices="0,1,2", split=None, served_name=None, mtp_k=None,
                prefill_chunk=None, prefill_chunk_idle=None, engine_lib=lib_path, max_ctx=2097152,
                max_ctx_given=True, drop_empty_turns=None, merge_system=None, template=None,
                vision=1, stats_file=A.STATS_DEFAULT, given={"max_ctx": 2097152},
            )
            A.resolve_model_args(ns_nano)
            assert ns_nano.max_ctx == 1048576, ns_nano.max_ctx
            # Missing library produces clear build hint
            os.remove(lib_path)
            ns = types.SimpleNamespace(
                model=flash_dir, devices="0,1,2,3", split=None, served_name=None, mtp_k=None,
                prefill_chunk=None, prefill_chunk_idle=None, engine_lib=None, max_ctx=262144,
                max_ctx_given=False, drop_empty_turns=None, merge_system=None, template=None,
                vision=1, stats_file=A.STATS_DEFAULT, given={},
            )
            try:
                A.resolve_model_args(ns)
                raise AssertionError("expected SystemExit on missing libqm5flash.so")
            except SystemExit as ex:
                assert "src/models/mistral5_flash/build.sh" in str(ex), str(ex)
        finally:
            A.ROOT = old_root

        # COMMON env mapping & ignored_settings produce zero false warnings for Flash flags
        assert MP.COMMON["QE_MAX_SEQS"][1][MP.M5F] == "--max-active"
        assert MP.COMMON["QE_KV_ARCHIVE_GB"][1][MP.M5F] == "--archive-gib"
        warns = MP.ignored_settings(
            MP.M5F,
            given={"archive_gib": 32.0, "disk_cache": "/tmp/kv", "disk_cache_gb": 200.0,
                   "disk_replies_mb": 64.0, "persist_idle": 15.0, "cpu_lane": "auto",
                   "kv_ram": "auto", "vision": 1, "max_ctx": 1048576},
            env={"QE_MAX_SEQS": "8", "QE_KV_ARCHIVE_GB": "32", "QE_DISK_CACHE": "/tmp/kv",
                 "QE_DISK_REPLIES_MB": "64", "M5_DF_OPT": "1"},
        )
        assert warns == [], f"unexpected ignored_settings warnings: {warns}"
    print("PASS test_profile_detection_and_args")


class _MockCLib:
    """Deterministic in-memory mock of M5FlashCLib for adapter contract tests."""

    def __init__(self, vocab=1024, max_ctx=4096):
        self.vocab = vocab
        self.max_ctx = max_ctx
        self.num_gpus = 4
        self.kv_in_ram = True
        self.has_mtp = True
        self.spec_k = 3
        self.spec_tau = 0.0
        self.has_mm = True
        self.has_logits = True
        self.has_disk = True
        self.has_abort = True
        self.has_vram_lend = True
        self.abort = None
        self.L = types.SimpleNamespace(m5c_fetch_row_logits=lambda h, t: None)
        self.h = 1
        self.toks = []
        self.snap0 = []
        self.arch = {}  # tuple(toks) -> list(toks)
        self.arch_disk = set()  # tuple(toks) that are disk-eligible
        self.snap_save_calls = []
        self.ram_save_calls = []
        self.embeds_calls = []
        self.lend_calls = []
        self.gate_events = []
        self.spec_tok = 42
        self.last_src = ""

    def forward(self, ids_safe):
        if self.abort is not None and self.abort.value:
            raise M5E.PrefillCancelled("cancelled")
        self.toks.extend(int(x) for x in ids_safe)
        return 42

    def forward_embeds(self, ids_safe, rel_pos, emb_u16):
        if self.abort is not None and self.abort.value:
            raise M5E.PrefillCancelled("cancelled")
        self.embeds_calls.append((list(map(int, rel_pos)), tuple(emb_u16.shape)))
        self.toks.extend(int(x) for x in ids_safe)
        return 42

    def step_logits(self, tok):
        self.toks.append(int(tok))
        x = np.full(self.vocab, -10.0, dtype=np.float32)
        x[77] = 5.0
        x[88] = 4.0
        return x

    def spec_begin(self, samp):
        self.spec_tok = 50
        return 50

    def spec_step(self):
        # Commit pending token + 1 accepted draft -> emit [51, 52]
        self.toks.extend([self.spec_tok, 51])
        self.spec_tok = 52
        return [51, 52]

    def pos(self):
        return len(self.toks)

    def reset(self):
        self.toks = []

    def snapshot(self, slot=0):
        self.snap0 = list(self.toks)

    def restore(self, slot=0):
        if not self.snap0:
            return False
        self.toks = list(self.snap0)
        return True

    def archive_save(self, ids, computed_toks):
        if len(ids) != len(self.toks):
            return False
        k = tuple(int(x) for x in ids)
        self.arch[k] = list(self.toks)
        self.arch_disk.add(k)
        return True

    def archive_save_snap(self, slot, ids, computed_toks):
        if slot != 0 or len(ids) != len(self.snap0) or len(self.snap0) > len(self.toks):
            return False
        k = tuple(int(x) for x in ids)
        self.arch[k] = list(self.snap0)
        self.arch_disk.add(k)
        self.snap_save_calls.append((slot, len(ids), computed_toks))
        return True

    def archive_save_ram(self, ids):
        if len(ids) != len(self.toks):
            return False
        k = tuple(int(x) for x in ids)
        self.arch[k] = list(self.toks)
        self.ram_save_calls.append(len(ids))
        return True

    def archive_reusable(self, ids, allow_exact=False):
        ids_t = tuple(int(x) for x in ids)
        best = 0
        for k in self.arch:
            if (len(k) <= len(ids_t) if allow_exact else len(k) < len(ids_t)) and ids_t[:len(k)] == k:
                best = max(best, len(k))
        return best

    def archive_restore(self, ids, allow_exact=False):
        ids_t = tuple(int(x) for x in ids)
        best_k = None
        for k in self.arch:
            if (len(k) <= len(ids_t) if allow_exact else len(k) < len(ids_t)) and ids_t[:len(k)] == k:
                if best_k is None or len(k) > len(best_k):
                    best_k = k
        if best_k is None:
            return 0
        self.toks = list(self.arch[best_k])
        self.last_src = "ram"
        return len(best_k)

    def archive_stats(self):
        return (len(self.arch), len(self.arch) * 1024, 0, 0, len(self.arch), 0, 0, 0, self.last_src)

    def archive_pressure(self):
        pass

    def persist(self):
        pass

    def disk_flush(self, seconds):
        return True

    def vram_lend(self, dev, nbytes):
        self.lend_calls.append((dev, nbytes))
        return 4 * (1 << 30)

    @contextlib.contextmanager
    def driver_gate(self):
        self.gate_events.append(1)
        try:
            yield
        finally:
            self.gate_events.append(0)

    def stats_dict(self):
        return {"vram_slots": 6643, "lane_gb_s": 110.0}

    def close(self):
        pass


def test_adapter_contract():
    args = types.SimpleNamespace(
        model="/tmp/fake", engine_lib="", max_ctx=4096, prefill_chunk=8, archive_gib=32.0,
        serial=False, tier_reset=False, max_active=4, slice_passes=2, persist_idle=30.0, given={},
    )
    mock = _MockCLib()
    eng = M5E.M5FlashEngine(args, vocab=1024, _clib=mock)
    assert eng.has("grammar") and eng.has("vision") and eng.bias_mode == "ban"

    # 1. Chunked prefill + multimodal BF16 image embeddings + prefix reuse on follow-up turn
    img_id_0 = M5E.IMG_TOKEN_MIN + 101
    img_id_1 = M5E.IMG_TOKEN_MIN + 102
    prompt1 = [1, 3, img_id_0, img_id_1, 13, 20, 21, 22, 23, 24, 4]  # 11 tokens (> chunk 8)
    emb = np.arange(2 * 16, dtype=np.uint16).reshape(2, 16)
    s0 = eng.start_begin(prompt1, mm=(emb, None, 0))
    assert eng.prefill_more(8, s0) is False  # chunk 1: [0:8] contains both image tokens at rel_pos [2, 3]
    assert mock.embeds_calls == [([2, 3], (2, 16))], mock.embeds_calls
    assert eng.prefill_more(8, s0) is True   # chunk 2: [8:11] text only
    first, reused, slot = eng.start_finish(s0)
    assert (first, reused, slot) == (50, 0, s0)
    assert eng.live_ids == prompt1 and mock.pos() == len(prompt1)

    # Decode 1 speculative step (emits [51, 52])
    eng.set_limit(s0, 10)
    toks = eng.step_batch([s0])[0]
    assert toks == [51, 52], toks
    assert eng.live_ids == prompt1 + [50, 51] and mock.pos() == len(prompt1) + 2
    eng.release(s0)

    # Follow-up turn sharing prompt1 prefix -> 100% reuse of image tokens (0 new embeds_calls!)
    prompt2 = prompt1 + [50, 51, 52, 2, 3, 99, 4]
    s1 = eng.start_begin(prompt2, mm=(emb, None, 0))
    assert eng.prefill_more(8, s1) is True
    _f2, reused2, _ = eng.start_finish(s1)
    assert reused2 >= len(prompt1), f"expected >= {len(prompt1)} reused, got {reused2}"
    assert len(mock.embeds_calls) == 1, "image tokens must not be re-prefilled on cached prefix!"
    eng.release(s1)

    # 2. Grammar / mask constraint (ban top token 77 -> picks 88!)
    s2 = eng.start_begin([1, 3, 5, 6, 4])
    eng.set_sampling(0.0)
    eng.constrain(s2, True)
    mb = eng.mask_buffer(s2)
    mb[0, 77 >> 5] &= np.uint32(~(1 << (77 & 31)) & 0xFFFFFFFF)
    assert eng.prefill_more(16, s2) is True
    f_g, _, _ = eng.start_finish(s2)
    assert f_g == 88, f"expected masked token 88 (77 banned), got {f_g}"
    eng.release(s2)

    # 3. Vision VRAM lending hook (MistralVision.borrow / release) + driver_gate enter/exit/exception safety
    assert eng.vram_lend(0, 1 << 30) == 4 * (1 << 30)
    assert eng.vram_lend(0, 0) == 4 * (1 << 30)
    assert mock.lend_calls == [(0, 1 << 30), (0, 0)]
    with eng.driver_gate():
        assert mock.gate_events == [1]
    assert mock.gate_events == [1, 0]
    try:
        with eng.driver_gate():
            raise RuntimeError("simulated vision launch failure")
    except RuntimeError:
        pass
    assert mock.gate_events == [1, 0, 1, 0], mock.gate_events

    # 4. Abort flag stops prefill cleanly
    s3 = eng.start_begin(list(range(10, 40)))
    ab = ctypes.c_int(1)
    eng.set_abort_flag(s3, ab)
    assert eng.prefill_more(8, s3) is False
    eng.release(s3)

    # 5. pool_info structure & idle archive_more contract (must return True so Generator._loop sleeps!)
    assert eng.archive_more() is True
    pi = eng.pool_info()
    assert pi["max_context"] == 4096 and "m5flash" in pi and pi["m5flash"]["engine"]["vram_slots"] == 6643

    # 6. Deferred clean prompt-snapshot archiving (>=64K follow-up never persists [THINK] tail to disk!)
    eng.reset()
    mock.arch.clear()
    mock.arch_disk.clear()
    mock.snap_save_calls.clear()
    mock.ram_save_calls.clear()
    # Pretend a 70,000-token prompt was previously archived, then a +10-token follow-up runs (<65536 delta -> deferred)
    eng._archived_len = 70000
    long_prompt = [1] + [20 + (i % 50) for i in range(70009)]  # 70,010 tokens
    s_long = eng.start_begin(long_prompt)
    assert eng.prefill_more(100000, s_long) is True
    assert eng._unarchived and eng._pending_snap
    # Simulate decode appending [THINK]... tokens to live_ids
    eng.set_limit(s_long, 10)
    eng.step_batch([s_long])
    assert len(eng.live_ids) == len(long_prompt) + 2
    assert len(eng.snap_ids) == len(long_prompt)
    eng.release(s_long)
    # Clean prompt snapshot (70,010 tok) was archived via archive_save_snap, NOT the 70,012-tok [THINK] live_ids!
    assert len(mock.snap_save_calls) == 1 and mock.snap_save_calls[0][1] == len(long_prompt), mock.snap_save_calls
    assert tuple(long_prompt) in mock.arch_disk
    assert tuple(eng.live_ids) not in mock.arch_disk
    # Live state was NOT rewound (thinking-retaining clients still get live hit!)
    assert len(eng.live_ids) == len(long_prompt) + 2 and mock.pos() == len(long_prompt) + 2
    print("PASS test_adapter_contract")


def test_reply_ids_disk_persistence():
    import array
    from core import turns as T

    with tempfile.TemporaryDirectory() as d:
        p1 = T.reply_cache_path(d, "mistral5-flash", ("[/INST]", "[/TOOL_RESULTS]"), "[INST]", '{"v":1}')
        p2 = T.reply_cache_path(d, "qwen38-27b", None, "<|im_start|>", '{"v":2}')
        assert os.path.basename(p1).startswith(".qe_replies_") and p1 != p2

        # 1. Segmented mode (Mistral replies): round-trip + LRU->MRU order preserved + exact byte cap
        k1 = b"\x01" * 16
        k2 = b"\x02" * 16
        k3 = b"\x03" * 16
        entries = [
            (k1, [array.array("i", [10, 20, 30])]),
            (k2, [array.array("i", [2229, 135719]), array.array("i", [40, 50, 60, 70])]),
            (k3, [array.array("i", [2246, 1903])]),
        ]
        ne, nt, nb = T.save_reply_ids(p1, entries, segmented=True, max_bytes=64 << 20)
        assert (ne, nt) == (3, 11) and nb > 32
        loaded, ntok = T.load_reply_ids(p1, segmented=True, max_bytes=64 << 20, vocab_size=262144)
        assert ntok == 11 and [k for k, _ in loaded] == [k1, k2, k3]
        assert [list(a) for a in loaded[1][1]] == [[2229, 135719], [40, 50, 60, 70]]

        # Tight cap keeps newest (MRU) entries only
        # Header(32) + n_entries(4) + k3(16+2+4+8=30) = 66 bytes; k2 needs 16+2+12+20=50 bytes -> cap=100 fits k3 only
        ne_s, nt_s, nb_s = T.save_reply_ids(p1, entries, segmented=True, max_bytes=100)
        assert nb_s <= 100 and ne_s >= 1
        loaded_s, _ = T.load_reply_ids(p1, segmented=True, max_bytes=100, vocab_size=262144)
        assert loaded_s[-1][0] == k3 and all(k != k1 for k, _ in loaded_s)

        # Lowering cap on load trims oldest cleanly
        T.save_reply_ids(p1, entries, segmented=True, max_bytes=64 << 20)
        loaded_trim, _ = T.load_reply_ids(p1, segmented=True, max_bytes=80, vocab_size=262144)
        assert [k for k, _ in loaded_trim] == [k3]

        # Corruption detection (flipped byte -> ValueError)
        raw = bytearray(open(p1, "rb").read())
        raw[-1] ^= 0xFF
        open(p1, "wb").write(raw)
        try:
            T.load_reply_ids(p1, segmented=True, max_bytes=64 << 20)
            raise AssertionError("expected ValueError on corrupted reply cache")
        except ValueError as ex:
            assert "checksum" in str(ex)

        # 2. Non-segmented mode (Qwen gen_turns): round-trip
        gt = [(k1, array.array("i", [100, 101, 102])), (k2, array.array("i", [200, 201]))]
        ne2, nt2, _ = T.save_reply_ids(p2, gt, segmented=False, max_bytes=1 << 20)
        assert (ne2, nt2) == (2, 5)
        ld2, nt2_l = T.load_reply_ids(p2, segmented=False, max_bytes=1 << 20, vocab_size=1000)
        assert nt2_l == 5 and [(k, list(a)) for k, a in ld2] == [(k1, [100, 101, 102]), (k2, [200, 201])]
    print("PASS test_reply_ids_disk_persistence")


if __name__ == "__main__":
    test_profile_detection_and_args()
    test_adapter_contract()
    test_reply_ids_disk_persistence()
    print("ALL MISTRAL 5 FLASH PROFILE & ADAPTER TESTS PASSED")
