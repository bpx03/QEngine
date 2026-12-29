#!/usr/bin/env python3
"""tools/setup/sizing.py (what fits, before anything is loaded): against the C++ rules of the engines (skipped without a compiler), against real
starts (tools/setup/starts.json), and over many computers. No GPU.   python3 tests/test_setup_sizing.py [--table: predicted and real, every start]"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tools.setup import add_result, starts  # noqa: E402
from tools.setup import kv_facts, sizing as z  # noqa: E402

GIB = 1 << 30
DATA = starts.load()
OURS, USERS = [s for s in DATA["starts"] if not s.get("issue")], [s for s in DATA["starts"] if s.get("issue")]
MODELS = list(z.CAP["models"])
MACHINES = ["1x8:16", "1x8:32", "1x10:32", "1x12:32", "1x16:32", "1x16:64", "1x20:64", "1x24:32", "1x24:64", "1x32:64", "1x48:128", "2x8:32", "2x12:64", "2x16:64", "2x24:64", "2x24:128", "2x32:128", "2x48:256",
            "3x12:64", "3x16:128", "3x24:64", "3x24:128", "3x24:192", "3x24:256", "3x32:256", "4x12:64", "4x16:64", "4x16:128", "4x24:128", "4x24:256", "4x48:512", "24+12:64", "24+24+12:64", "8+24:64", "24+16+16+24:192"]
CHOICES = [{}, {"max_ctx": "1M"}, {"max_ctx": 32768}, {"max_ctx": "2M"}, {"kv_bits": "4"}, {"kv_bits": "8"}, {"kv_bits": "16"}, {"kv_bits": "4", "kv_place": "vram"}, {"kv_bits": "16", "kv_place": "vram"}, {"kv_place": "ram"}, {"kv_place": "ram", "kv_pool": "3M", "max_ctx": "1M"}, {"kv_place": "ram", "kv_pool": "4M"}, {"kv_place": "ram", "kv_pool": "20GB"},
           {"kv_pool": "500K"}, {"vision": True}, {"steer": "x.gguf"}, {"drafts": "off"}, {"drafts": "mtp"}, {"free_ram": "20"}, {"weights": "original"}, {"free_vram": "3"}, {"free_vram": "0.25,2"}, {"max_seqs": 1}, {"max_seqs": 32}, {"idle_ram": 0}, {"idle_ram": 200}, {"split": "tp"}]


def machine(start):
    return starts.computer(start, DATA)


class Headers(unittest.TestCase):
    """the same questions to the C++ headers and to sizing.py"""
    @classmethod
    def setUpClass(cls):
        cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise unittest.SkipTest("no C++ compiler")
        cls.dir = tempfile.mkdtemp(prefix="setup_sizing_")
        for name, flags in (("flash", []), ("qwen4", ["-DQE_Q35=1"])):
            r = subprocess.run([cxx, "-std=c++20", "-O1", "-w", "-pthread", "-I", os.path.join(HERE, "..", "src"), *flags, os.path.join(HERE, "setup_sizing_headers.cpp"), "-o", os.path.join(cls.dir, name)], text=True, capture_output=True)
            if r.returncode:
                shutil.rmtree(cls.dir)
                raise AssertionError("the headers do not compile:\n" + r.stderr[-3000:])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def setUp(self):
        self.r = random.Random(7)

    def ask(self, what, cases, program="flash"):
        text = "\n".join(what + " " + " ".join(repr(float(x)) for x in c) for c in cases) + "\n"
        out = subprocess.run([os.path.join(self.dir, program)], input=text, text=True, capture_output=True, check=True).stdout.splitlines()
        self.assertEqual(len(out), len(cases))
        return [[float(x) for x in line.split()] for line in out]

    def test_ram_plan(self):
        r, cases = self.r, []
        for _ in range(3000):
            total = r.uniform(12, 600) * 1e9
            table = r.choice([0, 0, 20.8e9, 51.8e9])
            kv = r.choice([0, 0, r.uniform(1, 60) * 1e9]) if table else 0
            one = kv * r.uniform(0.1, 1)
            cases.append([total, total * r.uniform(0.5, 1), 6e9, r.uniform(0, 30) * 1e9, r.choice([0, r.uniform(0, 60) * 1e9]), table, r.choice([34.36e9, 48e9, 137.4e9]), r.choice([0, 8e9]), r.choice([-1, -1, 0, r.uniform(1, 200) * 1e9]),
                          kv, one * r.uniform(1, 4), one, 13520, r.choice([0, 1]) if table else 0])
        for c, o in zip(cases, self.ask("ram", cases)):
            m = z.host_plan(c[0], c[1], base=c[2], fixed=c[3], experts=c[4], table=c[5], arch_def=c[6], pref_def=c[7], arch_user=None if c[8] < 0 else c[8], kv_want=c[9], kv_seats=c[10], kv_one=c[11], kv_tok=c[12], needs_archive=bool(c[13]))
            for a, b in zip((m["archive"], m["prefix"], float(m["table_pinned"]), m["kv"]), o):
                self.assertAlmostEqual(a, b, delta=0.11e9 if b > 1 else 1, msg=str(c))

    def test_flash_and_qwen4(self):
        r = self.r
        cases = [[r.randint(1, 4), r.randint(1, 32), r.randrange(8192, 1 << 20), r.randint(0, 1), r.randint(0, 1), r.choice([0, r.randrange(1 << 18, 1 << 22)])] for _ in range(500)]
        for c, o in zip(cases, self.ask("need", cases, "qwen4")):
            bits = "4" if c[3] else "8"
            self.assertAlmostEqual(z.tp_fixed_need(c[0], c[1], c[2], bits, bool(c[4])), o[0], delta=2)
            self.assertAlmostEqual(z.tp_fixed_real(c[0], c[1], c[2], bits), o[1], delta=2)
            self.assertAlmostEqual(z.small_need(c[1], c[2], bits, c[5], c[0]), o[2], delta=2)
        for c, o in zip(cases, self.ask("need", cases)):
            self.assertAlmostEqual(z.tp_fixed_need(c[0], c[1], c[2], "4" if c[3] else "8", bool(c[4])), o[0], delta=2)
        cases = [[r.choice([32768, 262144, 1 << 20, r.randrange(4096, 1 << 20)]), r.uniform(5, 26) * 1e9, r.randint(1, 4), r.randint(1, 32)] for _ in range(500)]
        for c, o in zip(cases, self.ask("fit", cases)):
            self.assertEqual(z.ctx_fit(c[0], c[1], lambda x: z.tp_fixed_need(c[2], c[3], x)), o[0], c)
        cases = [[r.randint(1, 3), g * GIB, r.uniform(0.6, 0.95) * g * GIB, r.choice([32768, 262144, 1 << 20]), r.randint(0, 1), r.randint(0, 1)] for g in (8, 10, 12, 16, 20, 24) for _ in range(60)]
        for c, o in zip(cases, self.ask("small", cases, "qwen4")):
            self.assertEqual(z.small_card(c[0], c[1]), bool(o[0]), c)
            if o[0]:
                self.assertEqual(z.small_slots(c[2], c[3], "4" if c[5] else "8", bool(c[4]), c[0]), o[1], c)

    def test_glimmer(self):
        r = self.r
        cases = [[r.randint(1, 3), 0, r.uniform(6, 48) * 1e9, r.randint(1, 32), r.choice([16, 8, 8, 4])] for _ in range(900)]
        for c in cases:
            c[1] = r.randrange(c[0])
        for c, o in zip(cases, self.ask("rows", cases)):
            self.assertAlmostEqual(min(1e17, z.gl_positions(*c[:4], str(c[4]))), o[0], delta=1 + o[0] * 1e-9, msg=str(c))
        cases = [[r.choice([1, 8, 16, 32]), r.choice([16, 8, 8, 4])] + [x for _ in range(r.randint(1, 4)) for x in (r.choice([8, 12, 16, 24, 32]) * r.uniform(0.7, 1.05) * 1e9, r.choice([0.6e9, 0.6e9, 1.5e9, 3e9]))] for _ in range(1200)]
        for c, o in zip(cases, self.ask("cards", cases)):
            self.assertEqual(z.gl_choose(c[2::2], c[3::2], int(c[0]), str(c[1])), [int(x) for x in o], c)

    def test_mistral(self):
        r = self.r
        cases = [[r.uniform(9, 24), r.choice([14.27, 14.52, 14.95]), r.choice([32768, 131072, 200000, 262144, 524288, 1 << 20]), r.choice([16, 8, 8, 4])] for _ in range(1200)]
        for c, o in zip(cases, self.ask("four", cases)):
            self.assertEqual([int(x) for x in z.m5_start(*c[:3], str(c[3]))], [int(x) for x in o], c)
        cases = [[r.uniform(7, 46), r.choice([32768, 262144, 524288]), r.choice([1, 2, 8, 32]), r.choice([0.75, 1.4]), r.randint(0, 1)] for _ in range(500)]
        cases = [[*c, *z.one_front(c[1], bool(c[4]), b), int(b)] for c in cases for b in ("16", "8", "4")]
        for c, o in zip(cases, self.ask("one", cases)):
            after, halves = z.one_plan(c[0], c[1], c[2], c[3], bool(c[4]), bits=str(c[7]))
            self.assertAlmostEqual(after, o[0], delta=1e-3)
            self.assertLessEqual(abs(halves - o[1]), 2)

    def test_formats(self):
        """bytes of the formats of the K/V cache: the engines' own headers (kv_form.h)"""
        s = z.SIZES
        for b, o in zip(("16", "8", "4"), self.ask("forms", [[16], [8], [4]])):
            for n in (1, 2):
                self.assertEqual(s["inkling"]["heads"] * s["inkling"]["row"][b] / n + s["inkling"]["draft_row"], o[n - 1])
                self.assertEqual(z.CAP["models"]["inkling"]["size_facts"]["kv"][next(k for k, x, _ in z.forms("inkling") if x == b)][str(n)], o[n - 1])
            self.assertEqual(s["inkling"]["chunk"] // (16 * int(b)), o[2])
            self.assertEqual(s["mistral5"]["row"][b], o[3])
            self.assertEqual((s["glimmer"]["window"][b], s["glimmer"]["units"][b]), (o[4], o[5]))

    def test_glm_formats(self):
        """format_kv.h of GLM needs a header of CUDA"""
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        cuda = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(nvcc))), "include")
        if not os.path.isfile(os.path.join(cuda, "cuda_bf16.h")):
            self.skipTest("no CUDA headers")
        src, out = os.path.join(self.dir, "glm.cpp"), os.path.join(self.dir, "glm")
        with open(src, "w") as f:
            f.write('#include <cmath>\n#include <cstdio>\n#include "models/glm/format_kv.h"\nint main() { glm::kv_each([](auto x) { const glm::KvForm f = glm::kv_form<decltype(x)>(); '
                    'printf("%d %zu\\n", f.bits, 12 * f.pos_b(4)); }, glm::KvForms{}); }\n')
        r = subprocess.run([os.environ.get("CXX") or shutil.which("g++") or "c++", "-std=c++20", "-w", "-I", os.path.join(HERE, "..", "src"), "-isystem", cuda, src, "-o", out], text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        got = {b: int(v) for b, v in (x.split() for x in subprocess.run([out], text=True, capture_output=True, check=True).stdout.splitlines())}
        self.assertEqual(got, {b: z.SIZES["glm"]["kv"].get(b) for b in got})
        self.assertEqual({b: z.CAP["models"]["glm"]["size_facts"]["kv"][k]["3"] for k, b, _ in z.forms("glm")}, got)

    def test_deepseek_formats(self):
        """engine.h of DeepSeek: a token in RAM is its rows, on a card also its rope tables; capabilities.json has the rows"""
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        cuda = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(nvcc))), "include")
        if not os.path.isfile(os.path.join(cuda, "cuda_bf16.h")):
            self.skipTest("no CUDA headers")
        src, out, s = os.path.join(self.dir, "ds.cpp"), os.path.join(self.dir, "ds"), z.SIZES["deepseek"]
        with open(src, "w") as f:
            f.write('#include "models/dsv4/engine.h"\nint main() { printf("%zu", dsv4::kv_row_b() + dsv4::ik_row_b()); }\n')
        r = subprocess.run([os.environ.get("CXX") or shutil.which("g++") or "c++", "-std=c++20", "-w", "-I", os.path.join(HERE, "..", "src"), "-isystem", cuda, src, "-o", out], text=True, capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        for k, bits, _ in z.forms("deepseek"):
            pair = int(subprocess.run([out], text=True, capture_output=True, check=True, env={**os.environ, "DSV4_KV_PACKED": "1" if bits == "4" else "0"}).stdout)
            self.assertEqual(s["kv"][bits], 2.5 * pair)                # (rows of a token: 1/2 + 1/2 + 1/2 + 1)
            self.assertEqual(z.idle_size("deepseek", bits)[0], s["kv"][bits])
            self.assertEqual(set(z.CAP["models"]["deepseek"]["size_facts"]["kv"][k].values()), {s["kv"][bits]})
            for x in z.plan("deepseek", z.made_up("3x24:256"), {"kv_bits": bits})["token_bytes"]["card"]:
                self.assertEqual(x, s["kv"][bits] + 512)
        with open(os.path.join(HERE, "..", "src", "models", "dsv4", "load_cards.cuh")) as f:
            text = f.read()
        self.assertIn("(size_t)4 * o.maxctx * 32 * 4;   // rope", text)
        self.assertIn("s == 3 ? o.maxctx : o.maxctx / 2 + 1", text)

    def test_one_front(self):   # m5_run --need 23.2 --cards 1 of 2026-12-29: in front of the experts, behind them, slots
        for original, ctx, front, later, slots in ((0, 65536, 6.197, 1.377, 8676), (0, 262144, 6.221, 1.474, 8456), (1, 65536, 7.921, 1.330, 7600), (1, 262144, 7.944, 1.427, 7378)):
            a, b = z.one_front(ctx, bool(original))
            self.assertAlmostEqual(a, front, delta=0.002)
            self.assertAlmostEqual(b, later, delta=0.002)
            self.assertLessEqual(abs(z.one_plan(23.2, ctx, original=bool(original))[1] - slots), 6)

    def test_mistral_need(self):   # (no compiler: numbers that the engine printed)
        for n, mode, kv, total, other, grows, pool in DATA["mistral5_need"]["rows"]:
            orig, ram = mode == "original", kv == "ram"
            self.assertAlmostEqual(z.m5_other(n, orig), other, delta=0.02)
            self.assertAlmostEqual(z.m5_grows(n, 32), grows, delta=0.1)
            self.assertAlmostEqual(9. * (136 if ram else 660) / n, pool, delta=0.1)
            if n > 1:                                                  # (one card is planned by memory_one.h)
                self.assertAlmostEqual(z.m5_fixed(n, orig), total, delta=0.3, msg=f"{n} {mode} {kv}")
        f = DATA["mistral5_need"]["forms"]                             # the formats, against the same with 8 bits
        for bits in ("16", "4"):
            for (n, kv, total, pool), (_, _, usual, _) in zip(f[bits]["need"], f["8"]["need"]):
                self.assertAlmostEqual(z.m5_prompt(n, 1 << 20, kv == "ram", bits), total - usual, delta=0.003, msg=f"{n} {kv} {bits}")
                self.assertAlmostEqual(9. * (136 if kv == "ram" else z.SIZES["mistral5"]["row"][bits] + 132) / n, pool, delta=0.1)
            cache = lambda b: 9. * 32768 * (z.SIZES["mistral5"]["row"][b] + 8) / GIB
            self.assertAlmostEqual(z.m5_prompt(2, 262144, True, bits) + cache(bits) - cache("8"), f[bits]["keep"] - f["8"]["keep"], delta=0.003)
        for bits in ("16", "8", "4"):
            for ctx, front, later, slots in f[bits]["slots"]:
                a, b = z.one_front(ctx, False, bits)
                self.assertAlmostEqual(a, front, delta=0.002)
                self.assertAlmostEqual(b, later, delta=0.002)
                self.assertLessEqual(abs(z.one_plan(23.2, ctx, bits=bits)[1] - slots), 6)

    def test_mistral_without_drafts(self):
        """the MTP layer is not loaded: its bytes, counted with other_bytes() and expert_bytes() of step_vram.cuh (fast mode)"""
        for n, layer in ((1, 0.170 + 1.594), (2, 0.092 + 0.797), (3, 0.067 + 0.535), (4, 0.053 + 0.398)):
            self.assertAlmostEqual(z.m5_layer(n), layer, delta=0.005, msg=str(n))
        for h in ("1x24:128", "2x24:128", "3x24:128", "4x24:128"):
            a, b = z.plan("mistral5", z.made_up(h)), z.plan("mistral5", z.made_up(h), {"drafts": "off"})
            self.assertGreaterEqual((b["pool_tokens"], -b["experts_ram_gb"]), (a["pool_tokens"], -a["experts_ram_gb"]), h)
            self.assertLess(sum(b["token_bytes"]["card"]), sum(a["token_bytes"]["card"]))

    def test_every_format_changes_the_room(self):
        """on every model: fewer bits never hold less, and somewhere hold more or leave more to the experts"""
        for m in MODELS:
            for h in ("1x24:128", "2x24:256", "3x24:256", "4x24:256"):
                got = {}
                for _, b, _ in z.forms(m):
                    for place in ("vram", "ram") if "bytes" in z.CAP["models"][m]["can"].get("kv_ram", {}) else (None,):
                        r = z.plan(m, z.made_up(h), {"kv_bits": b, **({"kv_place": place} if place else {})})
                        if r["loads"]:
                            got.setdefault(place, []).append((int(b), r))
                for rows in got.values():
                    rows.sort(key=lambda x: -x[0])
                    for (hi, x), (lo, y) in zip(rows, rows[1:]):
                        at = f"{m} {h} {hi} and {lo} bits: {x['pool_tokens']}, {y['pool_tokens']}"
                        self.assertGreaterEqual(y["pool_tokens"], x["pool_tokens"] * 0.99, at)
                        self.assertLessEqual(y["experts_ram_gb"], x["experts_ram_gb"] + 0.05, at)
                        self.assertLess((sum(y["token_bytes"]["card"]), y["token_bytes"]["ram"], y["running_gb"] or 0), (sum(x["token_bytes"]["card"]), x["token_bytes"]["ram"], x["running_gb"] or 0), at)
                        self.assertLess(y["idle_talk_gb"], x["idle_talk_gb"] + 1e-9, at)


class Starts(unittest.TestCase):
    """what servers really did"""
    def test_starts(self):
        self.assertGreaterEqual(len(OURS), 73)
        for s in OURS:
            r, real = z.plan(s["model"], machine(s), s["choice"]), s["real"]
            with self.subTest(model=s["model"], version=s["version"], cards=len(s["cards"]), choice=s["choice"]):
                self.assertTrue(r["loads"])
                self.assertLessEqual(r["ctx"], real["ctx"], "the engine would lower the context")
                self.assertGreaterEqual(r["ctx"], min(real["ctx"] * 0.8, real["ctx"] - 15000))
                self.assertLessEqual(r["pool_tokens"], real["pool"], "a pool that would not be there")
                if real["pool"] - r["pool_tokens"] > 15000:            # (nearly full cards: what 0.1 GB holds)
                    self.assertGreater(r["pool_tokens"], real["pool"] * (0.88 if s["model"] == "mistral5" and tuple(map(int, s["version"].split("."))) < (2, 7, 3) else 0.80 if s.get("audit") else 0.90))   # (Mistral 5 counts its memory in another way since 2.7.3)
                if s.get("audit"):                                     # (everything of these starts was measured: RAM and every card, as audit.py judges them)
                    self.assertLessEqual(abs(r["ram_gb"] - real["ram"]), max(1., 0.03 * r["ram_gb"]))
                    self.assertLessEqual(max(abs(a - b) for a, b in zip(r["vram_gb"], real["vram"])), 1.)
                if "experts_ram" in real:
                    self.assertLess(abs(r["experts_ram_gb"] - real["experts_ram"]), max(1.9, 0.05 * real["experts_ram"]))
                if "idle_ram" in real and tuple(map(int, s["version"].split("."))) >= (2, 6):   # (since then it follows the RAM)
                    self.assertLess(abs(r["idle_ram_gb"] / real["idle_ram"] - 1), 0.15)
                for c, a, b in zip(s["cards"], r["vram_gb"], real.get("vram", [])):
                    if not c["display"] and not c.get("stays"):
                        self.assertLess(abs(a - b), 2.0)
                if "ram" in real and not s.get("audit"):
                    self.assertLess(abs(r["ram_gb"] / real["ram"] - 1), 0.10)

    def test_users(self):
        """what users sent in (tools/setup/add_result.py): looser, nobody can look at their computers; what is off by more than 10 % is listed"""
        for s in USERS:
            r, real, lent = z.plan(s["model"], machine(s), s["choice"]), s["real"], z.CAP["models"][s["model"]]["size_facts"].get("lent")
            if abs(r["ctx"] / real["ctx"] - 1) > 0.1 or not lent and abs(r["pool_tokens"] / real["pool"] - 1) > 0.1:
                print(f"\noff, issue #{s['issue']}: " + add_result.difference(s, DATA)[0], file=sys.stderr)
            with self.subTest(issue=s["issue"], model=s["model"]):
                self.assertTrue(r["loads"], "it runs there, and the setup says that it does not")
                self.assertTrue(add_result.within(r, real, lent))

    def test_data_is_clean(self):
        text = json.dumps(DATA)
        self.assertIsNone(re.search(r"/(home|data\d?|mnt|tmp|run)/|GPU-[0-9a-f]{8}|@", text))


class Everywhere(unittest.TestCase):
    def test_grid(self):
        for m in MODELS:
            top = z.CAP["models"][m]["can"]["ctx"]["max"]
            for h in MACHINES:
                hw = z.made_up(h)
                for c in CHOICES:
                    r = z.plan(m, hw, c)
                    at = f"{m} {h} {c}: {r}"
                    self.assertEqual({"fits", "loads", "ctx", "pool_tokens", "full_conversations", "vram_gb", "ram_gb", "notes", "reasons"} - set(r), set(), at)
                    if not r["loads"]:
                        self.assertFalse(r["fits"], at)
                        self.assertTrue(r["notes"], at)
                        continue
                    want = z.tokens(c.get("max_ctx"))
                    self.assertGreaterEqual(r["ctx"], 4096 if r["fits"] or m != "gpt-oss" else 256, at)
                    self.assertLessEqual(r["ctx"], r["pool_tokens"], at)
                    self.assertGreaterEqual(r["full_conversations"], 1, at)
                    self.assertLessEqual(r["ctx"], top, at)
                    if want:
                        self.assertLessEqual(r["ctx"], (want + 4095) // 4096 * 4096, at)
                        self.assertEqual(r["fits"], r["ctx"] >= max(4096, min(want, top)), at)
                    for v, k in zip(r["vram_gb"], hw["cards"]):
                        self.assertLessEqual(v * 1e9, k["total_mb"] * (1 << 20), at)
                    self.assertGreaterEqual(r["idle_ram_gb"], 0, at)

    def test_no_speeds(self):
        words = re.compile(r"tok(en)?s?\s*/\s*s|per second|\bms\b|\d\s*%|times faster", re.I)
        for m in MODELS:
            for h in MACHINES:
                for c in CHOICES[:13]:
                    hw = z.made_up(h)
                    r = z.plan(m, hw, c)
                    for s in r["notes"] + list(r["reasons"].values()) + list(z.explain(m, hw, z.recommend(m, hw)).values() if not c else []):
                        self.assertIsNone(words.search(s), s)

    def test_more_memory_is_never_worse(self):
        for m in MODELS:
            lo, hi = z.CAP["models"][m]["needs"]["cards"]
            for n in range(lo, hi + 1):
                last = (0, 0)
                for g in (8, 12, 16, 20, 24, 32, 48):
                    r = z.plan(m, z.made_up(f"{n}x{g}:512"), {})
                    if m in ("mistral5", "qwen4", "glimmer"):          # (what gives way there goes in steps, and with room for them the cards hold more of the weights: the context counts)
                        self.assertGreaterEqual(r["ctx"], last[0], f"{m} {n}x{g}")
                    else:
                        self.assertGreaterEqual((r["ctx"], r["pool_tokens"] * 1.02), last, f"{m} {n}x{g}")
                    last = (r["ctx"], r["pool_tokens"])

    def test_recommend(self):
        for m in MODELS:
            for h in MACHINES:
                hw = z.made_up(h)
                c = z.recommend(m, hw)
                if not c:
                    continue
                r = z.plan(m, hw, c)
                self.assertEqual(r["fits"], r["loads"] and r["ctx"] >= 4096, f"{m} {h} {c} {r}")   # what is recommended is not lowered
                self.assertTrue(all(isinstance(x, str) for x in z.explain(m, hw, c).values()))
                if not r["loads"]:                                     # then nothing else does either
                    ids = [str(x["index"]) for x in hw["cards"]]
                    for n in range(1, len(ids) + 1):
                        self.assertFalse(z.plan(m, hw, {"cards": ",".join(ids[:n])})["loads"], f"{m} {h} {n}")
                screen = str(len(hw["cards"]) - 1)
                if screen in c["cards"].split(",") and "free_vram" in c:
                    self.assertGreaterEqual(float(c["free_vram"].split(",")[-1]), 0.5)

    def test_a_longer_request_is_never_served_better(self):
        """Mistral 5 on four small cards: 131,072 tokens asked gave 65,536 where 524,288 were served"""
        for h in ("4x16:64", "4x16:128", "4x20:128", "4x24:128"):
            for bits in ("8", "4"):
                got = {c: z.plan("mistral5", z.made_up(h), {"max_ctx": c, "kv_bits": bits})["ctx"] for c in (32768, 65536, 131072, 262144, 524288, 1 << 20)}
                for a in got:
                    self.assertTrue(all(got[a] == a or got[a] >= got[b] for b in got if b > a), f"{h} {bits} {got}")
                self.assertEqual([got[a] for a in got if a <= 262144], [a for a in got if a <= 262144], f"{h} {bits}")

    def test_longest_selection(self):
        """Mistral 5: a card holds the blocks of a selection at once, one for 4,096 tokens of its share of a conversation; a start with 4 bits promised 3 blocks an SM where the kernels let 2 stand"""
        table, longest = z.SIZES["mistral5"]["select"], lambda n, sms, bits: min(1 << 20, n * sms * z.SIZES["mistral5"]["select"][bits][n - 1] * 4096)
        self.assertEqual({len(v) for v in table.values()}, {4})
        def plan(n, sms, bits):
            hw = z.made_up(f"{n}x24:256")
            for c in hw["cards"]:
                c["sms"] = sms
            return z.plan("mistral5", hw, {"max_ctx": "1M", "kv_bits": bits})
        for bits in table:
            for n in (1, 2, 3, 4):
                for sms in (20, 28, 60, 82, 170):
                    self.assertLessEqual(plan(n, sms, bits)["ctx"], longest(n, sms, bits), f"{n} cards of {sms} SMs, {bits} bits")
            self.assertEqual(plan(1, 82, bits)["ctx"], 1007616)
            self.assertIn("this card reads at most", plan(1, 82, bits)["reasons"]["max_ctx"])
        was = table["4"]
        try:                                                           # it goes by the format: with two blocks an SM only 4 bits are shorter
            table["4"] = (2, 2, 2, 2)
            self.assertEqual([plan(1, 82, b)["ctx"] for b in ("8", "4", "16")], [1007616, 671744, 1007616])
        finally:
            table["4"] = was

    def test_unknown_computer(self):
        for m in MODELS:
            for hw in ({}, {"cards": None}, {"cards": [], "ram_total_gb": None}, {"cards": [{"index": 0, "name": None, "arch": None, "total_mb": None, "free_mb": None, "display": None}] * 1, "ram_total_gb": None}):
                r = z.plan(m, hw, {})
                self.assertFalse(r["loads"])
                self.assertTrue(r["notes"])
                self.assertIsInstance(z.recommend(m, hw), dict)
        r = z.plan("qwen27", {"cards": [dict(index=i, total_mb=24576) for i in range(2)]}, {})
        self.assertTrue(r["loads"])
        self.assertIsNone(r["idle_ram_gb"])
        self.assertTrue(any("RAM is not known" in x for x in r["notes"]))

    def test_no_idle_card(self):
        """a card that the engine would leave out is not recommended, also after the number of conversations at once is set (Muse Glimmer on 3 x 16 GB with a screen)"""
        for sizes in ("16+16+16", "16+16+20", "16+16+24", "12+16+16", "24+24+12", "24+8"):
            for screen in range(sizes.count("+") + 1):
                hw = z.made_up(sizes + ":128")
                for i, c in enumerate(hw["cards"]):
                    c["display"] = i == screen
                for m in z.CAP["models"]:
                    c = z.recommend(m, hw)
                    p = z.plan(m, hw, c) if c else {"loads": False}
                    if p["loads"]:
                        self.assertNotIn(0, p["vram_gb"], (m, sizes, screen, c))

    def test_too_little_ram_is_said(self):
        """a model that needs more RAM than there is says so, whatever else is said about the RAM"""
        n = 0
        for text in ("8:16", "12:32", "16:32", "24:32", "24+24:64", "24+24+24:96"):
            hw = z.made_up(text)
            for m in z.CAP["models"]:
                p = z.plan(m, hw, z.recommend(m, hw))
                total = hw["ram_total_gb"] * GIB / 1e9
                if p["loads"] and p["ram_gb"] > total - max(8, 0.08 * total) + 0.1:
                    n += 1
                    self.assertTrue([x for x in p["notes"] if "may become slow" in x or "too little RAM" in x], (m, text, p["ram_gb"], p["notes"]))
        self.assertGreater(n, 2)

    def test_other_programs(self):
        card = lambda free, **k: dict(index=0, name="c", arch="8.6", total_mb=24576, free_mb=free, display=False, **k)
        hw = lambda *a, **k: dict(cards=[card(*a, **k)], ram_total_gb=64)
        empty, busy, beside = z.plan("glimmer", hw(24176)), z.plan("glimmer", hw(4000)), z.plan("glimmer", hw(20000, stays=True))
        self.assertEqual(empty["pool_tokens"], busy["pool_tokens"])   # another model runs now: it ends first
        self.assertTrue(any("Another program" in x for x in busy["notes"]))
        self.assertLess(beside["pool_tokens"], empty["pool_tokens"])
        self.assertLess(z.plan("glimmer", hw(24176), {"free_vram": "4"})["pool_tokens"], empty["pool_tokens"])

    def test_costs(self):
        hw = z.made_up("2x24:128")
        a, b = z.plan("mistral5", hw), z.plan("mistral5", hw, {"kv_place": "ram", "kv_pool": "4M"})
        self.assertGreater(b["pool_tokens"], a["pool_tokens"])
        self.assertGreater(b["pool_ram_gb"], 14)
        self.assertGreater(b["experts_ram_gb"], a["experts_ram_gb"])
        self.assertTrue(any("index" in x for x in b["notes"]))
        r = z.plan("flash", z.made_up("3x24:128"), {"max_ctx": "1M"})
        self.assertFalse(r["fits"])
        self.assertTrue(any("in RAM" in x for x in r["notes"]))
        self.assertGreater(z.plan("qwen27", hw, {"kv_bits": 4})["pool_tokens"], 1.3 * z.plan("qwen27", hw)["pool_tokens"])

    def test_lists(self):
        hw = z.made_up("2x24:128")
        rows = z.pools("mistral5", hw)
        self.assertEqual([x["tokens"] >> 20 for x in rows], [1, 2, 3, 4])
        self.assertTrue(all(x["fits"] for x in rows), rows)
        for k in ("pool_ram_gb", "card_gb", "experts_ram_gb"):
            self.assertEqual([x[k] for x in rows], sorted(x[k] for x in rows), k)
        one = z.made_up("1x24:128")                                    # one card: a larger pool takes the place of experts (measured on 2026-12-29: 2,936,832 for 3,000,000)
        self.assertTrue(z.pools("mistral5", one)[2]["fits"])
        r, usual = z.plan("mistral5", one, {"kv_pool": 3000000}), z.plan("mistral5", one)
        self.assertLessEqual(r["pool_tokens"], 2936832)
        self.assertGreater(r["pool_tokens"], 2850000)
        self.assertIn("experts", r["reasons"]["kv_pool"])
        self.assertLess(z.plan("mistral5", one, {"kv_pool": "40M"})["pool_tokens"], 20 << 20)
        self.assertGreater(z.plan("mistral5", one, {"max_ctx": "1M"})["pool_tokens"], 1.5 * usual["pool_tokens"])
        self.assertIsNone(z.pools("glimmer", hw)[0]["card_gb"])
        rows = z.contexts("qwen27", hw)
        self.assertEqual([x["tokens"] for x in rows if x["fits"]], [131072, 262144, 524288])
        self.assertEqual(max(x["tokens"] for x in z.contexts("gpt-oss", hw)), 131072)

    def test_checkpoint(self):
        """config.json and the size of the files where a checkpoint is there"""
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump({"text_config": {"layer_types": ["full_attention"] * 8 + ["linear"] * 24, "num_key_value_heads": 4}}, f)
            hw = z.made_up("2x24:128")
            usual, half = z.plan("qwen27", hw), z.plan("qwen27", hw, {"folder": d})
            self.assertGreater(half["pool_tokens"], 1.7 * usual["pool_tokens"])
            with open(os.path.join(d, "model.safetensors"), "wb") as f:
                f.truncate(31_600_000_000)
            os.remove(os.path.join(d, "config.json"))
            self.assertEqual(z.plan("qwen27", hw, {"folder": d})["pool_tokens"], z.plan("qwen27", hw, {"checkpoint": "int8"})["pool_tokens"])
        self.assertEqual(z.plan("qwen27", hw, {"folder": "/nowhere"})["pool_tokens"], usual["pool_tokens"])

    def test_amounts(self):
        for s, n in (("2.5M", 2621440), ("2,5m", 2621440), ("800K", 819200), ("262K", 262144), (4096, 4096), ("5000", 5000), ("20GB", None), ("x", None), (None, None)):
            self.assertEqual(z.tokens(s), n, s)
        self.assertEqual(z.gigabytes("20GB"), 20e9)
        self.assertEqual(z.gigabytes("1.5"), 1.5e9)
        self.assertEqual((z.tok(262144), z.tok(1048576), z.tok(2621440), z.tok(8192)), ("262K", "1M", "2.5M", "8K"))

    def test_facts_agree(self):
        """capabilities.json size_facts (bytes a token and card) and the sizes here"""
        kv = {m: z.CAP["models"][m]["size_facts"]["kv"] for m in MODELS}
        s = z.SIZES
        for n, b in kv["qwen27"]["8"].items():                         # (its 4-bit numbers there count rows of 160 bytes; src/common/kernels/ops.cuh: kKv4Row = 144)
            self.assertAlmostEqual((s["qwen27"]["layers"] * 2 * s["qwen27"]["row"]["8"] + 512) * 4 / int(n) / b, 1, delta=0.03)
        with open(os.path.join(HERE, "..", "src", "common", "kernels", "ops.cuh")) as f:
            self.assertEqual(int(re.search(r"kKv4Row = (\d+)", f.read())[1]), s["qwen27"]["row"]["4"])
        self.assertEqual(18 * 3 * s["gpt-oss"]["row"]["16"], kv["gpt-oss"]["bf16"]["3"])
        self.assertEqual(18 * 3 * s["gpt-oss"]["row"]["8"], kv["gpt-oss"]["fp8"]["3"])
        self.assertEqual(18 * 3 * s["gpt-oss"]["row"]["12"], kv["gpt-oss"]["k12"]["3"])
        for k, bits, _ in z.forms("mistral5"):
            for n, b in kv["mistral5"][k].items():
                self.assertEqual(9 * (s["mistral5"]["row"][bits] + 132) // int(n), b)
            self.assertEqual(9 * s["mistral5"]["row"][bits], z.CAP["models"]["mistral5"]["can"]["kv_ram"]["bytes" + ("" if bits == "8" else bits)])
        for k, _, _ in z.forms("glimmer"):
            self.assertEqual(2 * s["glimmer"]["page"] // s["glimmer"]["page_pos"], kv["glimmer"][k]["1"])


def amounts(text, unit="GB"):
    return [float(x) for x in re.findall(rf"(\d+(?:\.\d+)?) {unit}\b", text)]


class Costs(unittest.TestCase):
    def test_parts_add_up(self):
        for m in MODELS:
            for h in MACHINES:
                hw = z.made_up(h)
                for c in CHOICES:
                    r = z.plan(m, hw, c)
                    at = f"{m} {h} {c}: {r['cards_gb']} {r['ram_parts_gb']} {r['vram_gb']} {r['ram_gb']}"
                    if not r["loads"]:
                        continue
                    self.assertEqual(len(r["cards_gb"]), len(r["vram_gb"]), at)
                    for x, v, card in zip(r["cards_gb"], r["vram_gb"], hw["cards"]):
                        self.assertAlmostEqual(sum(x[k] for k in ("model", "experts", "conversations", "images")), v, places=6, msg=at)
                        self.assertAlmostEqual(sum(x.values()), card["total_mb"] * (1 << 20) / 1e9, delta=0.11, msg=at)
                        self.assertGreaterEqual(min(x.values()), 0, at)
                        if v:
                            self.assertGreater(x["model"], 0.4, at)    # (weights and buffers are what is left: too little of it means that a part was counted twice)
                    self.assertAlmostEqual(sum(r["ram_parts_gb"].values()), r["ram_gb"], places=6, msg=at)
                    self.assertGreater(r["ram_parts_gb"]["server"], 1.4, at)
                    head, rows = z.summary(r, hw)
                    whole = next(i for i, x in enumerate(rows) if x[0].startswith("Engine"))
                    for col in range(len(head)):
                        self.assertAlmostEqual(sum(float(x[1][col] or 0) for x in rows[:whole]), float(rows[whole][1][col]), places=6, msg=at)

    def test_a_token(self):
        """bytes of a token: as capabilities.json has them, for every format and number of cards"""
        for m in MODELS:
            facts = z.CAP["models"][m]["size_facts"]["kv"]
            for form, by in facts.items():
                for n, b in by.items():
                    n = int(n)
                    r = z.plan(m, dict(z.made_up(f"{n}x24:256"), cards=[dict(index=i, arch="8.6", total_mb=24576) for i in range(n)]), {"kv_place": "vram", **({"split": "tp"} if m == "qwen4" and n < 3 else {}), "kv_bits": z.FORMS[form][0]})
                    if m == "mistral5" and n == 1:                     # (one card always keeps them in RAM)
                        continue
                    if m == "deepseek":                                # (there the facts count the rows, the plan also their tables)
                        continue
                    self.assertAlmostEqual(max(r["token_bytes"]["card"][:2]) / b, 1, delta=0.04, msg=f"{m} {form} {n} {r['token_bytes']}")
                    self.assertEqual(r["kv_form"], next(name for k, _, name in z.forms(m) if k == form))

    def test_words_are_the_plans(self):
        for m in MODELS:
            for h in ("1x24:64", "2x24:64", "3x24:256", "4x16:256"):
                hw = z.made_up(h)
                base = z.recommend(m, hw)
                b = z.plan(m, hw, base)
                if not b["loads"]:
                    continue
                for c in ({"max_ctx": 131072}, {"kv_bits": "4"}, {"free_vram": "3"}, {"max_seqs": 16}, {"max_ctx": 1048576, "kv_place": "ram"}, {"weights": "original"}):
                    p = z.plan(m, hw, {**base, **c})
                    if not p["loads"]:
                        continue
                    text = z.and_so(z.then(p, b))
                    at = f"{m} {h} {c}: {text}"
                    d = round(p["experts_ram_gb"] - b["experts_ram_gb"], 1)
                    if "experts in RAM" in text:
                        self.assertIn(f"{z.gb(abs(d) * 1e9)} {'more' if d > 0 else 'less'} of the experts in RAM", text, at)
                    else:
                        self.assertLess(abs(d), 0.1, at)
                    d = p["pool_tokens"] - b["pool_tokens"]
                    if "room for" in text:
                        self.assertIn(f"room for {z.tok(abs(d))} tokens {'more' if d > 0 else 'less'} ({p['kv_form']})", text, at)
                    cards, ram = [max(0, p["ctx"] - p["lent_from"]) * x / 1e9 for x in p["token_bytes"]["card"]], p["ctx"] * p["token_bytes"]["ram"] / 1e9
                    said, want = z.full(p), [z.gb(x * 1e9) for x in [ram, min([x for x in cards if x >= 0.05] or [0]), max(cards)] if x >= 0.05]
                    for x in want:
                        self.assertIn(x[:-3], said, at)
                    self.assertTrue(not want or p["kv_form"] in said, said)

    def test_free_vram_takes_from_the_experts(self):
        """Qwen4 on small cards: more memory left free is taken from the experts on the card and lies in RAM then; weights and buffers stay as they are (exchange_pp_plan.h small_margin_extra)"""
        n = 0
        for text in ("8:32", "10:32", "12:32", "16:32", "8+8:64", "12+12:64"):
            hw = z.made_up(text)
            for place in ("vram", "ram"):
                last = None
                for keep in (0.256, 0.5, 1, 1.5, 2, 2.5, 3, 4):
                    p = z.plan("qwen4", hw, dict(free_vram=keep, max_seqs=4, kv_place=place, max_ctx=262144))
                    if not p["loads"]:
                        break
                    with self.subTest(cards=text, place=place, free_vram=keep):
                        self.assertAlmostEqual(sum(c["experts"] for c in p["cards_gb"]) + p["experts_ram_gb"], 40960 * 405504 / 1e9, delta=0.21)      # (rounded numbers)
                        if last:
                            q, before = last
                            self.assertGreaterEqual(p["experts_ram_gb"], q["experts_ram_gb"] - 1e-6 if p["ctx"] == q["ctx"] else q["experts_ram_gb"] - 1)
                            if p["ctx"] == q["ctx"] and min(c["experts"] for c in p["cards_gb"]) > 0.05:
                                self.assertAlmostEqual(p["experts_ram_gb"] - q["experts_ram_gb"], (keep - before) * len(p["cards_gb"]), delta=0.11 * len(p["cards_gb"]))
                                self.assertAlmostEqual(p["cards_gb"][0]["model"], q["cards_gb"][0]["model"], delta=0.21)
                    last, n = (p, keep), n + 1
        self.assertGreater(n, 60)

    def test_version_is_counted_once(self):
        """what another version of a model takes more: on the cards and in RAM together never more than it is larger"""
        n = 0
        for m in z.CAP["models"]:
            for key, value in (("checkpoint", "int6"), ("checkpoint", "int8"), ("weights", "original")):
                options = z.CAP["models"][m]["can"].get("checkpoint" if key == "checkpoint" else "mode", {}).get("options") or []
                if not any(value in (x[0], *x[3].split()) for x in options):
                    continue
                for text in ("8:32", "12:32", "24:64", "24+24:64", "24+24+24:128"):
                    hw = z.made_up(text)
                    c = z.recommend(m, hw)
                    a, b = z.plan(m, hw, c), z.plan(m, hw, {**c, key: value})
                    if not a["loads"] or not b["loads"]:
                        continue
                    n += 1
                    larger = z.SIZES["qwen4"]["groups"] * (z.SIZES["qwen4"]["group6"] - z.SIZES["qwen4"]["group"]) / 1e9 if value == "int6" else b["version_gb"] * len(b["cards_gb"])
                    copies = 2 if m == "qwen4" and len(b["cards_gb"]) == 3 else 1
                    with self.subTest(model=m, version=value, cards=text):
                        got = sum(z.heavier(b, a)) + b["experts_ram_gb"] - a["experts_ram_gb"]
                        self.assertLessEqual(got, copies * larger * 1.02 + (1.4 if m == "mistral5" else 0.31) * len(b["cards_gb"]))      # (Mistral 5: whole experts, and a larger pool on one card)
                        self.assertGreater(got, 0)
        self.assertGreater(n, 8)

    """what every setting takes: the numbers are those of the plans, and nothing is lost between the parts"""
    def test_table(self):
        speed = re.compile(r"tok(en)?s?/s|per second|\bms\b|minutes|seconds|hours", re.I)
        for m in MODELS:
            for h in ("1x8:32", "1x24:64", "2x24:64", "3x24:256", "4x16:256"):
                hw = z.made_up(h)
                rows, text = z.costs(m, hw), z.markdown(m, hw)
                self.assertIsNone(speed.search(text))
                if not z.plan(m, hw, z.recommend(m, hw))["loads"]:
                    self.assertEqual(rows, [])
                    continue
                self.assertEqual({len(re.findall(r"(?<!\\)\|", x)) for x in text.split("\n") if x.startswith(("| `", "| version"))}, {6})
                want = {"--cards", "--max-ctx", "--kv-bits"}
                self.assertEqual(want - {x["option"] for x in rows}, set(), f"{m} {h}")
                for o in {x["option"] for x in rows}:
                    self.assertLessEqual(sum(x["usual"] for x in rows if x["option"] == o), 1, f"{m} {h} {o}")
                for x in rows:
                    self.assertEqual(x["text"], x["text"].strip("; "), x)
                    if x["option"] in ("--max-ctx", "--kv-pool", "--kv-place") and "too long" not in x["text"] and "not fit" not in x["text"]:
                        self.assertIn("(" + z.plan(m, hw, {})["kv_form"] + ")", x["text"], f"{m} {h} {x}")
        a, b = z.markdown("qwen27", z.made_up("2x24:64")), z.markdown("qwen27", z.made_up("2x24:64"), {"kv_bits": "4"})
        self.assertIn("(8-bit)", a)
        self.assertNotIn("(8-bit)", "\n".join(x for x in b.split("\n") if not x.startswith("| `--kv-bits` | 8")))

    def test_help(self):
        """the general amounts in the texts of --help hold for every model"""
        sys.path.insert(0, os.path.join(HERE, "..", "server"))
        from core import options
        text = {k: v[1] for k, v in options.HELP.items()}
        lo, hi = map(int, re.search(r"(\d+) to (\d+) GB of RAM for 1M tokens", text["kv_place"]).groups())
        idle = [float(x) for x in re.search(r"takes ([\d.]+) to ([\d.]+) GB", text["idle_ram"]).groups()]
        seat, more = amounts(text["max_seqs"])[0], amounts(text["weights"])[0]
        for m in MODELS:
            n = z.CAP["models"][m]["needs"]["cards"][0]
            for k in range(n, z.CAP["models"][m]["needs"]["cards"][1] + 1):
                hw = z.made_up(f"{k}x24:512")
                r = z.plan(m, hw, {"kv_place": "ram"})
                if r["token_bytes"]["ram"]:
                    self.assertTrue(lo * 0.97 <= r["token_bytes"]["ram"] * (1 << 20) / 1e9 <= hi, m)
                self.assertTrue(round(idle[0], 1) <= r["idle_talk_gb"] < idle[1] + 0.5, (m, r["idle_talk_gb"]))
                self.assertLessEqual(r["running_gb"] or 0, seat, m)
                self.assertLessEqual(z.plan(m, hw, {"weights": "original"})["version_gb"], more, m)
        self.assertLess(max(x for x, _ in z.IMAGES.values()), 1.5e9)
        self.assertLess(max(x for _, x in z.IMAGES.values()), 3.5e9)
        for m in ("qwen27", "qwen4", "flash"):
            card = lambda b: max(z.plan(m, z.made_up("2x24:256"), {"kv_bits": b})["token_bytes"]["card"])
            self.assertAlmostEqual(card("8") / card("4"), float(re.search(r"about ([\d.]+) times", text["kv_bits"])[1]), delta=0.05)


def table():
    print("| Model | Version | Cards | Settings | Context (computed / real) | Pool (computed / real) | Difference | Experts in RAM, GB |\n|---|---|---|---|---|---|---|---|")
    for s in DATA["starts"]:
        r, x = z.plan(s["model"], machine(s), s["choice"]), s["real"]
        size = "+".join(str(round(c["total_mb"] / 1024)) for c in s["cards"])
        source = f" (issue #{s['issue']})" if s.get("issue") else ""
        print(f"| {s['model']} | {s['version']}{source} | {size} | {', '.join(f'{k} {v}' for k, v in s['choice'].items()) or 'none'} | {r['ctx']:,} / {x['ctx']:,} | {r['pool_tokens']:,} / {x['pool']:,} | {100 * (r['pool_tokens'] / x['pool'] - 1):+.1f} % | "
              + (f"{r['experts_ram_gb']} / {x['experts_ram']}" if "experts_ram" in x else "") + " |")


class Inkling(unittest.TestCase):
    """The room of Inkling-2-Mini against the engine's own steps (src/models/inkling/memory.inc fit_memory), with the free memory that real starts printed. Until the engine can be asked itself (after
    2.7.3), this is its rule in as few lines as it takes, fed with its log lines and not with the numbers of sizing.py"""
    RING, CHUNK, MOST = 339345408, 1 << 21, 2095104                # bytes of a ring set (0.34 GB in the log); a piece of the pool on one card; POOL_MAX
    # cards, bits: (rows with drafts, ring sets counted in them), from the logs of 2026-12-29: 2 x 24 GB with 8 slots; 1 x 24 GB "every ring set at load: 118029 rows" in 8 bits, the other
    # formats have the same bytes
    REAL = {(2, "8"): (1002496, 7), (2, "16"): (565248, 7), (2, "4"): (1557504, 7), (1, "8"): (118029, 7), (1, "16"): (118029 * 18752 / 34880, 7), (1, "4"): (118029 * 18752 / 11328, 7)}
    ROW = {(1, "8"): 18752, (1, "16"): 34880, (1, "4"): 11328, (2, "8"): 10432, (2, "16"): 18496, (2, "4"): 6720}

    def engine(self, n, bits, ctx, seqs, asked=0):
        """rows of the pool, are drafts on"""
        rows, rings = self.REAL[n, bits]
        row = self.ROW[n, bits]
        free = rows * row + rings * self.RING                      # bytes for rows and ring sets beside everything else, with drafts
        without = 1.19e9                                           # what the drafter takes with 8 slots (184,067 rows without it at 6.96 GB, 118,029 with it at 7.30 GB)
        plain = row - 2112                                         # a row without the drafter's part
        slots = seqs if n > 1 and seqs < 8 and seqs * ctx >= self.MOST else 8
        fit = lambda dr, rg: (free + (0 if dr else without) - rg * self.RING) / (row if dr else plain)
        if asked:
            asked = min(asked, self.MOST)
            if fit(True, slots - 1) >= asked:
                return asked, True
            a, b = (int(fit(d, slots - 1)) // 1024 * 1024 for d in (True, False))
            return (asked, False) if b >= asked else (max(a, b), a >= b)
        want = min(slots * ctx, self.MOST)
        lazy = n == 1 and fit(True, slots - 1) < want
        rg, page = (0, self.CHUNK // (16 * int(bits))) if lazy else (slots - 1, 1024)
        return int(min(fit(True, rg), want)) // page * page, True

    def test_every_combination(self):
        n_ = 0
        for (n, bits) in self.REAL:
            pc = dict(z.made_up(f"{n}x24:128"), p2p=True)
            pc["cards"] = [dict(c, display=False, free_mb=24120) for c in pc["cards"]]
            for ctx in (8192, 32768, 65536, 131072, 262144, 524288, 1048576):
                for seqs in (1, 2, 4, 7, 8):
                    for asked in (0, 32768, 65536, 163840, 225280, 409600, 614400, 2000000):
                        c = {"max_ctx": ctx, "max_seqs": seqs, "kv_bits": bits, **({"kv_pool": asked} if asked else {})}
                        p, (rows, drafts) = z.plan("inkling", pc, c), self.engine(n, bits, ctx, seqs, asked)
                        n_ += 1
                        with self.subTest(cards=n, **c):
                            self.assertLessEqual(p["pool_tokens"], rows * 1.005)                      # never more than the engine takes
                            self.assertGreaterEqual(p["pool_tokens"], 0.9 * rows - 4096)              # and not far below
                            if not drafts:
                                self.assertIn("drafts", " ".join(p["notes"]))
                            self.assertLessEqual(p["seqs"], 8)
        self.assertEqual(n_, 6 * 7 * 5 * 8)

    def test_the_model_does_not_grow_with_the_context(self):
        pc = dict(z.made_up("2x24:128"), p2p=True)
        model = {c: z.plan("inkling", pc, {"max_ctx": c, "kv_bits": 4})["cards_gb"][0]["model"] for c in (8192, 32768, 262144, 1048576)}
        self.assertLess(max(model.values()) - min(model.values()), 1.0, model)      # (7.4 GB before: free memory was counted as model)

    def test_a_typed_amount_says_what_it_costs(self):
        one = lambda **c: z.plan("inkling", dict(z.made_up("1x24:128")), c)
        self.assertIn("drafts", " ".join(one(kv_pool="160K")["notes"]))
        self.assertNotIn("drafts", " ".join(one(kv_pool="60K")["notes"]))
        self.assertLess(one(kv_pool="220K")["pool_tokens"], 215000)


class Formats(unittest.TestCase):
    def test_speed_within_the_spread(self):
        """a difference within the spread of the runs is none (gpt-oss, 3.5 % with runs that differ by 3 to 4 %), a clear one stays"""
        two = lambda a, b, s: kv_facts.between(dict(short=dict(write=a, read=a, spread=s)), dict(short=dict(write=b, read=b, spread=s)), "write", "short")
        self.assertEqual((two(314.6, 303.8, 0.033), two(314.6, 303.8, 0.005), two(350, 303.8, 0.033), two(101.5, 100, 0.)), (0, 4, 15, 0))

    def test_mistral_near_a_limit(self):
        """three cards: how prompts are read depends on the free memory, and that is reckoned up to 4 % too low: near a limit the promise is the smaller room. 2026-12-29: 4 bits without drafts promised 4 % too much"""
        pc, own, seen = z.made_up("3x24:256"), z.m5_own, 0
        pc["cards"][1]["display"], pc["cards"][2]["display"] = True, False
        for used in range(900, 3300, 40):
            pc["cards"][1]["free_mb"] = 24576 - used
            for c in [dict(kv_bits=b, drafts=d) for b in ("8", "4", "16") for d in ("auto", "off")]:
                promised = z.plan("mistral5", pc, c)["pool_tokens"]
                for more in (1., 1.02, 1.04):
                    def engine(free, per, want, asked, p2p):           # load_own_plan.h, with the memory that a start may find
                        pool = lambda x: max(0., free * more - x) * z.GIB / per
                        return next((x for x in z.SIZES["mistral5"]["own_rows"] if pool(x + 0.0625) >= 0.92 * pool(0) or not asked and pool(x + 0.0625) >= (2 if p2p else 1) * max(1000000, want)), 0.) - free * (more - 1)
                    with unittest.mock.patch.object(z, "m5_own", engine):
                        self.assertLessEqual(promised, z.plan("mistral5", pc, c)["pool_tokens"] + 1, (used, c, more))
                    seen += 1
        self.assertEqual(seen, 1080)

    def test_no_format_promises_more_than_it_gave(self):
        """every format of every model: the room against that of the default format, as promised and as measured (kv_measured.json). 2026-12-29: 4 bits on Mistral 5 promised 1.66 times, the engine gave 1.33"""
        for k, m in z.CAP["models"].items():
            x = kv_facts.load()[k]
            if "speed" not in x:
                continue
            n, forms = len(x["cards"].split(",")), z.forms(k)
            pc, choice = z.made_up(f"{n}x24:256"), {"drafts": "off"}          # (measured without drafts)
            usual, real = z.plan(k, pc, choice)["pool_tokens"], x["speed"][forms[0][1]]["pool"]
            for _, bits, _ in forms[1:]:
                with self.subTest(model=k, bits=bits):
                    promised, gave = z.plan(k, pc, dict(choice, kv_bits=bits))["pool_tokens"], x["speed"][bits]["pool"]
                    if promised > gave:                       # (a cautious promise for the default makes the ratio larger, not the room)
                        self.assertLess(promised / usual, 1.1 * gave / real)


if __name__ == "__main__":
    table() if "--table" in sys.argv else unittest.main()
