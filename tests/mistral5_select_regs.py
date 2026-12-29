#!/usr/bin/env python3
"""All blocks of a row's selection wait for each other, so a card holds them all at once: one for every 4,096 rows of a conversation that lie on it. How many an SM holds follows from the registers and the shared memory
that the compiler gave the launches with a selection. The engine asks the driver for them at a start (Engine::Impl::longest_context); tools/setup/sizing.py has them written down (SIZES["mistral5"]["select"]), and this
compares its numbers with a build, for 1 to 4 cards and every form of the K/V rows. CPU only, needs cuobjdump.
  python3 tests/mistral5_select_regs.py build_mistral5 [ARCH, sm_86] [SMs of a card, 82]"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.setup.sizing import SIZES
build, arch, sms = sys.argv[1], (sys.argv[2:] or ["sm_86"])[0], int((sys.argv[3:] or [82])[0])
FORMS = {"0": "8", "1": "16", "2": "4"}                    # kv_form.h KV_FP8, KV_BF16, KV_K4
bad = 0
for n in range(1, 5):
    o = subprocess.run(["cuobjdump", "-arch", arch, "-res-usage", f"{build}/m5_engine_cards{n}.o"], capture_output=True, text=True).stdout
    found = re.findall(r"Function (\S+?):\s+(.*)", o)
    names = subprocess.run(["c++filt"], input="\n".join(f[0] for f in found), capture_output=True, text=True).stdout.splitlines()
    least = {}
    for name, (_, use) in zip(names, found):
        m = re.search(r"SelectG<.*?KvPut<\D*(\d+)", name.replace("(int)", "").split("(m5::")[0])   # (Select, SelectT: M5_SCAN_TC=0 and --kv copy, not a start of the server; the engine looks at them too)
        if "k_stage" not in name or not m: continue
        u = {k: int(v) for k, v in re.findall(r"(\w+):(\d+)", use)}
        k = min(65536 // 32 // max(8, (u["REG"] + 7) // 8 * 8) // 4, 1536 // 128, 102400 // max(1, u.get("SHARED", 0)))   # sm_blocks (step_plan.h) for 128 threads
        f = FORMS[m.group(1)]
        least[f] = min(least.get(f, (99,)), (k, -u["REG"], name))
    for f in ("8", "4", "16"):
        k, said = least.get(f, (0, 0, ""))[0], SIZES["mistral5"]["select"][f][n - 1]
        ok = 0 < k == said
        bad += not ok
        print(f"{'ok    ' if ok else 'FAILED'} {n} card{'s'[:n > 1]}, {f:>2} bits: {k} blocks an SM in the tightest launch ({-least.get(f, (0, 0))[1]} registers), sizing.py says {said}; {sms} SMs a card: {min(1 << 20, n * sms * k * 4096):,} tokens")
print(f"{12 - bad} of 12 as sizing.py says")
sys.exit(bad > 0)
