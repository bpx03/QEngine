"""Host test (no cards) of what /api/stats and the ready line show of Mistral 5's pool: engine.Engine.pool_info reads the
optional qe_pool_pages ({pages, free, lent, waiting, positions per page, host RAM}); with M5_KV=ram the library answers
qe_kv_in_ram, so the ready line says "kv ram". A fake library stands in for libqmistral5.so; the C side is checked by
tests/mistral5_review7_capi.sh tree stats.

  python3 tests/mistral5_stats_host_test.py"""
import ctypes
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import engine as eng  # noqa: E402
from qe_env import ready_line  # noqa: E402

fails = []


class Lib:
    def qe_pool_pages(self, h, out, n):
        v = [30, 24, 4, 1, 3072, 1]
        for i in range(min(n, 6)):
            out[i] = v[i]
        return min(n, 6)

    def qe_kv_in_ram(self, h):
        return 1


E = eng.Engine.__new__(eng.Engine)
E.lib, E.h, E.slots, E.pool_tokens, E.max_t, E._active = Lib(), None, [], 92160, 65536, set()
E.fns = {"qe_pool_pages", "qe_kv_in_ram"}
pi = E.pool_info(convs=False)
want = {"pages": 30, "free": 24, "lent": 4, "waiting": 1, "page_tokens": 3072, "host_ram": True}
print("pool_info pool_pages:", pi.get("pool_pages"))
if pi.get("pool_pages") != want:
    fails.append(f"pool_info: pool_pages {pi.get('pool_pages')!r}, want {want}")
E.fns = set()
if E.pool_info(convs=False).get("pool_pages", "missing") is not None:
    fails.append("an engine without qe_pool_pages: pool_pages should be None")
kv = bool(Lib().qe_kv_in_ram(None)) if "qe_kv_in_ram" in eng.SINGLE else False
line = ready_line("mistral-5-nano-qengine", 65536, 2, kv, "127.0.0.1", 8000)
print(line)
if "kv ram" not in line:
    fails.append("ready line: M5_KV=ram should say kv ram")
if "qe_pool_pages" not in eng.SIGS or "qe_pool_pages" not in eng.SINGLE:
    fails.append("engine.py does not bind qe_pool_pages")
for f in fails:
    print("FAIL", f)
print("PASS" if not fails else f"{len(fails)} FAIL")
sys.exit(1 if fails else 0)
