import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from return_pred import ReturnPredictor, _program, _call_fields  # noqa: E402

fails = 0


def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL", what)


def xml(cmd, tool="bash", timeout=None):
    t = f"<parameter=timeout>\n{timeout}\n</parameter>\n" if timeout is not None else ""
    return f"\n<function={tool}>\n<parameter=command>\n{cmd}\n</parameter>\n{t}</function>\n"


check(_program("cd /x && FOO=1 pytest -q tests") == "pytest", "cd and env skipped")
check(_program("git -C repo push origin main") == "git repo", "two-word program")
check(_program("python3 -m pytest -x") == "python3 pytest", "python -m")
check(_program("timeout 600 cmake --build build") == "cmake build", "timeout wrapper")
check(_call_fields(xml("ls", timeout=120000))[2] == 120.0, "timeout in ms")
check(_call_fields('{"name": "bash", "arguments": {"command": "make -j8", "timeout": 30}}')[:2] == ("bash", "make -j8"), "json call")

r = ReturnPredictor()
s, k = r.predict(xml("sleep 300 && git status"))
check(s >= 302 and k == "bash:git status", f"explicit sleep {s} {k}")
s, k = r.predict(xml("sleep 3000", timeout=60000))
check(s <= 62, f"timeout caps {s}")
s, k = r.predict(None)
check(k == "final" and s == 120, f"final reply {s} {k}")
s, k = r.predict(None, cut=True)
check(s == 5 and k is None, f"cut reply {s} {k}")
s, k = r.predict("")
check(s == 30 and k == "tool", f"unparsed call {s} {k}")
s, k = r.predict(xml("sleep 900"))
check(s >= 902, f"explicit sleep beats the guess cap {s}")
s, k = r.predict("\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n")
check(s == 3.0 and k == "read", f"quick tool {s} {k}")

for g in (100, 120, 140):
    r.ended("c1", "bash:cmake build", now=0.0)
    r.started("c1", now=g)
s, k = r.predict(xml("cd b && cmake --build build -j"))
check(abs(s - 120) < 1e-6 and k == "bash:cmake build", f"learned kind {s} {k}")
s, k = r.predict(xml("cmake --install build"))
check(abs(s - 120) < 1e-6, f"tool fallback {s}")
r.ended("c2", "bash:quick", now=0.0)
r.started("c2", now=0.3)
r.started("c2", now=50)
check(r.stats().get("bash:quick", {}).get("median_s") == 50, "retry within a second keeps the pending turn")
r.started("nobody", now=5)
r.learn("bash:x", 99999)
check("bash:x" not in r.stats(), "long gap ignored")

with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "s.json")
    a = ReturnPredictor(p)
    a.learn("bash:pytest", 20)
    a.learn("bash:pytest", 40)
    a.save(force=True)
    b = ReturnPredictor(p)
    check(b.predict(xml("pytest -q"))[0] == 30, "persisted")

print("all passed" if not fails else f"{fails} failed")
sys.exit(1 if fails else 0)
