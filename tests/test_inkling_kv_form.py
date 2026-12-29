"""[ink-kv-bits] the K / V row forms of the Inkling engine (src/models/inkling/kv_form.h) on the CPU: sizes, layout, pack /
unpack, the attention's arithmetic over packed rows, names. No GPU; needs g++ (fp16 type); a few seconds.

  python3 tests/test_inkling_kv_form.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cxx = shutil.which("g++-15") or shutil.which("g++")
    if not cxx:
        print("SKIP: no g++")
        return 0
    with tempfile.TemporaryDirectory(prefix="qe_ikvf_") as tmp:
        exe = os.path.join(tmp, "inkling_kv_form")
        subprocess.check_call([cxx, "-O2", "-Wall", "-Wextra", "-std=c++20", "-o", exe, os.path.join(HERE, "inkling_kv_form.cpp")])
        p = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        print(p.stdout + p.stderr, end="")
        return p.returncode


if __name__ == "__main__":
    sys.exit(main())
