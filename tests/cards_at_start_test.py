#!/usr/bin/env python3
"""No engine fixes the number of cards when it is compiled ("Nothing about the machine is fixed at compile time"). CPU, source text only.

Refused in src/models/*/ and src/common/:
  - M5_NG, and any other macro for a number of cards: #if / #ifdef / #define on *_NG, *NGPU*, *CARDS, *RANKS
  - a constant that is the number of cards (constexpr int NG = 3, NGPU, NCARDS, ..). The one place where it may stand is src/models/mistral5/engine_cards<n>.cu: the device code for n cards, all four in one library,
    chosen by cards_new() at the start; and exactly engine_cards1.cu to engine_cards4.cu
Refused in what builds and packs the engines: -D for a number of cards, NG= for a build, and a build folder or library for a number of cards (build_mistral5_2, qmistral5_4.dll).
A test program may be compiled for one number (-DCARDS=2, tests/mistral5_cards.h): it is not the engine.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUFFIX = {".cuh", ".cu", ".h", ".hpp", ".cpp", ".c", ".cc"}
# names of a number of cards, whatever stands in front (M5_NG, kNumGpus, DSV4_NC); a bound (MAX_GPUS, MAXCARDS, kMaxRanks) is not one
WORD = r"(?:\w+_)?(?:NG|NC|GPUS|N_?GPUS?|CARDS|N_?CARDS?|RANKS|N_?RANKS?|NUM_(?:GPUS|CARDS|RANKS))"
NAME = rf"(?!\w*(?:MAX|Max|max|MOST|most))(?:{WORD}|k?(?:Num|N)?(?:Cards|Gpus|GPUs|Ranks)|(?:n_?|num_?)?(?:cards|gpus|ranks)|ng)"
CONDITION = re.compile(rf"^\s*#\s*(?:if|ifdef|ifndef|elif|define)\b.*\b(?!\w*(?:MAX|MOST)){WORD}\b")
FIXED = rf"\b{NAME}\s*(?:=\s*|\{{\s*)[1-8]\s*(?:[;,}})>]|$)"   # one of the numbers of cards that there are: 128 is something else
CONSTANT = re.compile(rf"\b(?:constexpr|const|enum)\b[^;(]*?{FIXED}")
TEMPLATE = re.compile(rf"\btemplate\s*<[^;{{]*?{FIXED}")
CHOSEN = re.compile(r"src/models/mistral5/engine_cards([1-4])\.cu$")
# file, text of the line: looked at, and not a number of cards that is fixed. One that is not found any more has to go
ALLOWED = [
    ("src/models/qfn/engine.h", "#ifndef QE_XCHG_RANKS"),
    ("src/models/qfn/engine.h", "#define QE_XCHG_RANKS"),
]
BUILDS = ["build.sh", "CMakeLists.txt", "src/models/*/build.sh", "src/models/*/CMakeLists.txt", "packaging/**/*.ps1", "packaging/**/*.env", "packaging/**/*.yaml", ".github/workflows/*.yml", "docker/**/*",
          "Dockerfile*", "tools/release/manifest.json", "tools/**/*.sh", "tools/**/*.json", "server/model_profile.py"]
BUILD = [
    (re.compile(rf"(?:-D|/D)\s*{WORD}=|COMPILE_DEFINITIONS[^\n]*\b{WORD}=|compile_definitions\([^\n]*\b(?!CARDS=){WORD}="), "a definition for a number of cards"),
    (re.compile(rf"\bset\s*\(\s*{WORD}\s+[\d$]", re.I), "a CMake variable for a number of cards"),
    (re.compile(r"(?:^|[\s\"'`;(])NG=[\"'$\d]"), "NG= : a build for a number of cards"),
    (re.compile(rf"\bfor\s+{NAME}\s+in\s+[\d$\"]"), "a build for every number of cards"),
    (re.compile(r"build_\w+?_(?:[1-8]\b(?!\d)|\$)|\bqmistral5_[1-8$]|QE_BUILD_M5_ONE"), "a build or a library for a number of cards"),
]
# file, text of the line, as ALLOWED
ALLOWED_BUILD = [
    ("CMakeLists.txt", "xchg_ranks_unit"),                          # a unit test of the arrays' bound, no engine
    ("tools/mistral5/cards_check.sh", "build_mistral5_$n"),         # the old builds that the one library is compared with
]
USED = set()


def in_source(text, name):
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        ok = [a for a in ALLOWED if name == a[0] and a[1] in line]
        USED.update(ok)
        if ok:
            continue
        code = re.sub(r"//.*", "", line)
        if re.search(r"\bM5_NG\b", line):
            out.append(f"{name}:{no}: M5_NG: the number of cards is Config::cards / Shape::ng")
        elif CONDITION.search(code):
            out.append(f"{name}:{no}: a preprocessor line on a number of cards: read it at the start")
        elif CONSTANT.search(code) or TEMPLATE.search(code):
            m = CHOSEN.search(name)
            if not m or not re.search(rf"\bconstexpr int NG = {m[1]};", code):
                out.append(f"{name}:{no}: a number of cards as a constant: read it at the start (a kernel that needs it as a constant: a template, or the pattern of src/models/mistral5/engine_cards.cuh)")
    return out


def in_build(text, name):
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        ok = [a for a in ALLOWED_BUILD if name == a[0] and a[1] in line]
        USED.update(ok)
        if ok or line.lstrip().startswith(("#", "//")):
            continue
        out += [f"{name}:{no}: {why}: {line.strip()[:100]}" for rx, why in BUILD if rx.search(line)]
    return out


def selftest():
    bad = ["#if M5_NG == 3\n", "#ifdef GLM_NGPU\n", "#define QE_CARDS 3\n", "constexpr int NG = 3;\n", "static constexpr int NGPU = 2, X = 1;\n", "enum { NCARDS = 4 };\n", "int a[M5_NG];\n", "#elif defined(X) && N_GPU > 2\n",
           "constexpr int NG{3};\n", "template <int NG = 3> void f();\n", "template <class T, int NG = 3>\n", "constexpr int NCARD = 3;\n", "constexpr int kCards = 3;\n", "static const int cards = 3;\n", "#define DSV4_NC 3\n",
           "inline constexpr int kNumGpus = 2;\n", "const int n_gpus = 4;\n"]
    good = ["constexpr int MAXCARDS = 4;\n", "int ng = 3;\n", "constexpr int NG = H / 128;\n", "#if defined(__CUDACC__)\n", "// NG = 3 once\n", "if constexpr (NG == 4) x();\n", "#define M5_XTAB_ON\n", "#define MAX_GPUS 8\n", "#ifndef MAX_RANKS\n", "constexpr int NG = 128;\n",
            "constexpr int kMaxRanks = 8;\n", "template <int NG> void f();\n", "for (int cards = 1; cards < n; cards++)\n", "struct A { int cards = 4; };\n", "const int cards = c.size();\n", "constexpr int XW_CARD = 7;\n"]
    bad_build = ["g++ -DM5_NG=2 a.cu", "nvcc -DNGPU=3 x", "NG=2 bash build.sh", "target_compile_definitions(q PRIVATE M5_NG=1)", "cp build_mistral5_2/x .", "qmistral5_4.dll", "-DQE_BUILD_M5_ONE=ON", "nvcc -DM5_NG=$NG x", "set(M5_NG 3)", "OUT=build_mistral5_$n bash build.sh", "for NG in 1 2 4; do"]
    good_build = ["bash src/models/mistral5/build.sh", "cp build_mistral5/libqmistral5.so .", "target_compile_definitions(u PRIVATE CARDS=2)", "# NG=2 once", "qmistral5.dll", "JOBS=4 bash build.sh", "for f in $DEV; do", "set(M5_DEVICE engine.cu)"]
    out = [f"selftest: not refused: {t!r}" for t in bad if not in_source(t, "x.h")] + [f"selftest: refused: {t!r}" for t in good if in_source(t, "x.h")]
    out += [f"selftest: not refused: {t!r}" for t in bad_build if not in_build(t, "x")] + [f"selftest: refused: {t!r}" for t in good_build if in_build(t, "x")]
    if in_source("constexpr int NG = 2;\n", "src/models/mistral5/engine_cards2.cu") or not in_source("constexpr int NG = 3;\n", "src/models/mistral5/engine_cards2.cu"):
        out.append("selftest: engine_cards<n>.cu")
    return out


def main():
    out, n = selftest(), 0
    sources = [f for d in ("src/models", "src/common") for f in sorted((ROOT / d).rglob("*")) if f.suffix in SUFFIX and "/tests/" not in str(f)]
    for f in sources:
        out += in_source(f.read_text(errors="replace"), str(f.relative_to(ROOT)))
    have = sorted(f.name for f in (ROOT / "src/models/mistral5").glob("*cards*.cu"))
    if have != [f"engine_cards{i}.cu" for i in (1, 2, 3, 4)]:
        out.append(f"src/models/mistral5: device code for 1 to 4 cards expected, found {have}")
    for g in BUILDS:
        for f in sorted(ROOT.glob(g)):
            if f.is_file() and not f.is_symlink():
                n += 1
                out += in_build(f.read_text(errors="replace"), str(f.relative_to(ROOT)))
    out += [f"ALLOWED: not there any more: {a}" for a in ALLOWED + ALLOWED_BUILD if a not in USED and (ROOT / a[0]).exists()]      # (a tool that does not ship is not there in the public copy)
    for p in out:
        print(p)
    print(f"cards_at_start_test: {len(sources)} source files, {n} build files, {len(out)} problems")
    return 1 if out or not sources or not n else 0


if __name__ == "__main__":
    sys.exit(main())
