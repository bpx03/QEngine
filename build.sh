#!/bin/bash
# Build the engine of one or more models, from any folder: ./build.sh glimmer   (without a name it asks; without a terminal it lists them)
# --for 3000,4000,5000: the cards to build for, default: those of this computer and RTX 3000. The same as ARCHS="86;89;120".
# CXX: the host compiler, default: the newest one that nvcc accepts.
set -e
cd "$(dirname "$0")"
ALL="qwen4 qwen3.8-27b flash-next glimmer mistral5 inkling gpt-oss glm deepseek"
usage() {
    cat <<'U'
usage: ./build.sh                       asks what to build
       ./build.sh MODEL [MODEL ...]     one or more models
       ./build.sh all                   every model of this list, one after the other
       --for 3000,4000,5000             code for these cards (default: the ones in this computer and RTX 3000)

  qwen4         Qwen4-35B-A3B
  qwen3.8-27b   Qwen3.8-27B
  flash-next    Qwen3.8-Flash-Next
  glimmer       Muse Glimmer 1.5
  mistral5      Mistral 5 Nano (one build for 1 to 4 cards)
  inkling       Inkling-2-Mini (RTX 3000 only)
  gpt-oss       gpt-oss-120B (RTX 3000; RTX 4000 untested)
  glm           GLM-5.3-Flash
  deepseek      DeepSeek-V4.1-Flash

For example, for an RTX 5000 card alone: ./build.sh glimmer --for 5000
U
}
if [ $# = 0 ] && [ -t 0 ] && [ -t 1 ] && [ -f tools/setup/wizard.py ]; then   # the questions; they call this script again, with names
    for p in .venv/bin/python python3 python3.12 python3.13 python3.11; do
        command -v $p > /dev/null && $p -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2> /dev/null && exec $p -m tools.setup.wizard --build
    done
fi
[ $# -gt 0 ] || { usage; exit 2; }
WANT=(); FOR=""; NEXT=""
for a in "$@"; do
    if [ -n "$NEXT" ]; then FOR=$a; NEXT=""; continue; fi
    case "$a" in --for) NEXT=1; continue ;; --for=*) FOR=${a#--for=}; continue ;; esac
    case "$(echo "$a" | tr '[:upper:]' '[:lower:]')" in
        -h|--help|help) usage; exit 0 ;;
        all) WANT+=($ALL) ;;
        qwen4|qwen4-35b*) WANT+=(qwen4) ;;
        qwen3.8-27b*|27b) WANT+=(qwen3.8-27b) ;;
        flash-next|qwen3.8-flash-next*) WANT+=(flash-next) ;;
        glimmer|muse*) WANT+=(glimmer) ;;
        mistral5|mistral*) WANT+=(mistral5) ;;
        inkling*) WANT+=(inkling) ;;
        gpt-oss*|gptoss) WANT+=(gpt-oss) ;;
        glm*) WANT+=(glm) ;;
        deepseek*|dsv4) WANT+=(deepseek) ;;
        *) echo "build.sh: no model named \"$a\"" >&2; echo >&2; usage >&2; exit 2 ;;
    esac
done
[ -z "$NEXT" ] || { echo "build.sh: --for needs the cards, for example --for 3000,5000" >&2; exit 2; }
[ ${#WANT[@]} -gt 0 ] || { echo "build.sh: which model? For example: ./build.sh glimmer${FOR:+ --for $FOR}" >&2; echo >&2; usage >&2; exit 2; }
WANT=($(printf '%s\n' "${WANT[@]}" | awk '!seen[$0]++'))
if [ -n "$FOR" ]; then
    ARCHS=""
    for s in $(echo "$FOR" | tr ',;+' '   '); do
        case $s in 3000|86) n=86 ;; 4000|89) n=89 ;; 5000|120) n=120 ;; *) echo "build.sh: --for $FOR: the cards are 3000, 4000 and 5000, for example --for 3000,5000" >&2; exit 2 ;; esac
        case ";$ARCHS;" in *";$n;"*) ;; *) ARCHS="$ARCHS${ARCHS:+;}$n" ;; esac
    done
    export ARCHS
fi

# tools that are not on PATH (the toolkit of ./start.sh in ~/.local/share/qengine, cmake and ninja in .venv), and a toolkit that this system cannot use
if [ -z "${QE_BUILD_ENV:-}" ] && [ -f tools/setup/built.py ]; then
    for p in .venv/bin/python python3; do
        command -v $p > /dev/null && $p -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2> /dev/null || continue
        rc=0; found=$($p -m tools.setup.built --env) || rc=$?
        [ $rc != 3 ] || exit 1
        [ $rc != 0 ] || eval "$found"
        break
    done
fi
# what is missing is said now, not after minutes
command -v nvcc > /dev/null || { [ -x /usr/local/cuda/bin/nvcc ] && export PATH="/usr/local/cuda/bin:$PATH"; } || {
    echo "build.sh: nvcc not found. ./start.sh installs the CUDA Toolkit 13.1 into your home folder; or install it yourself (https://developer.nvidia.com/cuda-downloads) and put its bin folder on PATH" >&2; exit 1; }
need_cmake() { command -v cmake > /dev/null || { echo "build.sh: cmake not found (3.24 or newer is needed: ./start.sh installs it into .venv; or sudo apt update && sudo apt install cmake ninja-build)" >&2; exit 1; }; }
for m in "${WANT[@]}"; do case $m in qwen*|flash-next|glm|deepseek) need_cmake ;; esac; done
if [ -z "${CXX:-}" ]; then
    for c in g++-15 g++ g++-14 g++-13; do
        command -v $c > /dev/null || continue
        [ "$($c -dumpversion | cut -d. -f1)" -le 15 ] && { CXX=$(command -v $c); break; }
    done
    [ -n "${CXX:-}" ] || { echo "build.sh: no g++ that nvcc accepts (13 to 15). Install one (sudo apt update && sudo apt install g++-14) or name it: CXX=g++-14 ./build.sh $*" >&2; exit 1; }
fi
export CXX

T0=$SECONDS; CONFIGURED=0; DONE=(); CHILD=""
stop() { if [ -n "$CHILD" ]; then kill -TERM -- "-$CHILD" 2> /dev/null || true; wait "$CHILD" 2> /dev/null || true; fi; exit "$1"; }
trap 'stop 130' INT; trap 'stop 143' TERM; trap 'stop 129' HUP
run() { local rc=0; set -m; "$@" < /dev/null & CHILD=$!; set +m; wait "$CHILD" || rc=$?; CHILD=""; return $rc; }   # a process group, so that who ends this script ends the compilers with it
with_cmake() {   # TARGET...
    if [ $CONFIGURED = 0 ]; then
        GEN=(); [ -f build/CMakeCache.txt ] || { command -v ninja > /dev/null && GEN=(-G Ninja); }
        [ -f build/CMakeCache.txt ] || GEN+=("-DCMAKE_CXX_COMPILER=$CXX" "-DCMAKE_CUDA_HOST_COMPILER=$CXX")   # (another compiler later would start the folder afresh)
        run cmake -S . -B build "${GEN[@]}" ${ARCHS:+"-DCMAKE_CUDA_ARCHITECTURES=${ARCHS// /;}"}
        CONFIGURED=1
    fi
    run cmake --build build --parallel --target "$@"
}
for m in "${WANT[@]}"; do
    echo; k=$((${k:-0} + 1)); echo "== $m ($k of ${#WANT[@]})"
    case $m in
        qwen4)       with_cmake qflash_q35;  LIB=build/libqflash_q35.so ;;
        qwen3.8-27b) with_cmake qengine;     LIB=build/libqengine.so ;;
        flash-next)  with_cmake qflash;      LIB=build/libqflash.so ;;
        glm)         with_cmake qglm;        LIB=build/libqglm.so ;;
        deepseek)    OUT="$PWD/build_dsv4" run bash src/models/dsv4/build.sh;     LIB=build_dsv4/libqdsv4.so ;;
        gpt-oss)     OUT="$PWD/build_gptoss" run bash src/models/gptoss/build.sh; LIB=build_gptoss/libqgptoss.so ;;
        inkling)     OUT="$PWD/build_srv" run bash src/models/inkling/build.sh;   LIB=build_srv/libqinkling.so ;;
        glimmer)     OUT="$PWD/build_glimmer" run bash src/models/glimmer/build.sh; LIB=build_glimmer/libqglimmer.so ;;
        mistral5)    OUT="$PWD/build_mistral5" run bash src/models/mistral5/build.sh; LIB=build_mistral5/libqmistral5.so ;;
    esac
    [ -f "$LIB" ] || { echo "build.sh: $LIB is missing after the build" >&2; exit 1; }
    DONE+=("$LIB")
done
echo; echo "Built in $(((SECONDS - T0) / 60)) min $(((SECONDS - T0) % 60)) s:"; printf '  %s\n' "${DONE[@]}"
for a in $( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null || true) | tr -d ' .' | grep -E '^[0-9]+$' | sort -u || true); do
    [ -z "${ARCHS:-}" ] || echo "$ARCHS" | tr ';, ' '\n\n\n' | awk -v a="$a" '$1 != "" && $1 + 0 <= a + 0 { f = 1 } END { exit !f }' || echo "NOTE: this build has no code for a card in this computer: build it with --for $(case $a in 89) echo 4000 ;; 120) echo 5000 ;; *) echo 3000 ;; esac) to run it here"
done
[ -n "${QE_FROM_SETUP:-}" ] || echo "Start it with: $PWD/start.sh ${WANT[0]}      (or by hand: $PWD/server/run.sh --port 8080 --model <folder of the model>)"
