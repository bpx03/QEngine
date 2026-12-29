#!/bin/bash
# Build ink_run (Inkling 2 Mini one-card engine) and libqinkling.so (the server's C API, server/qe_capi.h).
# No --use_fast_math (IEEE exp / tanh for the reference numerics). LIB=0: ink_run only.
set -e
# OUT: the output directory; a relative OUT is taken from the caller's directory (from the repository root,
# OUT=build_srv is the server's build_srv/libqinkling.so); default: build_inkling/ at the repository root
case "${OUT:-}" in
  "") ;;
  /*) ;;
  *) OUT="$PWD/$OUT" ;;
esac
cd "$(dirname "$0")"
OUT=${OUT:-../../../build_inkling}
mkdir -p "$OUT"
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
# reproducible builds: nvcc through cmake/nvcc_repro.sh (setarch -R + fixed temp names; QE_REPRO_CUDA=0: plain)
NVCC=nvcc   # the script has changed to src/models/inkling/ above; a tree without cmake/ (Docker stage) uses plain nvcc
[ -f ../../../cmake/nvcc_repro.sh ] && NVCC="sh ../../../cmake/nvcc_repro.sh nvcc"
NV=($NVCC -O3 -std=c++20 -arch=sm_86 -ccbin "$CXX" ${EXTRA:-})
# [dyn-slots-r4] the driver API (cuMem*: src/common/memory_vmm.h); the toolkit's stub libcuda lets a driverless build stage link
CUSTUB="-L$(dirname "$(command -v nvcc)")/../lib64/stubs"
. ../../common/build_steps.sh
if [ "${LIB:-1}" != 0 ]; then steps_begin 7 "Inkling-2-Mini (sm_86)"; else steps_begin 3 "Inkling-2-Mini, ink_run only"; fi
step engine.cu "${NV[@]}" -lineinfo -Xcompiler -O3 -c engine.cu -o "$OUT/ink.o"
step main.cpp "${NV[@]}" -c main.cpp -o "$OUT/ink_main.o"
steps_wait
step ink_run "${NV[@]}" "$OUT/ink.o" "$OUT/ink_main.o" -lcublas "$CUSTUB" -lcuda -o "$OUT/ink_run"
steps_wait
echo "built $OUT/ink_run"
# [f52_review L3] k_q8tc runs at __launch_bounds__(256, 4) = at most 64 registers: a spill (compiler update, INK_Q8PF = 3)
# would cost speed silently, so the build says so. [ink-1c8] review L2: the same for every k_q8w form (256, 2: <= 128
# registers; <2, 4> sits at 106) and k_dec8; the INK_Q8W=0 off-switch forms (k_g12tc I8 at S = 2) are only reported
if command -v cuobjdump > /dev/null; then
  ru=$(cuobjdump -res-usage "$OUT/ink.o" 2>/dev/null | grep -A1 -E "Function _ZN3ink(6k_q8tc|5k_q8w|6k_dec8|7k_g12tcILi3072E[^ ]*Lb1EEE)" \
       | grep -oE "Function [^:]*|REG:[0-9]* STACK:[0-9]* .*LOCAL:[0-9]*" | paste - - | sed 's/^Function //; s/ SHARED:[0-9]*//')
  while read -r fn res; do
    [ -z "$fn" ] && continue
    case $fn in *k_g12tc*) tag="note (INK_Q8W=0 off-switch form, speed only)";; *) tag=WARNING;; esac
    echo "$res" | grep -q "STACK:0 .*LOCAL:0" || echo "$tag: $fn spills: $res"
  done <<< "$ru"
  n=$(echo "$ru" | grep -cE "k_q8tc|k_q8w|k_dec8" || true)   # 0 found: grep exits 1 (split_proof recording)
  [ "$n" -ge 6 ] && echo "k_q8tc / k_q8w / k_dec8: $n kernels checked for spills" || echo "WARNING: spill check found $n of the 6 k_q8tc / k_q8w / k_dec8 kernels"
fi
if [ "${LIB:-1}" != 0 ]; then
  # [ink-srv-capi] the shared library: the engine again with -fPIC (same source and flags) + the C API
  step "engine.cu (library)" "${NV[@]}" -lineinfo -Xcompiler -O3,-fPIC -c engine.cu -o "$OUT/ink_pic.o"
  step capi.cpp "${NV[@]}" -Xcompiler -O3,-fPIC -c capi.cpp -o "$OUT/ink_capi.o"
  step capi_cache.cpp "${NV[@]}" -Xcompiler -O3,-fPIC -c capi_cache.cpp -o "$OUT/ink_capi_cache.o"
  steps_wait
  step libqinkling.so "${NV[@]}" -shared "$OUT/ink_pic.o" "$OUT/ink_capi.o" "$OUT/ink_capi_cache.o" -lcublas "$CUSTUB" -lcuda -o "$OUT/libqinkling.so"
  steps_wait
  echo "built $OUT/libqinkling.so"
fi
