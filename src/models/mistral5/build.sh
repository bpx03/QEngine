#!/bin/bash
# Build m5_run and the library of the server (libqmistral5.so), and m5_run_prof with PROF=1 (per-block timestamps for --profile; slower). No --use_fast_math (IEEE exp /
# division as in the reference), no -march.
set -e
cd "$(dirname "$0")"
# NG=1, NG=2, NG=4: the builds for one, two and four cards (-DM5_NG, kv_split.h, state_split.h) into build_mistral5_1, _2 and _4; separate libraries, the 3-card code is not touched
NGC=${NG:-3}
case "$NGC" in
    3) DEF=""; SUF="" ;;
    1|2|4) DEF="-DM5_NG=$NGC"; SUF="_$NGC" ;;
    *) echo "NG must be 1, 2, 3 or 4"; exit 2 ;;
esac
OUT=${OUT:-../../../build_mistral5$SUF}
mkdir -p "$OUT"
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
NVCC=nvcc   # reproducible builds through cmake/nvcc_repro.sh; a tree without cmake/ uses plain nvcc
[ -f ../../../cmake/nvcc_repro.sh ] && NVCC="sh ../../../cmake/nvcc_repro.sh nvcc"
# ARCHS="86;89;120": the cards to build for (RTX 3000; 4000; 5000), as CMAKE_CUDA_ARCHITECTURES of the other engines. Unset: the GPUs of this machine, always with 86
if [ -z "${ARCHS:-}" ]; then ARCHS="$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true) | tr -d ' .' | grep -E '^[0-9]+$' || true)"; ARCHS="86 $ARCHS"; fi
AR=""
for a in $(echo "$ARCHS" | tr ';,' '  ' | tr -s ' \n' '\n' | sort -nu); do AR="$AR -gencode arch=compute_$a,code=[sm_$a,compute_$a]"; done
echo "code for:$AR"
NV="$NVCC -O3 -std=c++20 $AR -ccbin $CXX $DEF ${EXTRA:-}"
$CXX -O2 -std=c++20 -c ../../common/load_safetensors.cpp -o "$OUT/m5_safetensors.o"
$CXX -O2 -std=c++20 $DEF -c main.cpp -o "$OUT/m5_main.o"
$CXX -O2 -std=c++20 -fPIC -c ../../common/load_safetensors.cpp -o "$OUT/m5_safetensors_pic.o"
for f in capi capi_srv capi_cache; do $CXX -O2 -std=c++20 $DEF -fPIC -c $f.cpp -o "$OUT/m5_$f.o"; done
# the CPU lane for experts of a prompt in host RAM: scalar, AVX2 and AVX-512 forms in one object (target pragmas, chosen at the start by the CPU); no fused multiply-adds but the written ones
$CXX -O2 -std=c++20 -ffp-contract=off $DEF -fPIC -c moe_lane.cpp -o "$OUT/m5_moe_lane.o"
$CXX -O2 -std=c++20 -ffp-contract=off $DEF -fPIC -c moe_lane_step.cpp -o "$OUT/m5_moe_lane_step.o"   # the lane of a step: a whole use of an expert as the card stores it
$NV -Xcompiler -O2,-fPIC -w -c exchange_comm.cu -o "$OUT/m5_comm.o"   # the shared start-up choice of P2P or host memory
one() {   # one TARGET DEFINES
    $NV $2 -lineinfo -Xcompiler -O2,-fPIC -c engine.cu -o "$OUT/$1.o"
    $NV "$OUT/$1.o" "$OUT/m5_comm.o" "$OUT/m5_main.o" "$OUT/m5_safetensors.o" "$OUT/m5_moe_lane.o" "$OUT/m5_moe_lane_step.o" -lpthread -lcuda -ldl -o "$OUT/$1"
    echo "built $OUT/$1"
    [ "$1" = m5_run ] || return 0
    $NV -shared "$OUT/$1.o" "$OUT/m5_comm.o" "$OUT"/m5_capi*.o "$OUT/m5_safetensors_pic.o" "$OUT/m5_moe_lane.o" "$OUT/m5_moe_lane_step.o" -lpthread -lcuda -ldl -o "$OUT/libqmistral5.so"
    echo "built $OUT/libqmistral5.so"
}
one m5_run "" &
P1=$!
if [ "${PROF:-0}" = 1 ]; then one m5_run_prof -DM5_PROF & P2=$!; wait $P2; fi
wait $P1
