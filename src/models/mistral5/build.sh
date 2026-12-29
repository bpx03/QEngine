#!/bin/bash
# Build m5_run and the library of the server (libqmistral5.so), for 1 to 4 cards alike: the start takes as many as it is given. And m5_run_prof with PROF=1 (per-block timestamps for --profile; slower).
# No --use_fast_math (IEEE exp / division as in the reference), no -march.
# engine.cu is the host code and the kernels that do not depend on the number of cards; engine_cards1.cu .. engine_cards4.cu are the others, a number of cards each (engine_cards.cuh), side by side: about as long as one of them
# alone, 9 GB of RAM at the most; with less than 12 GB free one after the other.
set -e
cd "$(dirname "$0")"
OUT=${OUT:-../../../build_mistral5}
mkdir -p "$OUT"
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
NVCC=nvcc   # reproducible builds through cmake/nvcc_repro.sh; a tree without cmake/ uses plain nvcc
[ -f ../../../cmake/nvcc_repro.sh ] && NVCC="sh ../../../cmake/nvcc_repro.sh nvcc"
# ARCHS="86;89;120": the cards to build for (RTX 3000; 4000; 5000), as CMAKE_CUDA_ARCHITECTURES of the other engines. Unset: the GPUs of this machine, always with 86
if [ -z "${ARCHS:-}" ]; then ARCHS="$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true) | tr -d ' .' | grep -E '^[0-9]+$' || true)"; ARCHS="86 $ARCHS"; fi
AR=""
for a in $(echo "$ARCHS" | tr ';,' '  ' | tr -s ' \n' '\n' | sort -nu); do AR="$AR -gencode arch=compute_$a,code=[sm_$a,compute_$a]"; done
echo "code for:$AR"
NV=($NVCC -O3 -std=c++20 $AR -ccbin "$CXX" ${EXTRA:-})
. ../../common/build_steps.sh
P=${PROF:-0}
steps_begin $((16 + 6 * P)) "Mistral 5 Nano"
FREE=$(awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo 2> /dev/null || echo 99)
device() { step "$1.cu$3" "${NV[@]}" $2 -lineinfo -Xcompiler -O2,-fPIC -c $1.cu -o "$OUT/m5_$1$4.o"; if [ "${FREE:-99}" -lt 12 ]; then steps_wait; fi; }
step load_safetensors.cpp "$CXX" -O2 -std=c++20 -c ../../common/load_safetensors.cpp -o "$OUT/m5_safetensors.o"
step main.cpp "$CXX" -O2 -std=c++20 -c main.cpp -o "$OUT/m5_main.o"
step "load_safetensors.cpp (library)" "$CXX" -O2 -std=c++20 -fPIC -c ../../common/load_safetensors.cpp -o "$OUT/m5_safetensors_pic.o"
for f in capi capi_srv capi_cache; do step $f.cpp "$CXX" -O2 -std=c++20 -fPIC -c $f.cpp -o "$OUT/m5_$f.o"; done
# the CPU lane for experts of a prompt in host RAM: scalar, AVX2 and AVX-512 forms in one object (target pragmas, chosen at the start by the CPU); no fused multiply-adds but the written ones
step moe_lane.cpp "$CXX" -O2 -std=c++20 -ffp-contract=off -fPIC -c moe_lane.cpp -o "$OUT/m5_moe_lane.o"
step moe_lane_step.cpp "$CXX" -O2 -std=c++20 -ffp-contract=off -fPIC -c moe_lane_step.cpp -o "$OUT/m5_moe_lane_step.o"   # the lane of a step: a whole use of an expert as the card stores it
step exchange_comm.cu "${NV[@]}" -Xcompiler -O2,-fPIC -w -c exchange_comm.cu -o "$OUT/m5_comm.o"   # the shared start-up choice of P2P or host memory
DEV="engine_cards3 engine_cards2 engine_cards1 engine_cards4 engine"   # the slowest first
for f in $DEV; do device $f "" "" ""; done
if [ "$P" = 1 ]; then steps_wait; for f in $DEV; do device $f -DM5_PROF " (m5_run_prof)" _prof; done; fi
steps_wait
objs() { OBJS=(); for f in $DEV; do OBJS+=("$OUT/m5_$f$1.o"); done; OBJS+=("$OUT/m5_comm.o" "$OUT/m5_moe_lane.o" "$OUT/m5_moe_lane_step.o"); }
link() { objs "$2"; step "$1" "${NV[@]}" "${OBJS[@]}" "$OUT/m5_main.o" "$OUT/m5_safetensors.o" -lpthread -lcuda -ldl -o "$OUT/$1"; }
link m5_run ""
if [ "$P" = 1 ]; then link m5_run_prof _prof; fi
objs ""
step libqmistral5.so "${NV[@]}" -shared "${OBJS[@]}" "$OUT"/m5_capi*.o "$OUT/m5_safetensors_pic.o" -lpthread -lcuda -ldl -o "$OUT/libqmistral5.so"
steps_wait
echo "built $OUT/m5_run, $OUT/libqmistral5.so"
