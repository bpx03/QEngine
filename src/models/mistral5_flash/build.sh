#!/bin/bash
# Build the Mistral 5 Flash engine: build_mistral5_flash/libqm5flash.so + m5flash_run.
#
# Portable build overrides (QEngine generalization standard):
#   CU=/usr/local/cuda-13.1        custom CUDA toolkit root (uses $CU/bin/nvcc, $CU/include)
#   CXX=g++-15                     C++ / CUDA host compiler (GCC >= 13)
#   OUT=/path/to/build             output directory (default: ../../../build_mistral5_flash)
#   CUDA_ARCH="80;86;89;90"        CUDA SASS+PTX architectures (aliases: ARCHS, CUDA_ARCHS;
#                                  when unset, auto-detects host GPUs via nvidia-smi and always includes 86)
#   CPU_TUNE=generic               host -mtune target (alias: M5_CPU_TUNE; default: generic; never -march=native)
#
# Baseline x86-64 compilation: zero global -march=native or -march=x86-64-v3; all SIMD kernels in tier_lane.cpp use
# per-function __attribute__((target("avx2,fma,f16c"))) with runtime CPUID dispatch and exact scalar fallback.
# Zero -lcuda stub link dependency: CUDA VMM driver entry points resolve dynamically at runtime.
set -e
cd "$(dirname "$0")"
OUT=${OUT:-../../../build_mistral5_flash}
CPU_TUNE=${CPU_TUNE:-${M5_CPU_TUNE:-generic}}
CXX=${CXX:-$(command -v g++-15 || command -v g++ || command -v c++)}
if "$CXX" --version 2>/dev/null | grep -qiE 'g\+\+|gcc'; then
    GV=$("$CXX" -dumpversion | cut -d. -f1)
    [ "${GV:-0}" -ge 13 ] || { echo "build.sh: $CXX is GCC $GV; Mistral 5 Flash needs GCC >= 13"; exit 1; }
fi
if [ -n "${CU:-}" ]; then
    NVCC="$CU/bin/nvcc"
    CUDA_INC="$CU/include"
else
    NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
    CUDA_INC="$(dirname "$(dirname "$NVCC")")/include"
    [ -d "$CUDA_INC" ] || CUDA_INC=/usr/local/cuda/include
fi
[ -x "$NVCC" ] || { echo "build.sh: nvcc not found at $NVCC"; exit 1; }
NV_CMD="$NVCC"
[ -f ../../../cmake/nvcc_repro.sh ] && NV_CMD="sh ../../../cmake/nvcc_repro.sh $NVCC"
mkdir -p "$OUT"

REQ_ARCH="${CUDA_ARCH:-${ARCHS:-${CUDA_ARCHS:-}}}"
if [ -z "$REQ_ARCH" ]; then
    DET="$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true) | tr -d ' .' | grep -E '^[0-9]+$' || true)"
    REQ_ARCH="$(printf '86\n%s\n' "$DET" | grep -E '^[0-9]+$' | sort -nu | paste -sd ';' -)"
    [ -n "$REQ_ARCH" ] || REQ_ARCH="80;86;89;90"
else
    REQ_ARCH="$(echo "$REQ_ARCH" | tr ', ' ';;' | tr -s ';' | sed 's/^;//;s/;$//')"
fi

GENCODE=""
IFS=';' read -ra SMS <<< "$REQ_ARCH"
for sm in "${SMS[@]}"; do
    sm="${sm#sm_}"
    sm="${sm#compute_}"
    [ -n "$sm" ] || continue
    GENCODE="$GENCODE -gencode=arch=compute_${sm},code=[sm_${sm},compute_${sm}]"
done

HOST_FLAGS="-O3 -std=c++20 -fPIC -mtune=$CPU_TUNE"
NV="$NV_CMD -O3 -std=c++20 $GENCODE -lineinfo -ccbin $CXX -Xcompiler -O3,-fPIC,-mtune=$CPU_TUNE --expt-relaxed-constexpr"

$NV -c kernels.cu -o "$OUT/m5f_kernels.o" &
$NV -c engine.cu -o "$OUT/m5f_engine.o" &
$NV -c moe.cu -o "$OUT/m5f_moe.o" &
$NV -c format_w8.cu -o "$OUT/m5f_w8.o" &
$NV -c attention.cu -o "$OUT/m5f_attn.o" &
$CXX $HOST_FLAGS -c tier_lane.cpp -o "$OUT/m5f_lane.o" -I"$CUDA_INC" &
$CXX $HOST_FLAGS -c drafter.cpp -o "$OUT/m5f_drafter.o" -I"$CUDA_INC" &
$CXX $HOST_FLAGS -c ../../common/load_safetensors.cpp -o "$OUT/m5f_safetensors.o" -I"$CUDA_INC" &
for j in $(jobs -p); do wait $j || { echo "BUILD FAILED"; exit 1; }; done
$CXX $HOST_FLAGS -c capi.cpp -o "$OUT/m5f_capi.o" -I"$CUDA_INC"
$CXX $HOST_FLAGS -c main.cpp -o "$OUT/m5f_main.o" -I"$CUDA_INC"
OBJS=("$OUT/m5f_kernels.o" "$OUT/m5f_engine.o" "$OUT/m5f_moe.o" "$OUT/m5f_w8.o" "$OUT/m5f_attn.o" "$OUT/m5f_lane.o" "$OUT/m5f_drafter.o" "$OUT/m5f_safetensors.o")
$NV -shared -o "$OUT/libqm5flash.so.tmp.$$" "${OBJS[@]}" "$OUT/m5f_capi.o" -lcublas -lpthread
$NV -o "$OUT/m5flash_run.tmp.$$" "$OUT/m5f_main.o" "${OBJS[@]}" -lcublas -lpthread
mv -f "$OUT/libqm5flash.so.tmp.$$" "$OUT/libqm5flash.so"
mv -f "$OUT/m5flash_run.tmp.$$" "$OUT/m5flash_run"
echo "built $OUT/libqm5flash.so $OUT/m5flash_run (CUDA_ARCH=$REQ_ARCH CPU_TUNE=$CPU_TUNE)"
