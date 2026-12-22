#!/bin/bash
# Build hy4_run and libqhy4.so through CMake (targets hy4_run, qhy4; flags live in
# src/models/hy4/CMakeLists.txt) into OUT (default <repo>/build_hy4, where the server looks).
#
# Portable build overrides:
#   CU=/usr/local/cuda-12.8       custom CUDA toolkit root (uses $CU/bin/nvcc)
#   CXX=g++-15                    C++ / CUDA host compiler (GCC >= 13)
#   OUT=/path/to/build_hy4        output directory
#   CUDA_ARCH="80;86;89;90"       CUDA SASS+PTX architectures (alias: ARCHS; default: host GPUs + 86)
#   CPU_TUNE=generic              host -mtune target (default: generic; never -march=native)
set -e
cd "$(dirname "$0")"
ROOT=$(cd ../../.. && pwd)
OUT=${OUT:-$ROOT/build_hy4}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
GV=$($CXX -dumpversion | cut -d. -f1)
[ "${GV:-0}" -ge 13 ] || { echo "build.sh: $CXX is GCC $GV; Hy4 needs GCC >= 13"; exit 1; }
if [ -n "${CU:-}" ]; then
  NVCC="$CU/bin/nvcc"
else
  NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
fi
[ -x "$NVCC" ] || { echo "build.sh: nvcc not found at $NVCC"; exit 1; }
REQ_ARCH="${CUDA_ARCH:-${ARCHS:-}}"
if [ -z "$REQ_ARCH" ]; then
  DET="$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true) | tr -d ' .' | grep -E '^[0-9]+$' || true)"
  REQ_ARCH="$(printf '86\n%s\n' "$DET" | grep -E '^[0-9]+$' | sort -nu | paste -sd ';' -)"
else
  REQ_ARCH="$(echo "$REQ_ARCH" | tr ', ' ';;' | tr -s ';' | sed 's/^;//;s/;$//')"
fi
CPU_TUNE="${CPU_TUNE:-generic}"
GEN=""
command -v ninja > /dev/null && GEN="-G Ninja"
cmake -S "$ROOT" -B "$OUT" $GEN -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" \
      -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_COMPILER="$NVCC" \
      -DCMAKE_CUDA_ARCHITECTURES="$REQ_ARCH" -DHY4_CUDA_ARCH="$REQ_ARCH" -DHY4_CPU_TUNE="$CPU_TUNE"
cmake --build "$OUT" --target hy4_run qhy4
[ -x "$OUT/hy4_run" ] && [ -f "$OUT/libqhy4.so" ] || { echo "build.sh: $OUT/hy4_run or libqhy4.so missing"; exit 1; }
echo "built $OUT/hy4_run $OUT/libqhy4.so (CUDA_ARCH=$REQ_ARCH CPU_TUNE=$CPU_TUNE)"
