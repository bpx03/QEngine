#!/bin/bash
# Build hy4_run and libqhy4.so through CMake (targets hy4_run, qhy4; flags live in
# src/models/hy4/CMakeLists.txt) into OUT (default <repo>/build_hy4, where the server looks).
set -e
cd "$(dirname "$0")"
ROOT=$(cd ../../.. && pwd)
OUT=${OUT:-$ROOT/build_hy4}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
GV=$($CXX -dumpversion | cut -d. -f1)
[ "${GV:-0}" -ge 13 ] || { echo "build.sh: $CXX is GCC $GV; Hy4 needs GCC >= 13"; exit 1; }
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
GEN=""
command -v ninja > /dev/null && GEN="-G Ninja"
cmake -S "$ROOT" -B "$OUT" $GEN -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" \
      -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$OUT" --target hy4_run qhy4
[ -x "$OUT/hy4_run" ] && [ -f "$OUT/libqhy4.so" ] || { echo "build.sh: $OUT/hy4_run or libqhy4.so missing"; exit 1; }
echo "built $OUT/hy4_run $OUT/libqhy4.so"
