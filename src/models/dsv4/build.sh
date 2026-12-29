#!/bin/bash
# Build dsv4_run and libqdsv4.so through CMake (targets dsv4_run, qdsv4; the flags live in
# src/models/dsv4/CMakeLists.txt) into OUT (default <repo>/build_dsv4, where the server looks; a
# relative OUT is taken from src/models/dsv4/, as before). CPU only.
# CXX: the host compiler (default: the first g++-15 on PATH, else g++; GCC >= 13 for the CPU lane). nvcc: the first
# on PATH. QE_REPRO_CUDA=0: plain nvcc (cmake/nvcc_repro.sh reads it). The library is always built (the former LIB=
# never skipped it); CU= is gone (CMake finds the toolkit from nvcc). `cmake --build <dir> --target dsv4_run qdsv4` in
# another build dir uses that dir's compiler (the top level picks /usr/bin/g++-15), which can differ from this one.
set -e
cd "$(dirname "$0")"
ROOT=$(cd ../../.. && pwd)
OUT=${OUT:-$ROOT/build_dsv4}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
GV=$("$CXX" -dumpversion | cut -d. -f1)
[ "${GV:-0}" -ge 13 ] || { echo "build.sh: $CXX is GCC $GV; the DSV4 CPU kernels need GCC >= 13"; exit 1; }
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
GEN=""
command -v ninja > /dev/null && GEN="-G Ninja"
cmake -S "$ROOT" -B "$OUT" $GEN -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" \
      -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$OUT" --target dsv4_run qdsv4
[ -x "$OUT/dsv4_run" ] && [ -f "$OUT/libqdsv4.so" ] || { echo "build.sh: $OUT/dsv4_run or libqdsv4.so missing"; exit 1; }
echo "built $OUT/dsv4_run $OUT/libqdsv4.so"
