#!/bin/bash
# Build hy4_run and libqhy4.so (Hy4-flash N-GPU Tensor-Parallel W8A16 engine).
# Own flags: no --use_fast_math (reference numerics need IEEE exp / division).
set -e
cd "$(dirname "$0")"
OUT=${OUT:-../../build_hy4}
mkdir -p "$OUT"
CU=/usr/local/cuda
CXX=${CXX:-$(command -v g++-15 || command -v g++)}

$CXX -O3 -std=c++20 -I$CU/include -c ../safetensors.cpp -o "$OUT/safetensors.o"
$CXX -O3 -std=c++20 -I$CU/include -c hy4_stubs.cpp -o "$OUT/hy4_stubs.o"
$CXX -O3 -std=c++20 -I$CU/include -c hy4_plan.cpp -o "$OUT/hy4_plan.o"
$CXX -O3 -std=c++20 -mavx2 -mfma -mf16c -c hy4_cpu.cpp -o "$OUT/hy4_cpu.o"
nvcc -O3 -std=c++20 -arch=sm_86 -lineinfo -ccbin $CXX -Xcompiler -O3 -c hy4_ar.cu -o "$OUT/hy4_ar.o"
nvcc -O3 -std=c++20 -arch=sm_86 -lineinfo -ccbin $CXX -Xcompiler -O3 -c hy4_tp.cu -o "$OUT/hy4_tp.o"

nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -c hy4_main.cpp -o "$OUT/hy4_main.o"
nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -c hy4_sample.cu -o "$OUT/hy4_sample.o"
nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -c ../kernels/sample.cu -o "$OUT/sample.o"
nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -c ../kernels/gemv.cu -o "$OUT/gemv.o"
nvcc -O3 -std=c++20 -arch=sm_86 --expt-relaxed-constexpr -diag-suppress 549 -ccbin $CXX -c ../kernels/gemm.cu -o "$OUT/gemm.o"
nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -c ../kernels/skinny.cu -o "$OUT/skinny.o"
nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -c ../kernels/gemv_x.cu -o "$OUT/gemv_x.o"
nvcc -O3 -std=c++20 -arch=sm_86 -lineinfo -ccbin $CXX -Xcompiler -O3 -c hy4_groups.cu -o "$OUT/hy4_groups.o"
nvcc -arch=sm_86 -ccbin $CXX \
    "$OUT/hy4_tp.o" "$OUT/hy4_plan.o" "$OUT/hy4_ar.o" "$OUT/hy4_cpu.o" \
    "$OUT/hy4_main.o" "$OUT/safetensors.o" "$OUT/hy4_sample.o" \
    "$OUT/sample.o" "$OUT/hy4_stubs.o" "$OUT/hy4_groups.o" \
    "$OUT/gemv.o" "$OUT/gemm.o" "$OUT/skinny.o" "$OUT/gemv_x.o" \
    -lcublas -lcublasLt -lpthread -o "$OUT/hy4_run"
echo "built $OUT/hy4_run"

# Server shared library (position-independent objects + C API)
if [ -n "${LIB:-1}" ]; then
    mkdir -p "$OUT/pic"
    $CXX -O3 -std=c++20 -fPIC -I$CU/include -c ../safetensors.cpp -o "$OUT/pic/safetensors.o"
    $CXX -O3 -std=c++20 -fPIC -I$CU/include -c hy4_stubs.cpp -o "$OUT/pic/hy4_stubs.o"
    $CXX -O3 -std=c++20 -fPIC -I$CU/include -c hy4_capi.cpp -o "$OUT/pic/hy4_capi.o"
    $CXX -O3 -std=c++20 -fPIC -I$CU/include -c hy4_plan.cpp -o "$OUT/pic/hy4_plan.o"
    $CXX -O3 -std=c++20 -fPIC -mavx2 -mfma -mf16c -c hy4_cpu.cpp -o "$OUT/pic/hy4_cpu.o"
    nvcc -O3 -std=c++20 -arch=sm_86 -lineinfo -ccbin $CXX -Xcompiler -O3,-fPIC -c hy4_ar.cu -o "$OUT/pic/hy4_ar.o"
    nvcc -O3 -std=c++20 -arch=sm_86 -lineinfo -ccbin $CXX -Xcompiler -O3,-fPIC -c hy4_tp.cu -o "$OUT/pic/hy4_tp.o"
    nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -Xcompiler -fPIC -c hy4_sample.cu -o "$OUT/pic/hy4_sample.o"
    nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -Xcompiler -fPIC -c ../kernels/sample.cu -o "$OUT/pic/sample.o"
    nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -Xcompiler -fPIC -c ../kernels/gemv.cu -o "$OUT/pic/gemv.o"
    nvcc -O3 -std=c++20 -arch=sm_86 --expt-relaxed-constexpr -diag-suppress 549 -ccbin $CXX -Xcompiler -fPIC -c ../kernels/gemm.cu -o "$OUT/pic/gemm.o"
    nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -Xcompiler -fPIC -c ../kernels/skinny.cu -o "$OUT/pic/skinny.o"
    nvcc -O3 -std=c++20 -arch=sm_86 -ccbin $CXX -Xcompiler -fPIC -c ../kernels/gemv_x.cu -o "$OUT/pic/gemv_x.o"
    nvcc -O3 -std=c++20 -arch=sm_86 -lineinfo -ccbin $CXX -Xcompiler -O3,-fPIC -c hy4_groups.cu -o "$OUT/pic/hy4_groups.o"
    nvcc -shared -arch=sm_86 -ccbin $CXX \
        "$OUT/pic/hy4_tp.o" "$OUT/pic/hy4_plan.o" "$OUT/pic/hy4_ar.o" "$OUT/pic/hy4_cpu.o" \
        "$OUT/pic/hy4_capi.o" "$OUT/pic/safetensors.o" "$OUT/pic/hy4_sample.o" \
        "$OUT/pic/sample.o" "$OUT/pic/hy4_stubs.o" "$OUT/pic/hy4_groups.o" \
        "$OUT/pic/gemv.o" "$OUT/pic/gemm.o" "$OUT/pic/skinny.o" "$OUT/pic/gemv_x.o" \
        -lcublas -lcublasLt -lpthread -o "$OUT/libqhy4.so"
    echo "built $OUT/libqhy4.so"
fi
