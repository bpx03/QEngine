#!/bin/bash
# Build hy4_run and libqhy4.so (Hy4-flash N-GPU Tensor-Parallel W8A16 engine).
# Own flags: no --use_fast_math (reference numerics need IEEE exp / division).
# Uses incremental parallel -fPIC compilation so both targets link the same objects.
set -e
cd "$(dirname "$0")"
OUT=${OUT:-../../build_hy4}
mkdir -p "$OUT/pic"
CU=${CU:-/usr/local/cuda}
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
JOBS=${JOBS:-$(nproc)}
CUDA_ARCH=${CUDA_ARCH:-sm_86}
HY4_CPU_TUNE=${HY4_CPU_TUNE:-generic}

# Helper: compile src -> obj only if obj missing or any dep is newer
need_build() {
    local obj="$1"; shift
    [ ! -f "$obj" ] && return 0
    for dep in "$@"; do
        [ -f "$dep" ] && [ "$dep" -nt "$obj" ] && return 0
    done
    return 1
}

PIDS=()
run_job() {
    "$@" &
    PIDS+=($!)
    while [ "${#PIDS[@]}" -ge "$JOBS" ]; do
        wait -n
        local alive=()
        for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
        PIDS=("${alive[@]}")
    done
}

# Host C++ sources (hy4_cpu.cpp is compiled as portable baseline x86-64; AVX2/FMA/F16C kernels use
# function-level __attribute__((target("avx2,fma,f16c"))) with runtime CPUID dispatch)
need_build "$OUT/pic/safetensors.o" ../safetensors.cpp ../safetensors.h && \
    run_job $CXX -O3 -std=c++20 -fPIC -I$CU/include -c ../safetensors.cpp -o "$OUT/pic/safetensors.o"
need_build "$OUT/pic/hy4_stubs.o" hy4_stubs.cpp && \
    run_job $CXX -O3 -std=c++20 -fPIC -I$CU/include -c hy4_stubs.cpp -o "$OUT/pic/hy4_stubs.o"
need_build "$OUT/pic/hy4_capi.o" hy4_capi.cpp hy4.h hy4_disk.h && \
    run_job $CXX -O3 -std=c++20 -fPIC -I$CU/include -c hy4_capi.cpp -o "$OUT/pic/hy4_capi.o"
need_build "$OUT/pic/hy4_plan.o" hy4_plan.cpp hy4_plan.h hy4.h && \
    run_job $CXX -O3 -std=c++20 -fPIC -I$CU/include -c hy4_plan.cpp -o "$OUT/pic/hy4_plan.o"
need_build "$OUT/pic/hy4_cpu.o" hy4_cpu.cpp hy4_cpu.h && \
    run_job $CXX -O3 -std=c++20 -fPIC -mtune="$HY4_CPU_TUNE" -c hy4_cpu.cpp -o "$OUT/pic/hy4_cpu.o"
need_build "$OUT/pic/hy4_main.o" hy4_main.cpp hy4.h hy4_plan.h && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -ccbin $CXX -Xcompiler -fPIC -c hy4_main.cpp -o "$OUT/pic/hy4_main.o"

# CUDA sources
need_build "$OUT/pic/hy4_ar.o" hy4_ar.cu hy4_ar.cuh hy4_plan.h && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -lineinfo -ccbin $CXX -Xcompiler -O3,-fPIC -c hy4_ar.cu -o "$OUT/pic/hy4_ar.o"
need_build "$OUT/pic/hy4_tp.o" hy4_tp.cu hy4.h hy4_kernels.cuh hy4_groups.h hy4_plan.h hy4_ar.cuh hy4_cpu.h hy4_sample.h && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -lineinfo -ccbin $CXX -Xcompiler -O3,-fPIC -c hy4_tp.cu -o "$OUT/pic/hy4_tp.o"
need_build "$OUT/pic/hy4_sample.o" hy4_sample.cu hy4_sample.h && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -ccbin $CXX -Xcompiler -fPIC -c hy4_sample.cu -o "$OUT/pic/hy4_sample.o"
need_build "$OUT/pic/hy4_groups.o" hy4_groups.cu hy4_groups.h hy4.h && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -lineinfo -ccbin $CXX -Xcompiler -O3,-fPIC -c hy4_groups.cu -o "$OUT/pic/hy4_groups.o"
need_build "$OUT/pic/sample.o" ../kernels/sample.cu && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -ccbin $CXX -Xcompiler -fPIC -c ../kernels/sample.cu -o "$OUT/pic/sample.o"
need_build "$OUT/pic/gemv.o" ../kernels/gemv.cu ../kernels/gemv.cuh ../kernels/gemv_h16.cuh && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -ccbin $CXX -Xcompiler -fPIC -c ../kernels/gemv.cu -o "$OUT/pic/gemv.o"
need_build "$OUT/pic/gemm.o" ../kernels/gemm.cu ../kernels/gemv.cuh && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" --expt-relaxed-constexpr -diag-suppress 549 -ccbin $CXX -Xcompiler -fPIC -c ../kernels/gemm.cu -o "$OUT/pic/gemm.o"
need_build "$OUT/pic/skinny.o" ../kernels/skinny.cu && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -ccbin $CXX -Xcompiler -fPIC -c ../kernels/skinny.cu -o "$OUT/pic/skinny.o"
need_build "$OUT/pic/gemv_x.o" ../kernels/gemv_x.cu && \
    run_job nvcc -O3 -std=c++20 -arch="$CUDA_ARCH" -ccbin $CXX -Xcompiler -fPIC -c ../kernels/gemv_x.cu -o "$OUT/pic/gemv_x.o"

# Wait for all parallel compile jobs and propagate failure
FAIL=0
for p in "${PIDS[@]}"; do
    wait "$p" || FAIL=1
done
[ "$FAIL" -eq 0 ] || exit 1

nvcc -arch="$CUDA_ARCH" -ccbin $CXX \
    "$OUT/pic/hy4_tp.o" "$OUT/pic/hy4_plan.o" "$OUT/pic/hy4_ar.o" "$OUT/pic/hy4_cpu.o" \
    "$OUT/pic/hy4_main.o" "$OUT/pic/safetensors.o" "$OUT/pic/hy4_sample.o" \
    "$OUT/pic/sample.o" "$OUT/pic/hy4_stubs.o" "$OUT/pic/hy4_groups.o" \
    "$OUT/pic/gemv.o" "$OUT/pic/gemm.o" "$OUT/pic/skinny.o" "$OUT/pic/gemv_x.o" \
    -lcublas -lcublasLt -lpthread -o "$OUT/hy4_run"
echo "built $OUT/hy4_run"

if [ -n "${LIB:-1}" ]; then
    nvcc -shared -arch="$CUDA_ARCH" -ccbin $CXX \
        "$OUT/pic/hy4_tp.o" "$OUT/pic/hy4_plan.o" "$OUT/pic/hy4_ar.o" "$OUT/pic/hy4_cpu.o" \
        "$OUT/pic/hy4_capi.o" "$OUT/pic/safetensors.o" "$OUT/pic/hy4_sample.o" \
        "$OUT/pic/sample.o" "$OUT/pic/hy4_stubs.o" "$OUT/pic/hy4_groups.o" \
        "$OUT/pic/gemv.o" "$OUT/pic/gemm.o" "$OUT/pic/skinny.o" "$OUT/pic/gemv_x.o" \
        -lcublas -lcublasLt -lpthread -o "$OUT/libqhy4.so"
    echo "built $OUT/libqhy4.so"
fi
