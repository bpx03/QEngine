#!/bin/bash
# Build gptoss_run and libqgptoss.so. No --use_fast_math (IEEE exp / division for the reference numerics), no -march.
set -e
cd "$(dirname "$0")"
OUT=${OUT:-../../../build_gptoss}
mkdir -p "$OUT/pic"
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
CU=${CU:-$(dirname "$(dirname "$(command -v nvcc)")")}   # CUDA headers for capi.cpp (gpu_diag.h, issue #83)
# reproducible builds: nvcc through cmake/nvcc_repro.sh (setarch -R + fixed temp names; QE_REPRO_CUDA=0: plain)
NVCC=nvcc   # the script has changed to src/models/gptoss/ above; a tree without cmake/ (Docker stage) uses plain nvcc
[ -f ../../../cmake/nvcc_repro.sh ] && NVCC="sh ../../../cmake/nvcc_repro.sh nvcc"
NV=($NVCC -O3 -std=c++20 -arch=sm_86 -ccbin "$CXX" ${EXTRA:-})   # EXTRA: experiment defines (e.g. -DGPTOSS_EXP_NOSCL)
. ../../common/build_steps.sh
steps_begin 8 "gpt-oss-120B (sm_86)"
step engine.cu "${NV[@]}" -lineinfo -Xcompiler -O3 -c engine.cu -o "$OUT/gptoss.o"
step main.cpp "${NV[@]}" -c main.cpp -o "$OUT/gptoss_main.o"
step capi.cpp "$CXX" -O3 -std=c++20 -fPIC -I"$CU/include" -c capi.cpp -o "$OUT/pic/gptoss_capi.o"
step capi_srv.cpp "$CXX" -O3 -std=c++20 -fPIC -c capi_srv.cpp -o "$OUT/pic/capi_srv.o"   # [srv-gptoss-capi]
step capi_cache.cpp "$CXX" -O3 -std=c++20 -fPIC -c capi_cache.cpp -o "$OUT/pic/capi_cache.o"   # [srv-gptoss-cache]
steps_wait   # (the engine twice, one after the other: a compile of it needs several GB of memory)
step gptoss_run "${NV[@]}" "$OUT/gptoss.o" "$OUT/gptoss_main.o" -lcublas -lpthread -o "$OUT/gptoss_run"
step "engine.cu (library)" "${NV[@]}" -lineinfo -Xcompiler -O3,-fPIC -c engine.cu -o "$OUT/pic/gptoss.o"
steps_wait
step libqgptoss.so "${NV[@]}" -shared "$OUT/pic/gptoss.o" "$OUT/pic/gptoss_capi.o" "$OUT/pic/capi_srv.o" "$OUT/pic/capi_cache.o" -lcublas -lpthread -o "$OUT/libqgptoss.so"
steps_wait
echo "built $OUT/gptoss_run $OUT/libqgptoss.so"
