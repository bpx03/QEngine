#!/bin/bash
# Build glimmer_run and the server's library libqglimmer.so into build_glimmer/ (OUT=, CXX=, EXTRA=, ARCHS="86;89;120" as for the other engines).
set -e
cd "$(dirname "$0")"
OUT=${OUT:-../../../build_glimmer}; mkdir -p "$OUT"
CXX=${CXX:-$(command -v g++-15 || command -v g++)}
NVCC="nvcc"; [ -f ../../../cmake/nvcc_repro.sh ] && NVCC="sh ../../../cmake/nvcc_repro.sh nvcc"
if [ -z "${ARCHS:-}" ]; then ARCHS="$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true) | tr -d ' .' | grep -E '^[0-9]+$' || true)"; ARCHS="86 $ARCHS"; fi
AR=""; for a in $(echo "$ARCHS" | tr ';,' '  ' | tr -s ' \n' '\n' | sort -nu); do AR="$AR -gencode arch=compute_$a,code=[sm_$a,compute_$a]"; done
$CXX -O2 -std=c++20 -fPIC -c ../../common/load_safetensors.cpp -o "$OUT/gl_safetensors.o" &
$CXX -O2 -std=c++20 -fPIC -c drafter_basis.cpp -o "$OUT/gl_basis.o" &
$CXX -O2 -std=c++20 -fopenmp -c main.cpp -o "$OUT/gl_main.o" &
for f in capi_srv capi; do $CXX -O2 -std=c++20 -fPIC -fvisibility=hidden -c $f.cpp -o "$OUT/gl_$f.o" & done
# the image tower: IEEE arithmetic, its checks look for NaN
$NVCC -O3 -std=c++20 --expt-relaxed-constexpr $AR -ccbin $CXX -Xcompiler -O3,-march=x86-64-v3,-fPIC -w -c vision.cu -o "$OUT/gl_vision.o" &
# the attention: at its register limit, with an option for the assembler that only it was measured with
$NVCC -O3 -std=c++20 -use_fast_math $AR -ccbin $CXX ${EXTRA:-} -Xptxas=--register-usage-level=6 -Xcompiler -O2,-fPIC -w -c attention.cu -o "$OUT/gl_attention.o" &
# the round's products on one card (step_round.cu): a file of its own, so that its kernels can have assembler options of their own (ROUND_EXTRA)
$NVCC -O3 -std=c++20 -use_fast_math $AR -ccbin $CXX ${ROUND_EXTRA:-} -Xcompiler -O2,-fPIC -w -c step_round.cu -o "$OUT/gl_round.o" &
$NVCC -O3 -std=c++20 -use_fast_math $AR -ccbin $CXX ${EXTRA:-} -Xcompiler -O2,-fPIC -w -c engine.cu -o "$OUT/gl_engine.o"
wait
$NVCC $AR -ccbin $CXX "$OUT/gl_engine.o" "$OUT/gl_attention.o" "$OUT/gl_round.o" "$OUT/gl_vision.o" "$OUT/gl_main.o" "$OUT/gl_capi_srv.o" "$OUT/gl_safetensors.o" "$OUT/gl_basis.o" -lgomp -lpthread -lcuda -ldl -o "$OUT/glimmer_run"
$NVCC $AR -ccbin $CXX -shared "$OUT/gl_engine.o" "$OUT/gl_attention.o" "$OUT/gl_round.o" "$OUT/gl_vision.o" "$OUT/gl_capi_srv.o" "$OUT/gl_capi.o" "$OUT/gl_safetensors.o" "$OUT/gl_basis.o" -lpthread -lcuda -ldl -o "$OUT/libqglimmer.so"
echo "built $OUT/glimmer_run, $OUT/libqglimmer.so"
