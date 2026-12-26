# syntax=docker/dockerfile:1
# QEngine: one inference server image for Qwen3.8-27B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash,
# gpt-oss-120B, Inkling-2-Mini, Mistral 5 Nano and Muse Glimmer 1.5 (tuned on 3x RTX 3090). The 27B, Flash-Next, GLM, Mistral 5 and Glimmer engines carry GPU code (SASS)
# for sm_86 (RTX 3000 series, tuned on the 3090), sm_89 (RTX 4000) and sm_120 (RTX 5000): see CUDA_ARCHS below; the DSV4,
# gpt-oss and Inkling engines sm_86.
# The model is NOT baked in: mount it and point QE_MODEL at it (default /app/models/Qwen3.8-27B-INT4; see
# docker-compose.yml and the README); the engine is picked from the model's config.json (DSV4: from the GGUF files;
# Mistral 5 Nano: params.json + tekken.json).
#
#   docker build -t qengine .                       # with vision (torch, ~+4 GB)
#   docker build -t qengine --build-arg VISION=0 .  # no torch: text, and images and videos on Muse Glimmer 1.5
#   docker build -t qengine --build-arg CUDA_ARCHS=86 .  # RTX 3090 code only (faster build)

ARG CUDA_VERSION=13.1.1
ARG UBUNTU=ubuntu24.04

# ---------------------------------------------------------------- build: libqengine.so
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS build
# 86 = RTX 3000 series (tuned on the 3090), 89 = RTX 4000 series (not tested by us, not tuned), 120 = RTX 5000 series
# (community-tested, not tuned). A source build without -DCMAKE_CUDA_ARCHITECTURES builds for the GPUs of its machine, plus sm_86.
ARG CUDA_ARCHS="86;89;120"
ARG CPU_TUNE=generic
# the build's git hash for the start-up log (the build context has no .git): --build-arg REVISION=$(git rev-parse HEAD)
ARG REVISION=unknown
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ ccache \
    && rm -rf /var/lib/apt/lists/*
# compiler cache (ccache) in a BuildKit cache mount, never in a layer: a rebuild by the same builder (or a CI run that
# restored the cache, .github/workflows/docker-release.yml) recompiles only the translation units whose input changed.
# CMake builds use it as the compiler launcher; the engines built by their build.sh scripts call `nvcc` from PATH, so
# those RUN lines put /opt/ccache/bin (an nvcc that runs ccache with the real nvcc) first. ccache 4.9 leaves a separate
# `-Xcompiler X` argument out of its hash (`-Xcompiler -O3,-fPIC` hit the entry of `-Xcompiler -O3`: a non-PIC object
# in a shared library), so the wrapper passes the joined form `-Xcompiler=X`, which ccache hashes (CMake uses it already)
# time_macros: src/common/kernels/gemm.cu stamps __DATE__ / __TIME__ into the GEMM tune-table header so that a rebuilt gemm.cu
# retunes; without the sloppiness ccache never caches it (its two copies were 10 of 15 warm minutes on a 2-core
# runner). With it, the cached object keeps the stamp of the build that compiled it, so the tune table is kept while
# gemm.cu, its headers and flags are unchanged and retuned when any of them changes
ENV CCACHE_DIR=/root/.ccache CCACHE_MAXSIZE=8G CCACHE_SLOPPINESS=time_macros
COPY <<'EOF' /opt/ccache/bin/nvcc
#!/bin/bash
a=()
while [ $# -gt 0 ]; do
  case "$1" in
    -Xcompiler|--compiler-options) if [ $# -ge 2 ]; then a+=("$1=$2"); shift 2; else a+=("$1"); shift; fi ;;
    *) a+=("$1"); shift ;;
  esac
done
exec ccache /usr/local/cuda/bin/nvcc "${a[@]}"
EOF
RUN chmod +x /opt/ccache/bin/nvcc
WORKDIR /src
COPY CMakeLists.txt ./
COPY src ./src
# same flags as CMakeLists (Release) plus the GPU list above; g++-15 is not in Ubuntu 24.04, so the distro
# GCC 13 (supported by nvcc 13.1) is used
# only the targets the image ships (the engine libraries, flash_run for `qengine kl`; GLM when the tree has it)
RUN --mount=type=cache,id=qe-ccache,target=/root/.ccache \
    ccache -z \
    && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}" \
      "-DQE_CPU_TUNE=${CPU_TUNE}" \
      "-DQE_GIT_HASH=${REVISION}" -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    && T="qengine qflash flash_run qflash_q35" \
    && if [ -f src/models/qfn_w8/engine.cu ]; then T="$T qflash_w8 flash_w8_run"; fi \
    && if [ -f src/models/glm/engine.cu ] || [ -f src/glm/glm.cu ]; then T="$T qglm"; fi \
    && cmake --build build --target $T \
    && mkdir -p /src/qfnw8out \
    && if [ -f /src/build/libqflash_w8.so ]; then cp /src/build/libqflash_w8.so /src/build/flash_w8_run /src/qfnw8out/; fi \
    && ccache -s
# DeepSeek-V4.1-Flash engine (libqdsv4.so, distro GCC 13, sm_86 code whatever CUDA_ARCHS says): built when the source
# tree has it; the library lands in /src/dsv4out (empty otherwise) so the runtime stage can copy the directory either
# way. Trees with src/models/dsv4/CMakeLists.txt: the CMake target qdsv4 in the build dir above (its own flags);
# older trees: their build.sh
RUN --mount=type=cache,id=qe-ccache,target=/root/.ccache mkdir -p /src/dsv4out \
    && B=src/models/dsv4/build.sh && if [ ! -f $B ]; then B=src/dsv4/build.sh; fi \
    && if [ -f src/models/dsv4/CMakeLists.txt ]; then \
         cmake --build build --target qdsv4 && cp /src/build/libqdsv4.so /src/dsv4out/; \
       elif [ -f $B ]; then \
         PATH=/opt/ccache/bin:$PATH CU=/usr/local/cuda CXX=g++ OUT=/src/build_dsv4 bash $B \
         && cp /src/build_dsv4/libqdsv4.so /src/dsv4out/; \
       fi
# gpt-oss-120B engine (libqgptoss.so; src/models/gptoss/build.sh, older trees src/gptoss/build.sh, with the distro
# GCC 13, sm_86 code only): built when the source tree has it; the library lands in /src/gptossout (empty otherwise)
RUN --mount=type=cache,id=qe-ccache,target=/root/.ccache mkdir -p /src/gptossout \
    && B=src/models/gptoss/build.sh && if [ ! -f $B ]; then B=src/gptoss/build.sh; fi \
    && if [ -f $B ]; then \
         PATH=/opt/ccache/bin:$PATH CU=/usr/local/cuda CXX=g++ OUT=/src/build_gptoss bash $B \
         && cp /src/build_gptoss/libqgptoss.so /src/gptossout/; \
       fi
# Inkling-2-Mini engine (libqinkling.so; src/models/inkling/build.sh, older trees src/inkling/build.sh, with the
# distro GCC 13, sm_86 code only): built when the source tree has it; the library lands in /src/inklingout (empty
# otherwise)
RUN --mount=type=cache,id=qe-ccache,target=/root/.ccache mkdir -p /src/inklingout \
    && B=src/models/inkling/build.sh && if [ ! -f $B ]; then B=src/inkling/build.sh; fi \
    && if [ -f $B ]; then \
         PATH=/opt/ccache/bin:$PATH CU=/usr/local/cuda CXX=g++ OUT=/src/build_inkling bash $B \
         && cp /src/build_inkling/libqinkling.so /src/inklingout/; \
       fi \
    && ccache -s
# Mistral 5 Nano engine (libqmistral5.so; src/models/mistral5/build.sh with the distro GCC 13, code for CUDA_ARCHS, links
# only libcuda): built when the source tree has it, the 3-card library and those for 1, 2 and 4 cards (NG=1, 2, 4: builds of
# their own, the server loads the one for the number of cards in QE_DEVICES); they land in /src/mistral5out, /src/mistral5out1,
# /src/mistral5out2 and /src/mistral5out4 (empty otherwise)
RUN --mount=type=cache,id=qe-ccache,target=/root/.ccache mkdir -p /src/mistral5out /src/mistral5out1 /src/mistral5out2 /src/mistral5out4 \
    && if [ -f src/models/mistral5/build.sh ]; then \
         PATH=/opt/ccache/bin:$PATH CXX=g++ ARCHS="${CUDA_ARCHS}" OUT=/src/build_mistral5 bash src/models/mistral5/build.sh \
         && cp /src/build_mistral5/libqmistral5.so /src/mistral5out/ \
         && PATH=/opt/ccache/bin:$PATH CXX=g++ ARCHS="${CUDA_ARCHS}" NG=1 OUT=/src/build_mistral5_1 bash src/models/mistral5/build.sh \
         && cp /src/build_mistral5_1/libqmistral5.so /src/mistral5out1/ \
         && PATH=/opt/ccache/bin:$PATH CXX=g++ ARCHS="${CUDA_ARCHS}" NG=2 OUT=/src/build_mistral5_2 bash src/models/mistral5/build.sh \
         && cp /src/build_mistral5_2/libqmistral5.so /src/mistral5out2/ \
         && PATH=/opt/ccache/bin:$PATH CXX=g++ ARCHS="${CUDA_ARCHS}" NG=4 OUT=/src/build_mistral5_4 bash src/models/mistral5/build.sh \
         && cp /src/build_mistral5_4/libqmistral5.so /src/mistral5out4/; \
       fi \
    && ccache -s
# Muse Glimmer 1.5 engine (libqglimmer.so; src/models/glimmer/build.sh with the distro GCC 13, code for CUDA_ARCHS, links only
# libcuda; one library for one to three cards): built when the source tree has it; it lands in /src/glimmerout (empty otherwise)
RUN --mount=type=cache,id=qe-ccache,target=/root/.ccache mkdir -p /src/glimmerout \
    && if [ -f src/models/glimmer/build.sh ]; then \
         PATH=/opt/ccache/bin:$PATH CXX=g++ ARCHS="${CUDA_ARCHS}" OUT=/src/build_glimmer bash src/models/glimmer/build.sh \
         && cp /src/build_glimmer/libqglimmer.so /src/glimmerout/; \
       fi \
    && ccache -s
# GLM-5.3-Flash engine (libqglm.so): the CMake build above makes it when the source tree has the GLM engine (portable CPU
# lane, no -march: AVX-512 and AVX2 kernels picked at start); the library lands in /src/glmout (empty otherwise), with
# the two data files it reads from <lib root>/tools/glm (/app/build/libqglm.so -> /app/tools/glm) next to it
RUN --mount=type=bind,source=.,target=/ctx mkdir -p /src/glmout/build /src/glmout/tools/glm \
    && if [ -f /src/build/libqglm.so ]; then \
         cp /src/build/libqglm.so /src/glmout/build/ \
         && for f in draft_vocab_49k.i32 expert_prior_gen.f32; do \
              if [ -f /ctx/tools/glm/$f ]; then cp /ctx/tools/glm/$f /src/glmout/tools/glm/; \
              else echo "warning: tools/glm/$f missing (the GLM engine runs without it)" >&2; fi; \
            done; \
       fi
# its fixed expert ranking (data/dsv4/expert_profile_maya_s.txt, read by server/dsv4_engine.py) when the tree has it
RUN --mount=type=bind,source=.,target=/ctx mkdir -p /src/dsv4data \
    && if [ -d /ctx/data/dsv4 ]; then cp -r /ctx/data/dsv4 /src/dsv4data/; fi

# ---------------------------------------------------------------- test: the CPU test lane (no GPU, no model)
#   docker build --target test .
# Only built when asked for (the runtime stage below is the default target and does not depend on it). On top of the
# build stage: adds tests/ to the same CMake build dir and builds just the unit tests (through the same compiler
# cache), runs ctest, then the model-free Python tests of tests/ (parsers, scheduler, cache and pool policies, monitor)
# in a venv with requirements-dev.txt. torch / torchvision are left out of it: they serve the GPU and reference tests
# only. The server tests on the mock engine (test_server_mock and others) read a model's tokenizer and chat template,
# so they are not in this list (QE_MOCK_MODEL, docs/advanced.md); nor are test_env (its page_out case needs a real disk
# file system, the build container's is an overlay) and test_gptoss_cache_cpu / test_inkling_cache_cpu (they need about
# 2 GiB of free RAM and steer by the host's MemAvailable; on a small CI runner after the build they were killed).
# vmm_range_unit and d8_unit are excluded: they link libcuda, which a build container does not have (with a CUDA
# driver and no GPU they report themselves as skipped instead). A failing test fails the build.
FROM build AS test
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 CUDA_VISIBLE_DEVICES=
RUN python3 -m venv /opt/venv
COPY requirements.txt requirements-dev.txt ./
RUN grep -vE '^torch==' requirements.txt > /tmp/req-core.txt \
    && grep -vE '^(torch|torchvision)==' requirements-dev.txt | sed 's#^-r requirements.txt#-r /tmp/req-core.txt#' \
       > /tmp/req-dev.txt \
    && pip install -r /tmp/req-dev.txt
# (server: ctest runs mistral5_cards_lib, which asks the server for the library of 1, 2, 3 and 4 cards)
COPY tests ./tests
COPY server ./server
RUN --mount=type=cache,id=qe-ccache,target=/root/.ccache \
    cmake -S . -B build \
    && T=$(ctest --test-dir build -N | sed -n 's/^ *Test *#[0-9]*: //p' | grep -vxE 'vmm_range_unit|d8_unit') \
    && cmake --build build --target $T \
    && ctest --test-dir build -E '^(vmm_range_unit|d8_unit)$' --output-on-failure
COPY tools/qformats ./tools/qformats
COPY tools/qengine_convert.py tools/import_checkpoint.py ./tools/
COPY tools/dsv4/gguf_set.py ./tools/dsv4/
RUN set -u; n=0; ok=0; failed=""; \
    for t in test_agents test_assets test_bg_rearm test_content_markers test_dsv4_card_arrays test_dsv4_gguf_set test_dsv4_qetop \
             glimmer_close_unit test_glimmer_format \
             test_inkling_ctx test_inkling_pool_full test_inkling_toolcall \
             test_loop_guard test_lsa_map test_parser_chunks test_protect_ids test_qformats test_reasoning_effort \
             test_sched test_tool_arg_coerce test_tool_order test_toolcall_parse test_turn_key; do \
      n=$((n+1)); echo "=== $t"; \
      if timeout 600 python3 tests/$t.py > /tmp/$t.log 2>&1; then ok=$((ok+1)); tail -1 /tmp/$t.log; \
      else failed="$failed $t"; tail -40 /tmp/$t.log; fi; \
    done; \
    echo "python CPU tests: $ok of $n passed"; [ -z "$failed" ] || { echo "failed:$failed"; exit 1; }

# ---------------------------------------------------------------- runtime
# base = CUDA runtime (libcudart) only; libcuda comes from the host driver (nvidia-container-toolkit)
FROM nvidia/cuda:${CUDA_VERSION}-base-${UBUNTU} AS runtime
ARG VISION=1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
# tini: the container's init (ENTRYPOINT below), so the server is not PID 1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv tini \
    && rm -rf /var/lib/apt/lists/*
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN python3 -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
# server deps first (Pillow and OpenCV with them: Muse Glimmer 1.5 reads images and decodes videos without torch), then the
# packages that only the PyTorch encoders need, in their own layer
RUN grep -vE '^(torch|safetensors)==' /tmp/requirements.txt > /tmp/req-core.txt \
    && pip install -r /tmp/req-core.txt
RUN if [ "$VISION" = "1" ]; then \
      pip install --index-url "$TORCH_INDEX" $(grep -E '^torch==' /tmp/requirements.txt | sed 's/ *#.*//') \
      && pip install $(grep -E '^safetensors==' /tmp/requirements.txt | sed 's/ *#.*//'); \
    fi

WORKDIR /app
COPY server ./server
COPY --from=build /src/build/libqengine.so ./build/libqengine.so
# Qwen3.8-Flash-Next engine: picked by the server when QE_MODEL points to a Flash-Next directory
COPY --from=build /src/build/libqflash.so ./build/libqflash.so
# Qwen3.8-Flash-Next W8A16 engine (libqflash_w8.so + flash_w8_run): picked when qfn-int8-manifest.json is present
COPY --from=build /src/qfnw8out/ ./build/
# Qwen4-35B-A3B engine (the Flash-Next sources compiled with its dims): picked when QE_MODEL points to a Qwen4 directory
COPY --from=build /src/build/libqflash_q35.so ./build/libqflash_q35.so
# next-token KL against the BF16 reference set (`docker run ... qengine kl --ref /ref --work /work`, README "Quality")
COPY --from=build /src/build/flash_run ./build/flash_run
COPY tools/flash_kl_ref.py ./tools/flash_kl_ref.py
# the checkpoint converter, CPU modes (`docker run ... qengine-convert <command> ...`, docs/convert.md)
COPY tools/qengine_convert.py tools/import_checkpoint.py ./tools/
COPY tools/qformats ./tools/qformats
COPY LICENSE ./
# the release version and the engine's build hash, shown in /api/stats (qetop, web dashboard) and the start-up log
COPY VERSION ./
COPY --from=build /src/build/qe_build.txt ./build/qe_build.txt
# DeepSeek-V4.1-Flash engine (server default path build_dsv4/libqdsv4.so); it links cuBLAS / cuBLASLt, which the
# base image lacks: the matching libcublas package is installed only when one of the libraries below was built
COPY --from=build /src/dsv4out/ ./build_dsv4/
COPY --from=build /src/dsv4data/ ./data/
# gpt-oss-120B engine (server default path build_gptoss/libqgptoss.so); it links cuBLAS too
COPY --from=build /src/gptossout/ ./build_gptoss/
# GLM-5.3-Flash engine (server default path build/libqglm.so) and its data files (tools/glm/); it links cuBLAS too
COPY --from=build /src/glmout/ ./
# Inkling-2-Mini engine (server default path build_srv/libqinkling.so); it links cuBLAS too
COPY --from=build /src/inklingout/ ./build_srv/
# Mistral 5 Nano engine (server default paths build_mistral5/libqmistral5.so, on one card build_mistral5_1/, on two build_mistral5_2/, on four build_mistral5_4/); no cuBLAS
COPY --from=build /src/mistral5out/ ./build_mistral5/
COPY --from=build /src/mistral5out1/ ./build_mistral5_1/
COPY --from=build /src/mistral5out2/ ./build_mistral5_2/
COPY --from=build /src/mistral5out4/ ./build_mistral5_4/
# Muse Glimmer 1.5 engine (server default path build_glimmer/libqglimmer.so); no cuBLAS
COPY --from=build /src/glimmerout/ ./build_glimmer/
# the build hash next to every engine library (server/app.py reads qe_build.txt beside the loaded library; without it
# the DSV4 / gpt-oss / Inkling start-up line and /api/stats said 'build unknown')
RUN for d in build_dsv4 build_gptoss build_srv build_mistral5 build_mistral5_1 build_mistral5_2 build_mistral5_4 build_glimmer; do [ -d "$d" ] && cp build/qe_build.txt "$d/"; done; true
RUN if [ -f build_dsv4/libqdsv4.so ] || [ -f build_gptoss/libqgptoss.so ] || [ -f build/libqglm.so ] \
       || [ -f build_srv/libqinkling.so ]; then \
      apt-get update && apt-get install -y --no-install-recommends \
        "libcublas-$(echo "$CUDA_VERSION" | cut -d. -f1-2 | tr . -)" \
      && rm -rf /var/lib/apt/lists/*; \
    fi
# included activation-steering vectors (refusal_projection, Flash-Next only); loaded only with QE_STEERING != 0 (vectors/README.md)
COPY vectors ./vectors

# Entry point: server/run.sh with the container defaults (listen on 0.0.0.0).
# GPU ids as seen in the container (with --gpus all: the host ids): QE_DEVICES if set, else QE_GPUS, else every GPU in
# the container (run.sh's default; Inkling-2-Mini: else 0, one card; tensor parallelism needs GPU P2P, so it runs on
# several cards only when asked); run.sh sets CUDA_VISIBLE_DEVICES from it and passes --devices 0..n-1 (n != 3:
# warning, less tested).
COPY <<'EOF' /usr/local/bin/qengine-entrypoint
#!/usr/bin/env bash
set -euo pipefail
cd /app
# `qengine-convert`: the checkpoint converter instead of the server (CPU modes: plan, exact, fast, verify, manifest,
# index; docs/convert.md); the other arguments go to tools/qengine_convert.py
if [ "${1:-}" = qengine-convert ]; then
  shift
  exec python3 tools/qengine_convert.py "$@"
fi
MODEL="${QE_MODEL:-/app/models/Qwen3.8-27B-INT4}"
# Inkling-2-Mini (config.json model_type inkling2*, as server/model_profile.py detects it): one card unless the user
# names the cards (QE_DEVICES / QE_GPUS), as on a host start
is_inkling() {
  python3 -c 'import json, sys
c = json.load(open(sys.argv[1] + "/config.json"))
t = c.get("text_config") or c
sys.exit(0 if (c.get("model_type") or t.get("model_type") or "").startswith("inkling2") else 1)' "$1" 2>/dev/null
}
if [ -z "${QE_DEVICES:-}${QE_GPUS:-}" ] && is_inkling "$MODEL"; then
  export QE_DEVICES=0
elif [ -n "${QE_DEVICES:-}${QE_GPUS:-}" ]; then
  export QE_DEVICES="${QE_DEVICES:-$QE_GPUS}"  # a user-set QE_DEVICES wins (it was overwritten before)
else
  unset QE_DEVICES  # (compose passes it empty) none set: run.sh uses every GPU in the container
fi
# a model directory has a config.json, or is a DeepSeek-V4.1-Flash GGUF split set (no config.json), detected
# as server/model_profile.py does it (server/dsv4_gguf.py: the first GGUF file's architecture is deepseek41)
is_dsv4() {
  python3 -c 'import sys; sys.path.insert(0, "server")
try:
    import dsv4_gguf
except ImportError:
    sys.exit(1)
sys.exit(0 if dsv4_gguf.is_dsv4_dir(sys.argv[1]) else 1)' "$1" 2>/dev/null
}
# Mistral 5 Nano: the vendor's layout has params.json + tekken.json and no config.json (server/model_profile.py
# is_mistral5_dir)
if [ ! -f "$MODEL/config.json" ] && ! is_dsv4 "$MODEL" && ! { [ -f "$MODEL/params.json" ] && [ -f "$MODEL/tekken.json" ]; }; then
  echo "model not found at $MODEL: mount it (-v /path/to/models:/app/models:ro)" >&2
  exit 1
fi
# `kl`: the next-token KL of $MODEL (Flash-Next) against jyohukuchan's BF16 reference set, mounted at --ref, with
# scratch space at --work (tools/flash_kl_ref.py; the cards of QE_GPUS); the other arguments go to the tool
if [ "${1:-}" = kl ]; then
  shift
  n=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
  [ "${n:-0}" -gt 0 ] && all=$(seq -s, 0 $((n - 1))) || all=0,1,2
  exec python3 tools/flash_kl_ref.py --model "$MODEL" --devices "${QE_DEVICES:-$all}" "$@"
fi
# Activation steering (off by default). QE_STEERING=0: no vectors, the server runs as without them. QE_STEERING=1:
# the included refusal_projection (Flash-Next only) is the default of every request; QE_STEERING=<name>: that vector
# is the default. With any value but 0, the included vectors (/app/vectors, Flash-Next only) and the user's (*.gguf +
# sidecar .json mounted at /vectors; a mounted vector wins over an included one of the same name) are all loaded, so a
# request can pick one ("steering": "<name>") or turn steering off ("steering": false). QE_STEER / QE_STEER_DIR set by
# the user win over all of this.
if [ -n "${QE_STEERING:-}" ] && [ "${QE_STEERING}" != 0 ]; then
  if [ -n "${QE_STEER:-}${QE_STEER_DIR:-}" ]; then
    echo "QE_STEERING=${QE_STEERING}: QE_STEER / QE_STEER_DIR already set, using those" >&2
  else
    sel=$(python3 - "$MODEL" "$QE_STEERING" <<'PY'
import json, os, sys
model, want = sys.argv[1], sys.argv[2]
def log(m): print("QE_STEERING=%s: %s" % (want, m), file=sys.stderr)
cfg = json.load(open(os.path.join(model, "config.json"))) if os.path.isfile(os.path.join(model, "config.json")) else {}  # (DSV4 GGUF dir: none)
t = cfg.get("text_config") or cfg
flash = (cfg.get("model_type") or t.get("model_type") or "").startswith("qwen4_exp")
def scan(d):  # name -> (gguf, sidecar); the name as the engine reads it: sidecar "name", else the file stem
    out = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(".gguf"):
            continue
        g = os.path.join(d, f)
        side = g[:-5] + ".json" if os.path.isfile(g[:-5] + ".json") else g + ".json"
        name = f[:-5]
        try:
            n = json.load(open(side)).get("name")
            if isinstance(n, str) and n.strip() and not n.strip().startswith("<"):
                name = n
        except Exception:
            pass  # missing / bad sidecar: the engine refuses it with the reason
        if name in out or "/" in name or name.startswith("."):
            log("vector name '%s' in %s is repeated or not a file name" % (name, d)); sys.exit(1)
        out[name] = (g, side)
    return out
builtin = scan("/app/vectors") if flash else {}
if not flash:
    log("the included vectors are for Qwen3.8-Flash-Next and %s is not Flash-Next: not loaded" % model)
mounted = scan("/vectors")
for n in sorted(set(builtin) & set(mounted)):
    log("mounted vector %s replaces the included one" % n)
vecs = {**builtin, **mounted}
default = "refusal_projection" if want == "1" else want
if default not in vecs:
    if want == "1" and not flash:
        log("refusal_projection is for Flash-Next only: no default vector, requests are not steered")
        default = ""
    else:
        log("vector '%s' is not loaded; available: %s" % (default, ", ".join(sorted(vecs)) or "(none)")); sys.exit(1)
if not vecs:
    sys.exit(0)
out = "/tmp/qe-steer"
os.makedirs(out, exist_ok=True)
for f in os.listdir(out):
    os.unlink(os.path.join(out, f))
for n, (g, side) in vecs.items():
    os.symlink(g, os.path.join(out, n + ".gguf"))
    if os.path.exists(side):
        os.symlink(side, os.path.join(out, n + ".json"))
log("vectors %s, default %s" % (", ".join(sorted(vecs)), default or "(none)"))
print(out + "\t" + default)
PY
) || exit 1
    if [ -n "$sel" ]; then
      export QE_STEER_DIR="${sel%%$'\t'*}"
      [ -n "${sel#*$'\t'}" ] && export QE_STEER_DEFAULT="${sel#*$'\t'}"
    fi
  fi
fi
# QE_EXTRA_ARGS (env) and the container command line are both passed to server/app.py
exec server/run.sh "${QE_PORT:-8080}" --host 0.0.0.0 \
  --metrics-host 0.0.0.0 --metrics-port "${QE_METRICS_PORT:-9393}" \
  --model "$MODEL" ${QE_EXTRA_ARGS:-} "$@"
EOF
RUN chmod +x /usr/local/bin/qengine-entrypoint

# gemm tune table, KV split and stats live in ~/.cache/qengine (keep it in a volume: the
# first start without it tunes the GEMMs, which takes a while)
ENV HOME=/root
VOLUME ["/root/.cache/qengine"]
EXPOSE 8080 9393
# tini is PID 1 and starts the entry point as its child, so the server is never PID 1. The kernel ignores a signal
# whose action is the default when PID 1 sends it to itself: as PID 1, a crash's re-raised SIGABRT did not end the
# server (issue #117), and QE_CORE_DUMP=1 gave no core of the abort (the handler has to end PID 1 with _exit(134)).
# tini forwards every signal (docker stop's SIGTERM, Ctrl-C's SIGINT) to its child, reaps zombies, and exits with the
# child's status (128 + the signal when a signal ended it, so an abort is 134). -s: also works below another init
# (docker run --init) without a warning. The entry point's arguments and environment are unchanged.
ENTRYPOINT ["/usr/bin/tini", "-s", "--", "/usr/local/bin/qengine-entrypoint"]

# OCI metadata: docker build --build-arg REVISION=$(git rev-parse HEAD) --build-arg VERSION=1.1 .
ARG REVISION=unknown
ARG VERSION=dev
LABEL org.opencontainers.image.source="https://github.com/bpx03/QEngine" \
      org.opencontainers.image.description="QEngine: Qwen3.8-27B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash, gpt-oss-120B, Inkling-2-Mini, Mistral 5 Nano and Muse Glimmer 1.5 inference server for RTX 3090 (sm_86; sm_89 and sm_120 built in for the Qwen, GLM, Mistral and Glimmer engines, not tuned), OpenAI/Anthropic-compatible API; models not included" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.version="${VERSION}"
