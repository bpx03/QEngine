cmake_minimum_required(VERSION 3.24)
# nvcc 13.1 rejects the system GCC 16; GCC 15 works
if(NOT CMAKE_CXX_COMPILER AND EXISTS /usr/bin/g++-15)
  set(CMAKE_CXX_COMPILER /usr/bin/g++-15)
  set(CMAKE_CUDA_HOST_COMPILER /usr/bin/g++-15)
endif()
# GPU targets: when the user gave none (-DCMAKE_CUDA_ARCHITECTURES="86;120" or CUDAARCHS win), the GPUs of this
# machine (nvidia-smi compute capabilities, as CMake's "native"; 86 = RTX 3090 tuned, 89 = RTX 4090, 120 = RTX 5090),
# so a source build runs native code on every card instead of JIT-compiled compute_86 PTX on a newer one; without a
# visible GPU: 86. Set before project().
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(_qe_archs "")
  execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                  OUTPUT_VARIABLE _qe_caps RESULT_VARIABLE _qe_rc ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_qe_rc EQUAL 0 AND _qe_caps)
    string(REPLACE "\n" ";" _qe_caps "${_qe_caps}")
    foreach(_c IN LISTS _qe_caps)
      string(STRIP "${_c}" _c)
      string(REPLACE "." "" _c "${_c}")
      if(_c MATCHES "^[0-9]+$")
        list(APPEND _qe_archs ${_c})
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _qe_archs)
    # sm_86 always in: a build on a 4090 / 5090 workstation then still runs on the 3090s it is deployed to (review L7)
    if(_qe_archs AND NOT "86" IN_LIST _qe_archs)
      list(APPEND _qe_archs 86)
    endif()
  endif()
  if(_qe_archs)
    message(STATUS "QEngine: CUDA architectures ${_qe_archs} (the GPUs of this machine; -DCMAKE_CUDA_ARCHITECTURES=... overrides)")
  else()
    set(_qe_archs 86)
    message(STATUS "QEngine: no GPU visible (nvidia-smi): CUDA architecture 86 (RTX 3090); for other cards set "
                   "-DCMAKE_CUDA_ARCHITECTURES, e.g. \"86;89;120\"")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${_qe_archs}" CACHE STRING "CUDA SASS targets (86 = RTX 3090, 89 = RTX 4090, 120 = RTX 5090)")
endif()
project(qengine LANGUAGES CXX CUDA)
# Reproducible builds (Linux): nvcc runs through cmake/nvcc_repro.sh. (1) `setarch -R`: cicc's output for some
# kernels depends on heap addresses, so with address randomization two builds of one source can differ (e.g.
# dn_core2 / dn_core3 registers on sm_86 / sm_89). (2) nvcc's intermediate files get fixed names instead of
# tmpxft_<pid>_..., which end up in the objects' symbol tables. Where setarch -R is not allowed (a container's seccomp
# profile) only (2) applies. -DQE_REPRO_CUDA=OFF turns it off; a launcher the user gave
# (-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache, as the Docker image does) replaces it. Windows unaffected.
option(QE_REPRO_CUDA "compile CUDA through cmake/nvcc_repro.sh (setarch -R, fixed temp names): reproducible builds" ON)
if(QE_REPRO_CUDA AND NOT WIN32 AND NOT CMAKE_CUDA_COMPILER_LAUNCHER AND
   EXISTS ${CMAKE_SOURCE_DIR}/cmake/nvcc_repro.sh)
  set(CMAKE_CUDA_COMPILER_LAUNCHER ${CMAKE_SOURCE_DIR}/cmake/nvcc_repro.sh)
  execute_process(COMMAND setarch -R true RESULT_VARIABLE _qe_rc OUTPUT_QUIET ERROR_QUIET)
  if(_qe_rc EQUAL 0)
    message(STATUS "QEngine: CUDA compiles run through cmake/nvcc_repro.sh (setarch -R; -DQE_REPRO_CUDA=OFF)")
  else()
    message(STATUS "QEngine: setarch -R not usable here: CUDA compiles keep address randomization (device code of "
                   "a few kernels may differ build to build); fixed temp names only")
  endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(QE_CUDA_FLAGS_USER "${CMAKE_CUDA_FLAGS}")  # the user's own CUDA flags (src/models/dsv4 starts from these)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math -lineinfo --expt-relaxed-constexpr")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# build identity (remote diagnosis): the [box] start-up line of Flash-Next and the server's /api/stats `build` /
# start-up log (build/qe_build.txt next to the libraries, server/app.py version_info). Set at BUILD time, so a
# `cmake --build` after a commit or an edit names the code it compiled: git hash of the source tree (+ "-dirty" with
# uncommitted changes to tracked files). -DQE_GIT_HASH=... or the QE_GIT_HASH environment variable at configure time
# override it (trees without .git: release exports, the Docker build stage).
if(NOT DEFINED QE_GIT_HASH AND DEFINED ENV{QE_GIT_HASH})
  set(QE_GIT_HASH "$ENV{QE_GIT_HASH}")
endif()
file(WRITE ${CMAKE_BINARY_DIR}/qe_build_id.cmake [=[
set(id "${FORCED}")
if(id STREQUAL "" OR id STREQUAL "unknown")
  set(id "unknown")
  execute_process(COMMAND git -C "${SRC}" rev-parse --show-toplevel OUTPUT_VARIABLE top
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE rc)
  if(rc EQUAL 0 AND top)
    file(REAL_PATH "${top}" top)
    file(REAL_PATH "${SRC}" src)
    if(top STREQUAL src)  # the tree itself, not a repository it was unpacked into
      execute_process(COMMAND git -C "${SRC}" rev-parse --short=7 HEAD OUTPUT_VARIABLE h
                      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      execute_process(COMMAND git -C "${SRC}" status --porcelain -uno OUTPUT_VARIABLE d
                      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(h)
        set(id "${h}")
        if(d)
          string(APPEND id "-dirty")
        endif()
      endif()
    endif()
  endif()
endif()
file(MAKE_DIRECTORY "${OUT}/gen")
file(WRITE "${OUT}/qe_build.txt.tmp" "${id}\n")
file(WRITE "${OUT}/qe_build_id.h.tmp" "#define QE_BUILD_ID \"${id}\"\n")
execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different "${OUT}/qe_build.txt.tmp" "${OUT}/qe_build.txt")
execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different "${OUT}/qe_build_id.h.tmp" "${OUT}/gen/qe_build_id.h")
]=])
add_custom_target(qe_build_id ALL
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${CMAKE_BINARY_DIR} "-DFORCED=${QE_GIT_HASH}"
          -P ${CMAKE_BINARY_DIR}/qe_build_id.cmake
  BYPRODUCTS ${CMAKE_BINARY_DIR}/qe_build.txt ${CMAKE_BINARY_DIR}/gen/qe_build_id.h
  COMMENT "build id" VERBATIM)
string(REPLACE ";" "," QE_ARCH_STR "${CMAKE_CUDA_ARCHITECTURES}")
add_compile_definitions(QE_CUDA_ARCHS="${QE_ARCH_STR}")
find_package(CUDAToolkit REQUIRED)
# [win] native Windows build (MSVC + nvcc), Qwen4 engine only (flash_run_q35 / qflash_q35): the POSIX shims of
# src/compat/win come first on the include path, qe_win_compat.h is included first in every translation unit, and
# qe_posix_win.cpp implements them. Nothing changes for the Linux build.
if(WIN32)
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/src/compat/win)
  set(QE_WIN_COMPAT_H ${CMAKE_CURRENT_SOURCE_DIR}/src/compat/win/qe_win_compat.h)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/FI${QE_WIN_COMPAT_H}> $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
                      $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus> $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
                      $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  set(QE_WIN_CUDA_FLAGS "--pre-include ${QE_WIN_COMPAT_H} -Xcompiler=/bigobj,/Zc:__cplusplus,/Zc:preprocessor,/utf-8")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${QE_WIN_CUDA_FLAGS}")
  set(QE_WIN_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/compat/win/qe_posix_win.cpp)
else()
  set(QE_WIN_SRC)
endif()

# Device code of the 27B engine and the shared kernels, in the link order of the former src/kernels/*.cu glob
# (alphabetical by the old names): shared kernels in src/common/kernels/, 27B-only ones in src/models/q27/. qkernels
# (Flash-Next, Qwen4, GLM, qe_w8q) links the same set as before the move: the shared ones reference attn_prefill.cu,
# steer.cu, skinny.cu and gemv_x.cu; the 27B-only TUs are leaves no other engine calls. A new .cu file must be added
# to this list (no glob).
set(KERNELS
               src/common/kernels/attn_prefill.cu src/common/kernels/comm.cu src/models/q27/drafter_dflash.cu
               src/models/q27/attention_dn_ab.cu src/common/kernels/dn_chunk.cu src/common/kernels/gemm.cu
               src/models/q27/arch/gemm_d8.cu src/common/kernels/gemv.cu src/common/kernels/gemv_x.cu
               src/common/kernels/head4r.cu src/models/q27/arch/bench_inventor.cu src/models/q27/attention_lsa.cu
               src/common/kernels/ops.cu src/common/kernels/sample.cu src/common/kernels/skinny.cu
               src/models/q27/drafter_spec.cu src/models/q27/arch/bench_spin.cu src/common/kernels/steer.cu
               src/common/kernels/watchdog.cu)
# [gemm-src-key] GEMM tuning table key: a hash of the GEMM sources (gemm.cu and its kernel headers), so builds with the
# same GEMM code reuse one stored table (same tile choices, same greedy text across rebuilds). An edit of these files
# re-runs configure (CMAKE_CONFIGURE_DEPENDS), which recomputes the hash.
# Rule: any local header included by gemm.cu or gemv.cuh that holds kernel code must be listed here, or a kernel change
# keeps the old key and reuses stale choices (env.h / common.h hold no kernel code, so they are left out).
# Entries are <label>=<path>: the label (the file's path when the key was defined) is hashed with the content, so a
# move keeps the key; a split along '//@piece' markers keeps it too; an edit changes it.
set(QE_GEMM_SRC_FILES src/kernels/gemm.cu=src/common/kernels/gemm.cu src/kernels/gemv.cuh=src/common/kernels/gemv.cuh
                      src/kernels/q8_layout.h=src/common/kernels/q8_layout.h)
set(QE_GEMM_SRC_CAT "")
foreach(e ${QE_GEMM_SRC_FILES})
  string(REPLACE "=" ";" lp "${e}")
  list(GET lp 0 label)
  list(GET lp -1 f)
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/${f} c)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
  # a split file is hashed as its pieces rebuilt into the old file: each include line marked '//@piece' is replaced by
  # that piece (same dir), then every '//@' comment up to its line end is dropped (umbrella note, piece headers; the
  # original files hold no '//@'); the result is the pre-split text byte for byte (LF or CRLF), so a pure split keeps the
  # key and an edit inside a piece changes it. A new gemm piece: include it with '  //@piece' and give it '//@' header
  # lines
  get_filename_component(d ${CMAKE_CURRENT_SOURCE_DIR}/${f} DIRECTORY)
  string(REGEX MATCHALL "#include \"[A-Za-z0-9_]+\\.cuh\"  //@piece\r?\n" incs "${c}")
  string(REGEX MATCHALL "//@piece\r?\n" marks "${c}")
  list(LENGTH incs n_incs)
  list(LENGTH marks n_marks)
  if(NOT n_incs EQUAL n_marks)
    message(FATAL_ERROR "QE_GEMM_SRC_FILES: ${f} has ${n_marks} '//@piece' markers but ${n_incs} match the form "
                        "'#include \"<piece>.cuh\"  //@piece' (two spaces): the GEMM tune key would miss a piece")
  endif()
  foreach(inc ${incs})
    string(REGEX REPLACE "^#include \"([A-Za-z0-9_]+\\.cuh)\".*$" "\\1" pn "${inc}")
    file(READ ${d}/${pn} pc)
    string(REPLACE "${inc}" "${pc}" c "${c}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${d}/${pn})
  endforeach()
  string(REGEX REPLACE "//@[^\n]*\n" "" c "${c}")
  string(APPEND QE_GEMM_SRC_CAT "${label}\n${c}")
endforeach()
string(SHA256 QE_GEMM_SRC_HASH "${QE_GEMM_SRC_CAT}")
string(SUBSTRING "${QE_GEMM_SRC_HASH}" 0 16 QE_GEMM_SRC_HASH)
set(QE_GEMM_SRC_CAT "")
set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/common/kernels/gemm.cu APPEND PROPERTY COMPILE_DEFINITIONS
             QE_GEMM_SRC_HASH="${QE_GEMM_SRC_HASH}")
# Qwen3.8-27B engine (src/models/q27/, AGENTS.md there): the engine TUs + ${KERNELS}
set(QE_Q27_SRC src/models/q27/capi.cpp src/models/q27/config.cpp src/models/q27/engine_worker.cpp src/models/q27/drafter.cpp
               src/models/q27/engine.cpp)
add_library(qengine SHARED ${KERNELS} ${QE_Q27_SRC} src/common/load_safetensors.cpp src/common/build_id.cpp)
target_include_directories(qengine PUBLIC src)
target_include_directories(qengine PRIVATE ${CMAKE_BINARY_DIR}/gen)
target_link_libraries(qengine PUBLIC CUDA::cudart CUDA::cuda_driver)
add_dependencies(qengine qe_build_id)  # qe_build.txt next to the library is current when it is linked
if(WIN32)  # [win] 27B engine DLL: the POSIX shims linked in, the C API exported, psapi (as the Flash-Next / Qwen4 targets)
  target_sources(qengine PRIVATE ${QE_WIN_SRC})
  set_target_properties(qengine PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
  target_link_libraries(qengine PRIVATE psapi)
endif()

# Qwen3.8-Flash-Next engine (preview)
# kernels + safetensors without the 27B engine / C API (libqflash must not export libqengine's qe_* symbols)
add_library(qkernels OBJECT ${KERNELS} src/common/load_safetensors.cpp ${QE_WIN_SRC})
target_include_directories(qkernels PUBLIC src)
add_executable(qe_w8q src/tools/qe_w8q.cu src/common/build_id.cpp $<TARGET_OBJECTS:qkernels>)
add_dependencies(qe_w8q qe_build_id)
target_include_directories(qe_w8q PRIVATE ${CMAKE_BINARY_DIR}/gen)  # INT8 g128 of a bf16 matrix with the engine kernel (convert_flash_next.py --int8)
target_include_directories(qe_w8q PRIVATE src)
target_link_libraries(qe_w8q PRIVATE CUDA::cudart CUDA::cuda_driver)
# [r5.3] Flash-Next (qfn_obj) and Qwen4-35B-A3B (qwen4_obj: the same sources with QE_Q35=1, src/models/qwen4/config.h
# + the QE_Q35 branches of src/models/qfn/): each variant's engine sources compile ONCE
# into an OBJECT library (position independent), and its runner and its C API library (server/qe_capi.h tier 0) link
# the same objects, so their device code is identical by construction. Only main.cpp / capi.cpp are per target.
set(QE_QFN_ENGINE_SRC src/models/qfn/engine.cu src/models/qfn/kv_seq.cu src/models/qfn/exchange_pp.cpp
                      src/models/qfn/load_probe.cu src/common/build_id.cpp)
add_library(qfn_obj OBJECT ${QE_QFN_ENGINE_SRC})
add_library(qwen4_obj OBJECT ${QE_QFN_ENGINE_SRC})
target_compile_definitions(qwen4_obj PRIVATE QE_Q35=1)
add_executable(flash_run src/models/qfn/main.cpp $<TARGET_OBJECTS:qfn_obj> $<TARGET_OBJECTS:qkernels>)
add_library(qflash SHARED src/models/qfn/capi.cpp $<TARGET_OBJECTS:qfn_obj> $<TARGET_OBJECTS:qkernels>)
add_executable(flash_run_q35 src/models/qfn/main.cpp $<TARGET_OBJECTS:qwen4_obj> $<TARGET_OBJECTS:qkernels>)
add_library(qflash_q35 SHARED src/models/qfn/capi.cpp $<TARGET_OBJECTS:qwen4_obj> $<TARGET_OBJECTS:qkernels>)
target_compile_definitions(flash_run_q35 PRIVATE QE_Q35=1)
target_compile_definitions(qflash_q35 PRIVATE QE_Q35=1)
foreach(t qfn_obj qwen4_obj flash_run qflash flash_run_q35 qflash_q35)
  target_include_directories(${t} PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(${t} PRIVATE CUDA::cudart CUDA::cuda_driver)
  add_dependencies(${t} qe_build_id)
endforeach()
if(WIN32)  # [win] the C API of the DLLs exported (a shared object exports everything on Linux), psapi
  foreach(t flash_run qflash flash_run_q35 qflash_q35)
    set_target_properties(${t} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_link_libraries(${t} PRIVATE psapi)
  endforeach()
endif()

# [win] Mistral 5 Nano: qmistral5.dll (3 cards), qmistral5_2.dll, qmistral5_4.dll (2, 4 cards), its own flags in its directory scope (no fast
# math); Muse Glimmer 1.5: qglimmer.dll. Not in `all`. Linux builds them with src/models/<model>/build.sh
if(WIN32)
  add_subdirectory(src/models/mistral5)
  add_subdirectory(src/models/glimmer)
endif()

# DeepSeek-V4.1-Flash engine (dsv4_run, libqdsv4.so): its own flags (sm_86, no fast math) in its directory scope;
# not in `all` (`--target dsv4_run qdsv4`, or src/models/dsv4/build.sh -> build_dsv4/). Linux only.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/models/dsv4/CMakeLists.txt AND NOT WIN32)
  add_subdirectory(src/models/dsv4)
endif()

# CPU unit tests (no GPU): ctest. (issue #92) Not here: page_out_unit (needs a path on a real disk file system and
# src/common/load_safetensors.cpp: run by hand), gptoss_capi_unit (links the gpt-oss C API, built by src/models/gptoss/build.sh, not CMake)
enable_testing()
foreach(t comm_rule_unit drv_gate_unit xchg_seq_unit sample_rng_unit archive_order_unit pool_order_unit slot_policy_unit kv_disk_unit disk_eager_unit qfn_pp_plan_unit load_drop_unit host_pressure_unit w4_layout_unit
          env_unit graph_oom_unit guard_rule_unit host_budget_unit kv_evict_unit q8_layout_unit disk_tier_plan_unit disk_tier_ram_unit
          ngram_rowcache_unit lk_budget_unit ring_fuzz_unit gemm_tune_key_unit ec_seed_unit qtypes_unit kv_place_unit smem_limit_unit
          dsv4_vguard_unit dsv4_plan_unit dsv4_vision_rows_unit mistral5_layout_unit lookup_host_unit mistral5_lookup_unit mistral5_jobs_summary_unit mistral5_pin_plan_unit mistral5_start_plan_unit mistral5_links_unit mistral5_own_plan_unit mtp_k_unit
          glimmer_pool_unit glimmer_order_unit glimmer_cards_unit glimmer_store_unit glimmer_vision_unit glimmer_basis_unit glimmer_exit_unit glimmer_together_unit glimmer_stream_unit)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/${t}.cpp)  # the Docker build stage has no tests/
    add_executable(${t} tests/${t}.cpp)
    target_include_directories(${t} PRIVATE src)
    add_test(NAME ${t} COMMAND ${t})
    if(t STREQUAL load_drop_unit OR t STREQUAL w4_layout_unit)
      target_sources(${t} PRIVATE src/common/load_safetensors.cpp)
    endif()
    if(t STREQUAL glimmer_store_unit)  # the conversations of Muse Glimmer over a mock engine
      target_sources(${t} PRIVATE src/models/glimmer/capi_srv.cpp)
    endif()
    if(t STREQUAL glimmer_basis_unit)  # the basis of its drafts' screen
      target_sources(${t} PRIVATE src/models/glimmer/drafter_basis.cpp)
    endif()
    # ([disk-tier-r45fix] review N7: the disk-tier units start std::threads too)
    # ([q4-two-small-r2fix] qfn_pp_plan_unit: the two-rank gate rows; [q4-two-small-r3] disk_tier_plan_unit: the ranks' meeting)
    if(t STREQUAL kv_disk_unit OR t STREQUAL drv_gate_unit OR t STREQUAL host_pressure_unit OR t STREQUAL disk_tier_ram_unit OR
       t STREQUAL ngram_rowcache_unit OR t STREQUAL qfn_pp_plan_unit OR t STREQUAL disk_tier_plan_unit OR t STREQUAL mistral5_pin_plan_unit OR
       t STREQUAL glimmer_store_unit OR t STREQUAL glimmer_cards_unit OR t STREQUAL glimmer_vision_unit OR t STREQUAL glimmer_exit_unit)
      find_package(Threads REQUIRED)
      target_link_libraries(${t} PRIVATE Threads::Threads)
    endif()
  endif()
endforeach()
# FLASH_PAR=pp: the micro-batches a prompt queued against a pool top that rises before they run [pause-room]. The pool and
# queue functions come from the engine's sources (they need CUDA there), the workers are stubs.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/qfn_pause_room_unit.cpp)
  include(${CMAKE_CURRENT_SOURCE_DIR}/tests/extract_src.cmake)
  set(x ${CMAKE_CURRENT_BINARY_DIR}/pause_room)
  file(REMOVE_RECURSE ${x})
  file(MAKE_DIRECTORY ${x})
  set(q src/models/qfn)
  extract_src(${x}/batch.inc ${q}/engine.h "    int pf_batch(long long ctx_end = 0) const {" "    mutable bool al_said_")
  extract_src(${x}/check.inc ${q}/prefill_batch_cp.cuh "    CHECK(!al_want_ || al_room(pos + ctx_off_ + n)" "    static const bool pft_host")
  extract_src(${x}/room.inc ${q}/load.cuh "size_t Worker::kv_bound_rows(" "__global__ void k_csum")
  extract_src(${x}/pool.inc ${q}/capi_kv.inc "    int periods_for(int tokens) const {" "    // ")
  extract_src(${x}/pool.inc ${q}/capi_kv.inc "    void refresh_np() {" "    void update_top() {")
  extract_src(${x}/pool.inc ${q}/capi_kv.inc "    void update_top() {" "\n    }\n")
  file(APPEND ${x}/pool.inc "    }\n")
  extract_src(${x}/pool.inc ${q}/capi_kv.inc "    int find_gap(int need, int skip) const {" "\n    }\n")
  file(APPEND ${x}/pool.inc "    }\n")
  extract_src(${x}/pool.inc ${q}/capi_kv.inc "    bool ensure_region(int s, int tokens, const std::vector<int>& protect = {}) {" "\n    }\n")
  file(APPEND ${x}/pool.inc "    }\n")
  extract_src(${x}/pool.inc ${q}/capi_kv_preempt.inc "    int floor_of(const Slot& q) const {" "    // slot v leaves the pool")
  extract_src(${x}/pool.inc ${q}/capi_kv_preempt.inc "    bool unpause_slot(int v, const std::vector<int>& protect) {" "    // a slot paused with a context too long")
  extract_src(${x}/job.inc ${q}/exchange_pp.h "    struct SrvJob {" "    // queue the job's micro-batches")
  extract_src(${x}/job.inc ${q}/exchange_pp.h "    int srv_cap(" "    // decode: ")
  extract_src(${x}/queue.inc ${q}/exchange_pp.cpp "int PpEngine::srv_cap(" "void PpEngine::srv_kick() {")
  extract_src(${x}/cuts.inc ${q}/capi_pp.inc "    const int cap = pp.srv_cap(" "    if (snap) {  // the checkpoints at batch ends")
  extract_src(${x}/finish.inc ${q}/capi_pp.inc "static void ppb_finish(FE* e, FE::Pf& pf) {" "// qe_prefill_more_slot / qe_prefill_multi in mode B")
  extract_src(${x}/fail.inc ${q}/capi_kv.inc "    void fail_slot(" "    // [q4-archive-nan] a prompt whose prefill faulted")
  extract_src(${x}/release.inc ${q}/capi_step.inc "    if (ppb_row == -2 && !q.fault) {" "    if (q.conv) {  // last use:")
  add_executable(qfn_pause_room_unit tests/qfn_pause_room_unit.cpp)
  target_include_directories(qfn_pause_room_unit PRIVATE ${x})
  add_test(NAME qfn_pause_room_unit COMMAND qfn_pause_room_unit)
endif()
# [pause-room] a slot paused and released while its prefill is still queued; the test replays the queue,
# the release and the finish pieces on the CPU (no card)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/pause_room_unit.cpp)
  include(${CMAKE_CURRENT_SOURCE_DIR}/tests/extract_src.cmake)
  set(x ${CMAKE_CURRENT_BINARY_DIR}/pause_room_race)
  file(REMOVE_RECURSE ${x})
  file(MAKE_DIRECTORY ${x})
  set(q src/models/qfn)
  extract_src(${x}/job.inc ${q}/exchange_pp.h "    struct SrvJob {" "    // queue the job's micro-batches")
  extract_src(${x}/finish.inc ${q}/capi_pp.inc "static void ppb_finish(FE* e, FE::Pf& pf) {" "// qe_prefill_more_slot / qe_prefill_multi in mode B")
  extract_src(${x}/release.inc ${q}/capi_step.inc "void qe_release(void* p, int slot) {" "    if (ppb_row >= 0 && e->log)")
  extract_src(${x}/finish_slot.inc ${q}/capi_prefill.inc "int qe_start_finish_slot(void* p, int slot) {\n    FE* e = (FE*)p;\n    FE::Pf* pp = e->pf_of(slot);\n    if (!pp) return -1;\n    auto& pf = *pp;" "    if (pf.i < pf.n) qe_prefill_more_slot")
  extract_src(${x}/finish_slot.inc ${q}/capi_prefill.inc "    if (pf.pp_no_room) {" "    if (nf) {")
  add_executable(pause_room_unit tests/pause_room_unit.cpp)
  target_include_directories(pause_room_unit PRIVATE ${x})
  add_test(NAME pause_room_unit COMMAND pause_room_unit)
endif()
# the prompt products of Muse Glimmer, the kernel's own source as fibers on the CPU, with a race check (tests/cuda_host): g++ on x86-64 only
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/glimmer_chunk_host.cpp AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT WIN32)
  find_package(Threads REQUIRED)
  add_executable(glimmer_chunk_host tests/glimmer_chunk_host.cpp)
  target_include_directories(glimmer_chunk_host PRIVATE tests/cuda_host)
  target_compile_options(glimmer_chunk_host PRIVATE -O1 -g -w -fno-pie -mf16c -mfma -ffp-contract=off -fsanitize=kernel-address "SHELL:--param asan-instrumentation-with-call-threshold=0"
                         "SHELL:--param asan-stack=0" "SHELL:--param asan-globals=0")
  target_link_options(glimmer_chunk_host PRIVATE -no-pie)
  target_link_libraries(glimmer_chunk_host PRIVATE Threads::Threads)
  add_test(NAME glimmer_chunk_host COMMAND glimmer_chunk_host)
endif()
# its attention, the same way
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/glimmer_att_host.cpp AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT WIN32)
  add_executable(glimmer_att_host tests/glimmer_att_host.cpp)
  target_include_directories(glimmer_att_host PRIVATE tests/cuda_host)
  target_compile_options(glimmer_att_host PRIVATE -O2 -g -w -fno-pie -mf16c -mfma -ffp-contract=off -fsanitize=kernel-address "SHELL:--param asan-instrumentation-with-call-threshold=0"
                         "SHELL:--param asan-stack=0" "SHELL:--param asan-globals=0")
  target_link_options(glimmer_att_host PRIVATE -no-pie)
  find_package(Threads REQUIRED)
  target_link_libraries(glimmer_att_host PRIVATE Threads::Threads)
  add_test(NAME glimmer_att_host COMMAND glimmer_att_host)
endif()
# the window attention of small rounds (k_winzero with its plan) against that attention, the same way
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/glimmer_winzero_host.cpp AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT WIN32)
  add_executable(glimmer_winzero_host tests/glimmer_winzero_host.cpp)
  target_include_directories(glimmer_winzero_host PRIVATE tests/cuda_host)
  target_compile_options(glimmer_winzero_host PRIVATE -O2 -g -w -fno-pie -mf16c -mfma -ffp-contract=off -fsanitize=kernel-address "SHELL:--param asan-instrumentation-with-call-threshold=0"
                         "SHELL:--param asan-stack=0" "SHELL:--param asan-globals=0")
  target_link_options(glimmer_winzero_host PRIVATE -no-pie)
  find_package(Threads REQUIRED)
  target_link_libraries(glimmer_winzero_host PRIVATE Threads::Threads)
  add_test(NAME glimmer_winzero_host COMMAND glimmer_winzero_host)
endif()
# P2P or host memory for the Mistral 5 prompts: the file of the start-up cache (comm_cache.h needs the CUDA headers and runtime library, the test no card) [m5-link-choice]
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_links_cache_unit.cpp AND NOT WIN32)
  add_executable(mistral5_links_cache_unit tests/mistral5_links_cache_unit.cpp)
  target_include_directories(mistral5_links_cache_unit PRIVATE src)
  target_link_libraries(mistral5_links_cache_unit PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})  # (not the driver's library: the test stage of the Docker image has none)
  add_test(NAME mistral5_links_cache_unit COMMAND mistral5_links_cache_unit)
endif()
# the same layouts for the Mistral 5 builds of two and of four cards (M5_NG, build_mistral5_2, build_mistral5_4)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_layout_unit.cpp)
  foreach(ng 1 2 4)
    add_executable(mistral5_layout_${ng}c_unit tests/mistral5_layout_unit.cpp)
    target_include_directories(mistral5_layout_${ng}c_unit PRIVATE src)
    target_compile_definitions(mistral5_layout_${ng}c_unit PRIVATE M5_NG=${ng})
    add_test(NAME mistral5_layout_${ng}c_unit COMMAND mistral5_layout_${ng}c_unit)
  endforeach()
endif()
# which card holds a position, the uneven split and its pool [m5-uneven-index]
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_uneven_unit.cpp)
  foreach(ng 3 1 2 4)
    add_executable(mistral5_uneven_${ng}c_unit tests/mistral5_uneven_unit.cpp)
    target_include_directories(mistral5_uneven_${ng}c_unit PRIVATE src/models/mistral5)
    target_compile_definitions(mistral5_uneven_${ng}c_unit PRIVATE M5_NG=${ng})
    add_test(NAME mistral5_uneven_${ng}c_unit COMMAND mistral5_uneven_${ng}c_unit)
  endforeach()
endif()
# Mistral 5 on one card: the places of the routed experts (slots, homes, the table) [m5-one-card]
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_place_unit.cpp)
  add_executable(mistral5_place_unit tests/mistral5_place_unit.cpp)
  target_include_directories(mistral5_place_unit PRIVATE src/models/mistral5)
  add_test(NAME mistral5_place_unit COMMAND mistral5_place_unit)
endif()
# Mistral 5 on one card: which experts of a prompt block the CPU lane takes [m5-1c-lane]
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_lane_pick_unit.cpp)
  add_executable(mistral5_lane_pick_unit tests/mistral5_lane_pick_unit.cpp)
  target_include_directories(mistral5_lane_pick_unit PRIVATE src/models/mistral5)
  add_test(NAME mistral5_lane_pick_unit COMMAND mistral5_lane_pick_unit)
endif()
# Mistral 5 on one card: a layer's experts copied ahead of it in prompt chunks, the order of the two streams [m5-1c-stage]
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_stage_unit.cpp)
  add_executable(mistral5_stage_unit tests/mistral5_stage_unit.cpp)
  target_include_directories(mistral5_stage_unit PRIVATE src/models/mistral5)
  add_test(NAME mistral5_stage_unit COMMAND mistral5_stage_unit)
endif()
# Mistral 5 on one card: the lane of a step (a whole use of an expert as the card stores it), and the exchange's placer with that lane on a stand-in for card and driver
# (review 12-23: ctest ran neither, and no test compiled the placer). Linux only: threads' affinity, fork [m5-one-card]
if(NOT WIN32 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_lane_step_unit.cpp)
  find_package(Threads REQUIRED)
  add_executable(mistral5_lane_step_unit tests/mistral5_lane_step_unit.cpp src/models/mistral5/moe_lane_step.cpp src/models/mistral5/moe_lane.cpp)
  target_include_directories(mistral5_lane_step_unit PRIVATE src/models/mistral5)
  target_compile_options(mistral5_lane_step_unit PRIVATE -ffp-contract=off)
  target_link_libraries(mistral5_lane_step_unit PRIVATE Threads::Threads)
  add_test(NAME mistral5_lane_step_unit COMMAND mistral5_lane_step_unit)
  add_executable(mistral5_swap_unit tests/mistral5_swap_unit.cpp)
  target_include_directories(mistral5_swap_unit PRIVATE src/models/mistral5)
  add_test(NAME mistral5_swap_unit COMMAND mistral5_swap_unit)
  add_executable(mistral5_placer_mock tests/mistral5_placer_mock.cpp src/models/mistral5/moe_lane_step.cpp src/models/mistral5/moe_lane.cpp)
  target_include_directories(mistral5_placer_mock PRIVATE src/models/mistral5 src)
  target_compile_definitions(mistral5_placer_mock PRIVATE M5_NG=1)
  target_compile_options(mistral5_placer_mock PRIVATE -ffp-contract=off -w)
  target_link_libraries(mistral5_placer_mock PRIVATE Threads::Threads)
  # minutes, so only with the checks of a release: ctest -C release -R mistral5_placer_mock
  add_test(NAME mistral5_placer_mock COMMAND mistral5_placer_mock CONFIGURATIONS release)
  # the host's request for the card's activations (Impl::lane_act, step_lane.cuh as it is) against a thread that plays the waiting sums: two layers of a step never get each other's answer
  add_executable(mistral5_lane_act_unit tests/mistral5_lane_act_unit.cpp)
  target_include_directories(mistral5_lane_act_unit PRIVATE src/models/mistral5)
  target_link_libraries(mistral5_lane_act_unit PRIVATE Threads::Threads)
  add_test(NAME mistral5_lane_act_unit COMMAND mistral5_lane_act_unit)
endif()
# Mistral 5 on one card: the start plan (slots for the routed experts, pinned host RAM) for cards of 24, 16 and 12 GB [m5-one-card]
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_one_plan_unit.cpp)
  add_executable(mistral5_one_plan_unit tests/mistral5_one_plan_unit.cpp)
  target_include_directories(mistral5_one_plan_unit PRIVATE src/models/mistral5)
  add_test(NAME mistral5_one_plan_unit COMMAND mistral5_one_plan_unit)
endif()
# Mistral 5: experts in host RAM in prompt chunks, the order of their units and how many come ahead [m5-2c-order]
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_cold_unit.cpp)
  foreach(ng 1 2 3 4)
    add_executable(mistral5_cold_${ng}c_unit tests/mistral5_cold_unit.cpp)
    target_include_directories(mistral5_cold_${ng}c_unit PRIVATE src/models/mistral5)
    target_compile_definitions(mistral5_cold_${ng}c_unit PRIVATE M5_NG=${ng})
    find_package(Threads REQUIRED)
    target_link_libraries(mistral5_cold_${ng}c_unit PRIVATE Threads::Threads)
    add_test(NAME mistral5_cold_${ng}c_unit COMMAND mistral5_cold_${ng}c_unit)
  endforeach()
endif()
# packed 4-bit K/V rows of DeepSeek (DSV4_KV_PACKED): the functions its kernels call, on the CPU; needs only the CUDA headers
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/dsv4_kvpack_unit.cpp AND NOT WIN32)
  add_executable(dsv4_kvpack_unit tests/dsv4_kvpack_unit.cpp)
  target_include_directories(dsv4_kvpack_unit PRIVATE src)
  target_include_directories(dsv4_kvpack_unit SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  add_test(NAME dsv4_kvpack_unit COMMAND dsv4_kvpack_unit)
endif()
# Mistral 5: the CPU lane for experts of a prompt in host RAM, every form of this CPU against the scalar one, the flags, the ready word, planted faults [m5-cpu-lane]
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_cpu_lane_unit.cpp)
  add_executable(mistral5_cpu_lane_unit tests/mistral5_cpu_lane_unit.cpp src/models/mistral5/moe_lane.cpp)
  target_include_directories(mistral5_cpu_lane_unit PRIVATE src/models/mistral5)
  if(NOT MSVC)
    set_source_files_properties(src/models/mistral5/moe_lane.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  find_package(Threads REQUIRED)
  target_link_libraries(mistral5_cpu_lane_unit PRIVATE Threads::Threads)
  add_test(NAME mistral5_cpu_lane_unit COMMAND mistral5_cpu_lane_unit)
endif()
# [r5-qtypes] the weight-format table: C++ = its Python twin (tools/qformats/qtypes.py) and the tools/dsv4 GGUF tables;
# built only where both test files are present
if(TARGET qtypes_unit AND NOT WIN32 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qtypes.py)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_test(NAME qtypes_twin COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qtypes.py --table-only
             --bin $<TARGET_FILE:qtypes_unit>)
  endif()
endif()

# event order of the Mistral 5 prefill, replayed from the host code (H1)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_events_test.py AND NOT WIN32)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_test(NAME mistral5_events COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_events_test.py)
    add_test(NAME mistral5_events_4c COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_events_test.py --cards 4)
    add_test(NAME mistral5_events_2c COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_events_test.py --cards 2)
    add_test(NAME mistral5_ng_arms COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_ng_arms_test.py)
    add_test(NAME mistral5_cards_lib COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mistral5_cards_lib_test.py)
    foreach(t mistral5_events mistral5_events_2c mistral5_events_4c mistral5_ng_arms mistral5_cards_lib)
      add_custom_target(${t})   # nothing to build, but CONTRIBUTING.md and the Docker test stage build every ctest name as a target
    endforeach()
  endif()
endif()

# DSV4 3-tier CPU ISA dispatch and AVX-512BW kernel bit-exactness (no GPU, no libcuda).
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/dsv4_skx_unit.cpp AND NOT WIN32 AND TARGET dsv4_lane_skx)
  find_package(Threads REQUIRED)
  add_executable(dsv4_skx_unit tests/dsv4_skx_unit.cpp src/models/dsv4/tier_lane.cpp
                 $<TARGET_OBJECTS:dsv4_lane_avx512> $<TARGET_OBJECTS:dsv4_lane_skx> $<TARGET_OBJECTS:dsv4_lane_avx2>)
  target_include_directories(dsv4_skx_unit PRIVATE src ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_options(dsv4_skx_unit PRIVATE -O3)
  target_link_libraries(dsv4_skx_unit PRIVATE Threads::Threads)
  add_test(NAME dsv4_skx_unit COMMAND dsv4_skx_unit)
endif()

# [dyn-slots-r3fix] (dyn_slots_r3_review L9) qe_vmm::Range on a real card (src/common/memory_vmm.h); exit 77 = skipped without a CUDA card.
# Not on Windows (the 2.1 Windows build stays as it was; lazy slot memory is off there)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/vmm_range_unit.cpp AND NOT WIN32)
  add_executable(vmm_range_unit tests/vmm_range_unit.cpp)
  target_include_directories(vmm_range_unit PRIVATE src)
  target_link_libraries(vmm_range_unit PRIVATE CUDA::cudart CUDA::cuda_driver)
  add_test(NAME vmm_range_unit COMMAND vmm_range_unit)
  set_tests_properties(vmm_range_unit PROPERTIES SKIP_RETURN_CODE 77)
endif()

# [pr97-vmm-peer] (PR #97) memory of one card alone and access for single peers (src/common/memory_own.h) over a driver in the test: no card, no
# CUDA library. Not on Windows (the CUDA headers import their functions there)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/vmm_own_unit.cpp AND NOT WIN32)
  add_executable(vmm_own_unit tests/vmm_own_unit.cpp)
  target_include_directories(vmm_own_unit PRIVATE src ${CUDAToolkit_INCLUDE_DIRS})
  add_test(NAME vmm_own_unit COMMAND vmm_own_unit)
endif()

# (issue #157) the QSA partial combine k_qsa_comb2_ll with 2..8 ranks on one card (exchange arrays raised to 8 ranks
# by QE_XCHG_RANKS, this target only); exit 77 = skipped without a CUDA card. Not on Windows (no QFN tests there)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/xchg_ranks_unit.cu AND NOT WIN32)
  add_executable(xchg_ranks_unit tests/xchg_ranks_unit.cu src/common/kernels/watchdog.cu)
  target_include_directories(xchg_ranks_unit PRIVATE src)
  target_compile_definitions(xchg_ranks_unit PRIVATE QE_XCHG_RANKS=8)
  target_link_libraries(xchg_ranks_unit PRIVATE CUDA::cudart)
  add_test(NAME xchg_ranks_unit COMMAND xchg_ranks_unit)
  set_tests_properties(xchg_ranks_unit PROPERTIES SKIP_RETURN_CODE 77)
endif()

# QFN steering kernels (k_steer, steering fused into k_hc_mid_dec) vs a CPU reference on one card; built and run by
# ctest so it cannot rot unseen again (it stopped compiling in the R5 / q27 moves); exit 77 = skipped without a CUDA card
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_steer_unit.cu AND NOT WIN32)
  add_executable(flash_steer_unit tests/flash_steer_unit.cu src/common/kernels/watchdog.cu)
  target_include_directories(flash_steer_unit PRIVATE src)
  target_link_libraries(flash_steer_unit PRIVATE CUDA::cudart)
  add_test(NAME flash_steer_unit COMMAND flash_steer_unit)
  set_tests_properties(flash_steer_unit PROPERTIES SKIP_RETURN_CODE 77)
endif()

# [d8-tests] regression tests of the q27-rows review fixes (H1 stale XH, M1 grid clamp, L3 GLU width) and the gemm_d8
# basics, on a real card (links the 27B engine: Worker::mm4); exit 77 = skipped without a CUDA card
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/d8_unit.cpp)
  add_executable(d8_unit tests/d8_unit.cpp)
  target_include_directories(d8_unit PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(d8_unit PRIVATE qengine CUDA::cudart CUDA::cuda_driver)
  add_test(NAME d8_unit COMMAND d8_unit)
  set_tests_properties(d8_unit PROPERTIES SKIP_RETURN_CODE 77)
endif()

# GLM-5.3-Flash engine; only where src/models/glm is present
# [win] not on Windows: GCC-only flags (-mtune), cuBLAS not in the Windows toolkit set, no Windows GLM target
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/models/glm/engine.cu AND NOT WIN32)
  find_package(CUDAToolkit REQUIRED COMPONENTS cublas)
  # [glm-rel-isa] portable CPU lane: no -march anywhere (plain x86-64); the lane kernels (tier_lane_isa.cpp) are built
  # twice, AVX-512 (the Zen 4 set) and AVX2 (x86-64-v3), picked at lane start from cpuid (GLM_CPU_ISA=avx2 forces AVX2);
  # -mtune never changes the ISA
  foreach(isa avx512 avx2)
    add_library(glm_cpu_${isa} OBJECT src/models/glm/tier_lane_isa.cpp)
    target_include_directories(glm_cpu_${isa} PRIVATE src)
    target_link_libraries(glm_cpu_${isa} PRIVATE CUDA::cudart)
    set_target_properties(glm_cpu_${isa} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(glm_cpu_${isa} PRIVATE -O3 -mtune=znver4)
  endforeach()
  target_compile_definitions(glm_cpu_avx512 PRIVATE GLM_ISA_AVX512=1)
  target_compile_definitions(glm_cpu_avx2 PRIVATE GLM_ISA_AVX512=0)
  add_library(qglm SHARED src/models/glm/engine.cu src/models/glm/kernels.cu src/models/glm/step.cu src/models/glm/exchange_ar.cu src/models/glm/moe_prefill8.cu src/models/glm/prefill_gemm8.cu src/models/glm/tier_lane.cpp $<TARGET_OBJECTS:glm_cpu_avx512> $<TARGET_OBJECTS:glm_cpu_avx2> src/models/glm/load_plan.cpp src/models/glm/capi.cpp src/models/glm/kv_snap.cu src/common/build_id.cpp $<TARGET_OBJECTS:qkernels>)
  target_include_directories(qglm PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  add_dependencies(qglm qe_build_id)
  target_compile_definitions(qglm PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  target_link_libraries(qglm PRIVATE CUDA::cudart CUDA::cuda_driver CUDA::cublas)
  set_source_files_properties(src/models/glm/tier_lane.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mtune=znver4")
endif()
