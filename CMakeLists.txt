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

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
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
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --pre-include ${QE_WIN_COMPAT_H} -Xcompiler=/bigobj,/Zc:__cplusplus,/Zc:preprocessor,/utf-8")
  set(QE_WIN_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/compat/win/qe_posix_win.cpp)
else()
  set(QE_WIN_SRC)
endif()

file(GLOB KERNELS CONFIGURE_DEPENDS src/kernels/*.cu)
# [gemm-src-key] GEMM tuning table key: a hash of the GEMM sources (gemm.cu and its kernel headers), so builds with the
# same GEMM code reuse one stored table (same tile choices, same greedy text across rebuilds). An edit of these files
# re-runs configure (CMAKE_CONFIGURE_DEPENDS), which recomputes the hash.
# Rule: any local header included by gemm.cu or gemv.cuh that holds kernel code must be listed here, or a kernel change
# keeps the old key and reuses stale choices (env.h / common.h hold no kernel code, so they are left out).
set(QE_GEMM_SRC_FILES src/kernels/gemm.cu src/kernels/gemv.cuh src/kernels/q8_layout.h)
set(QE_GEMM_SRC_CAT "")
foreach(f ${QE_GEMM_SRC_FILES})
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/${f} c)
  string(APPEND QE_GEMM_SRC_CAT "${f}\n${c}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
endforeach()
string(SHA256 QE_GEMM_SRC_HASH "${QE_GEMM_SRC_CAT}")
string(SUBSTRING "${QE_GEMM_SRC_HASH}" 0 16 QE_GEMM_SRC_HASH)
set(QE_GEMM_SRC_CAT "")
set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/gemm.cu APPEND PROPERTY COMPILE_DEFINITIONS
             QE_GEMM_SRC_HASH="${QE_GEMM_SRC_HASH}")
add_library(qengine SHARED ${KERNELS} src/capi.cpp src/config.cpp src/safetensors.cpp src/model.cpp src/dflash.cpp src/engine.cpp src/build_id.cpp)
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
add_library(qkernels OBJECT ${KERNELS} src/safetensors.cpp ${QE_WIN_SRC})
target_include_directories(qkernels PUBLIC src)
add_executable(qe_w8q src/tools/qe_w8q.cu src/build_id.cpp $<TARGET_OBJECTS:qkernels>)
add_dependencies(qe_w8q qe_build_id)
target_include_directories(qe_w8q PRIVATE ${CMAKE_BINARY_DIR}/gen)  # INT8 g128 of a bf16 matrix with the engine kernel (convert_flash_next.py --int8)
target_include_directories(qe_w8q PRIVATE src)
target_link_libraries(qe_w8q PRIVATE CUDA::cudart CUDA::cuda_driver)
add_executable(flash_run src/flash/flash.cu src/flash/plan.cu src/flash/flash_seq.cu src/flash/flash_pp.cpp src/flash/card_probe.cu src/flash/flash_main.cpp src/build_id.cpp $<TARGET_OBJECTS:qkernels>)
target_compile_definitions(flash_run PRIVATE QE_FLASH_WF=1)
target_include_directories(flash_run PRIVATE src)
target_link_libraries(flash_run PRIVATE CUDA::cudart CUDA::cuda_driver)
target_include_directories(flash_run PRIVATE ${CMAKE_BINARY_DIR}/gen)
add_dependencies(flash_run qe_build_id)
# C API of the Flash-Next engine for the server (server/qe_capi.h tier 0)
# [int8] the WF (weight-format) dispatch of the MoE kernels is main's own; the Flash-Next build enables it for INT8
# checkpoints (L.wf 1), the Qwen4 build gets it from QE_Q35
add_library(qflash SHARED src/flash/flash.cu src/flash/plan.cu src/flash/flash_seq.cu src/flash/flash_pp.cpp src/flash/card_probe.cu src/flash/flash_capi.cpp src/build_id.cpp $<TARGET_OBJECTS:qkernels>)
target_compile_definitions(qflash PRIVATE QE_FLASH_WF=1)
target_include_directories(qflash PRIVATE src)
target_link_libraries(qflash PRIVATE CUDA::cudart CUDA::cuda_driver)
target_include_directories(qflash PRIVATE ${CMAKE_BINARY_DIR}/gen)
add_dependencies(qflash qe_build_id)
if(WIN32)  # [win] Flash-Next targets: the C API of the DLL exported, psapi as for the Qwen4 targets below
  foreach(t flash_run qflash)
    set_target_properties(${t} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_link_libraries(${t} PRIVATE psapi)
  endforeach()
endif()
# [qwen4-35b] Qwen4-35B-A3B: the same engine sources compiled with its dims (QE_Q35, src/flash/flash.h); plan.cu too:
# make_plan / plan_groups live there since 574b59d's port and every engine target calls them
add_executable(flash_run_q35 src/flash/flash.cu src/flash/plan.cu src/flash/flash_seq.cu src/flash/flash_pp.cpp src/flash/card_probe.cu src/flash/flash_main.cpp src/build_id.cpp $<TARGET_OBJECTS:qkernels>)
add_library(qflash_q35 SHARED src/flash/flash.cu src/flash/plan.cu src/flash/flash_seq.cu src/flash/flash_pp.cpp src/flash/card_probe.cu src/flash/flash_capi.cpp src/build_id.cpp $<TARGET_OBJECTS:qkernels>)
foreach(t flash_run_q35 qflash_q35)
  target_compile_definitions(${t} PRIVATE QE_Q35=1)
  target_include_directories(${t} PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(${t} PRIVATE CUDA::cudart CUDA::cuda_driver)
  add_dependencies(${t} qe_build_id)
  if(WIN32)  # [win] the C API of the DLL (a shared object exports everything on Linux)
    set_target_properties(${t} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_link_libraries(${t} PRIVATE psapi)
  endif()
endforeach()

# CPU unit tests (no GPU): ctest. (issue #92) Not here: page_out_unit (needs a path on a real disk file system and
# src/safetensors.cpp: run by hand), gptoss_capi_unit (links the gpt-oss C API, built by src/gptoss/build.sh, not CMake)
enable_testing()
foreach(t comm_rule_unit drv_gate_unit xchg_seq_unit sample_rng_unit archive_order_unit pool_order_unit slot_policy_unit kv_disk_unit disk_eager_unit qfn_pp_plan_unit load_drop_unit host_pressure_unit w4_layout_unit
          env_unit graph_oom_unit guard_rule_unit host_budget_unit kv_evict_unit q8_layout_unit disk_tier_plan_unit disk_tier_ram_unit
          ngram_rowcache_unit lk_budget_unit ring_fuzz_unit gemm_tune_key_unit ec_seed_unit flash_checkpoint_unit sidecar_unit
          kvpp_gate_contract_unit conformidade_guards_unit mtp_manifest_contract_unit pp_int8_pricing_unit borrow_tails_unit qfn_int8_slot_down_unit qfn_rank_shared_unit)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/${t}.cpp)  # the Docker build stage has no tests/
    add_executable(${t} tests/${t}.cpp)
    target_include_directories(${t} PRIVATE src)
    if(t STREQUAL kvpp_gate_contract_unit)  # the contract test reads the gated source (see the header of the test)
      target_compile_definitions(${t} PRIVATE QE_FLASH_CAPI_SRC="${CMAKE_CURRENT_SOURCE_DIR}/src/flash/flash_capi.cpp")
    endif()
    if(t STREQUAL qfn_int8_slot_down_unit)
      target_compile_definitions(${t} PRIVATE QE_FLASH_WF=1)
    endif()
    if(t STREQUAL conformidade_guards_unit OR t STREQUAL mtp_manifest_contract_unit OR t STREQUAL pp_int8_pricing_unit OR t STREQUAL borrow_tails_unit)  # the contract tests read the guarded sources (see their headers)
      target_compile_definitions(${t} PRIVATE QE_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src")
    endif()
    add_test(NAME ${t} COMMAND ${t})
    if(t STREQUAL load_drop_unit OR t STREQUAL w4_layout_unit OR t STREQUAL flash_checkpoint_unit)
      target_sources(${t} PRIVATE src/safetensors.cpp)
    endif()
    if(t STREQUAL qfn_int8_slot_down_unit OR t STREQUAL qfn_rank_shared_unit)  # the source contract tests read the guarded sources at run time (see their headers)
      target_compile_definitions(${t} PRIVATE QE_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src")
    endif()
    # ([disk-tier-r45fix] review N7: the disk-tier units start std::threads too)
    # ([q4-two-small-r2fix] qfn_pp_plan_unit: the two-rank gate rows; [q4-two-small-r3] disk_tier_plan_unit: the ranks' meeting)
    if(t STREQUAL kv_disk_unit OR t STREQUAL drv_gate_unit OR t STREQUAL host_pressure_unit OR t STREQUAL disk_tier_ram_unit OR
       t STREQUAL ngram_rowcache_unit OR t STREQUAL qfn_pp_plan_unit OR t STREQUAL disk_tier_plan_unit)
      find_package(Threads REQUIRED)
      target_link_libraries(${t} PRIVATE Threads::Threads)
    endif()
  endif()
endforeach()

# [dyn-slots-r3fix] (dyn_slots_r3_review L9) qe_vmm::Range on a real card (src/vmm_lazy.h); exit 77 = skipped without a CUDA card.
# Not on Windows (the 2.1 Windows build stays as it was; lazy slot memory is off there)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/vmm_range_unit.cpp AND NOT WIN32)
  add_executable(vmm_range_unit tests/vmm_range_unit.cpp)
  target_include_directories(vmm_range_unit PRIVATE src)
  target_link_libraries(vmm_range_unit PRIVATE CUDA::cudart CUDA::cuda_driver)
  add_test(NAME vmm_range_unit COMMAND vmm_range_unit)
  set_tests_properties(vmm_range_unit PROPERTIES SKIP_RETURN_CODE 77)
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

# [qfn-int8-pp2tp3] the INT8 numerics unit (packing mapping after the host offset-binary flip, gemv_w8, the INT8 MoE
# decode legs): needs a CUDA card at run time (exit 77 = skipped without one), compiled always. The Docker test stage
# has no GPU: it builds this target but keeps it out of the ctest run (like vmm_range_unit/d8_unit), so the CPU gate
# stays green and the run is reserved for the GPU window. Links qflash for the host wrappers (tile_w8, gemv_w8).
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_int8_unit.cu AND NOT WIN32)
  add_executable(flash_int8_unit tests/flash_int8_unit.cu)
  target_include_directories(flash_int8_unit PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(flash_int8_unit PRIVATE qflash CUDA::cudart CUDA::cuda_driver)
  add_test(NAME flash_int8_unit COMMAND flash_int8_unit)
  set_tests_properties(flash_int8_unit PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
  # five/six-rank fixture (TP5 / TP6): the uneven head splits, the padded exchange slots and the multi-sender QSA
  # combine (GPU window: exit 77 = fewer cards than ranks, like flash_int8_unit; --ranks 6 runs the six-rank plan)
  add_executable(flash_tp5_unit tests/flash_tp5_unit.cu)
  target_include_directories(flash_tp5_unit PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  target_link_libraries(flash_tp5_unit PRIVATE qflash CUDA::cudart CUDA::cuda_driver)  # make_plan / plan_groups
  add_test(NAME flash_tp5_unit COMMAND flash_tp5_unit)
  set_tests_properties(flash_tp5_unit PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
endif()

# GLM-5.3-Flash engine; only where src/glm is present
# [win] not on Windows: GCC-only flags (-mtune), cuBLAS not in the Windows toolkit set, no Windows GLM target
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/glm/glm.cu AND NOT WIN32)
  find_package(CUDAToolkit REQUIRED COMPONENTS cublas)
  # [glm-rel-isa] portable CPU lane: no -march anywhere (plain x86-64); the lane kernels (glm_cpu_isa.cpp) are built
  # twice, AVX-512 (the Zen 4 set) and AVX2 (x86-64-v3), picked at lane start from cpuid (GLM_CPU_ISA=avx2 forces AVX2);
  # -mtune never changes the ISA
  foreach(isa avx512 avx2)
    add_library(glm_cpu_${isa} OBJECT src/glm/glm_cpu_isa.cpp)
    target_include_directories(glm_cpu_${isa} PRIVATE src)
    target_link_libraries(glm_cpu_${isa} PRIVATE CUDA::cudart)
    set_target_properties(glm_cpu_${isa} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(glm_cpu_${isa} PRIVATE -O3 -mtune=znver4)
  endforeach()
  target_compile_definitions(glm_cpu_avx512 PRIVATE GLM_ISA_AVX512=1)
  target_compile_definitions(glm_cpu_avx2 PRIVATE GLM_ISA_AVX512=0)
  add_library(qglm SHARED src/glm/glm.cu src/glm/glm_kernels.cu src/glm/glm_step.cu src/glm/glm_ar.cu src/glm/glm_moe8.cu src/glm/glm_gemm8.cu src/glm/glm_cpu.cpp $<TARGET_OBJECTS:glm_cpu_avx512> $<TARGET_OBJECTS:glm_cpu_avx2> src/glm/glm_plan.cpp src/glm/glm_capi.cpp src/glm/glm_ckpt.cu src/build_id.cpp $<TARGET_OBJECTS:qkernels>)
  target_include_directories(qglm PRIVATE src ${CMAKE_BINARY_DIR}/gen)
  add_dependencies(qglm qe_build_id)
  target_compile_definitions(qglm PRIVATE GLM_SRC_DIR="${CMAKE_SOURCE_DIR}")
  target_link_libraries(qglm PRIVATE CUDA::cudart CUDA::cuda_driver CUDA::cublas)
  set_source_files_properties(src/glm/glm_cpu.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mtune=znver4")
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_tp5_plan_unit.cu)  # the CPU part of the TP5 / TP6 fixture: the planning
  # rules (make_plan / q_owner / comm_pair_bit / comm_wanted) linked against plan.cu alone - no engine,
  # no CUDA call, no libcuda: a real ctest entry that also passes on a host without any GPU
  add_executable(flash_tp5_plan_unit tests/flash_tp5_plan_unit.cu src/flash/plan.cu)
  target_include_directories(flash_tp5_plan_unit PRIVATE src)
  target_link_libraries(flash_tp5_plan_unit PRIVATE CUDA::cudart)
  add_test(NAME flash_tp5_plan_unit COMMAND flash_tp5_plan_unit)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_q35_plan_unit.cu)  # the same CPU planning sentinel with the QE_Q35
  # dims: plan.cu compiled a second time with -DQE_Q35 (the dims are constexpr in flash.h, so the two configs need
  # their own translation unit) - the guard against an engine target losing plan.cu again, plus the q35 splits
  add_executable(flash_q35_plan_unit tests/flash_q35_plan_unit.cu src/flash/plan.cu)
  target_compile_definitions(flash_q35_plan_unit PRIVATE QE_Q35=1)
  target_include_directories(flash_q35_plan_unit PRIVATE src)
  target_link_libraries(flash_q35_plan_unit PRIVATE CUDA::cudart)
  add_test(NAME flash_q35_plan_unit COMMAND flash_q35_plan_unit)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_ple_route_unit.cu)  # [qfn-ple-w8] the PLE launcher-route sentinel
  # (the INT8 checkpoint dispatches by the loaded W8 pair; the empty W4 was the zero-block launch, invalid argument
  # after ple) plus the ngpu=6 planning rules, 0/7 rejected: no CUDA call, ctest passes without a GPU
  add_executable(flash_ple_route_unit tests/flash_ple_route_unit.cu src/flash/plan.cu)
  target_include_directories(flash_ple_route_unit PRIVATE src)
  target_link_libraries(flash_ple_route_unit PRIVATE CUDA::cudart)
  add_test(NAME flash_ple_route_unit COMMAND flash_ple_route_unit)
endif()
