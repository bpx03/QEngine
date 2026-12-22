# Mistral 5 Flash engine (NemoChonk-Flash-422B-A24B-Preview: MXFP4 MoE + W8A16 trunk + unified 1M KV + MTP):
# m5flash_run (CLI) and libqm5flash.so (server C API), added by the top-level CMakeLists.txt (Linux only, not in `all`).
# Build: `cmake --build <dir> --target m5flash_run qm5flash`, or `bash src/models/mistral5_flash/build.sh`
# (builds <repo>/build_mistral5_flash/, where the server looks).
#
# Portability & numerical rules:
# - Multi-arch CUDA SASS + PTX: honors M5F_CUDA_ARCH -> CMAKE_CUDA_ARCHITECTURES -> 86 (RTX 3090);
#   emits `-gencode=arch=compute_<a>,code=[sm_<a>,compute_<a>]` per target;
# - no --use_fast_math (reference numerics need IEEE exp / division), starting from QE_CUDA_FLAGS_USER;
# - portable baseline x86-64 on tier_lane.cpp (`-O3 -mtune=${M5F_CPU_TUNE}`, default `generic`, never `-march=native`):
#   AVX2/FMA/F16C kernels use function-level `__attribute__((target("avx2,fma,f16c")))` with runtime CPUID dispatch
#   and exact scalar fallback (`M5_CPU_ISA=scalar`);
# - zero `-lcuda` stub link dependency: CUDA VMM driver entry points resolve dynamically at runtime;
# - C++20 without GNU extensions; cuBLAS; shared OBJECT libraries so m5flash_run and libqm5flash.so link identical objects.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  message(STATUS "QEngine: Mistral 5 Flash targets skipped: ${CMAKE_CXX_COMPILER} is GCC ${CMAKE_CXX_COMPILER_VERSION}; "
                 "Mistral 5 Flash needs GCC >= 13")
  return()
endif()
list(GET CUDAToolkit_INCLUDE_DIRS 0 QE_M5F_CUDA_INC)

set(_m5f_archs_raw "")
if(DEFINED M5F_CUDA_ARCH AND NOT "${M5F_CUDA_ARCH}" STREQUAL "")
  set(_m5f_archs_raw "${M5F_CUDA_ARCH}")
elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "" AND
       NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "OFF")
  set(_m5f_archs_raw "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(_m5f_archs_raw "86")
endif()
string(REPLACE "," ";" _m5f_archs_raw "${_m5f_archs_raw}")
string(REPLACE " " ";" _m5f_archs_raw "${_m5f_archs_raw}")
set(_m5f_archs "")
foreach(_a IN LISTS _m5f_archs_raw)
  string(STRIP "${_a}" _a)
  string(REGEX REPLACE "-(real|virtual)$" "" _a "${_a}")
  string(REGEX REPLACE "^(sm_|compute_)" "" _a "${_a}")
  if(_a MATCHES "^[0-9]+$")
    list(APPEND _m5f_archs "${_a}")
  endif()
endforeach()
list(REMOVE_DUPLICATES _m5f_archs)
if(NOT _m5f_archs)
  set(_m5f_archs "86")
endif()
set(QE_M5F_GENCODE "")
foreach(_a IN LISTS _m5f_archs)
  list(APPEND QE_M5F_GENCODE "-gencode=arch=compute_${_a},code=[sm_${_a},compute_${_a}]")
endforeach()

if(NOT DEFINED M5F_CPU_TUNE OR "${M5F_CPU_TUNE}" STREQUAL "")
  set(M5F_CPU_TUNE "generic")
endif()
message(STATUS "QEngine: Mistral 5 Flash CUDA archs: ${_m5f_archs} (SASS+PTX), CPU_TUNE=${M5F_CPU_TUNE}")

set(CMAKE_CUDA_FLAGS "${QE_CUDA_FLAGS_USER}")
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set(CMAKE_CUDA_FLAGS_${cfg} "")
  set(CMAKE_CXX_FLAGS_${cfg} "")
endforeach()
set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS "")
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_ARCHITECTURES OFF)

add_library(m5flash_cu OBJECT
  kernels.cu
  engine.cu
  moe.cu
  format_w8.cu
  attention.cu
)
target_compile_options(m5flash_cu PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${QE_M5F_GENCODE};-lineinfo;--expt-relaxed-constexpr;-Xcompiler=-O3,-mtune=${M5F_CPU_TUNE}>
  -O3)

add_library(m5flash_host OBJECT
  drafter.cpp
  ../../common/load_safetensors.cpp
)
target_compile_options(m5flash_host PRIVATE -O3 "-mtune=${M5F_CPU_TUNE}")

add_library(m5flash_lane OBJECT tier_lane.cpp)
target_compile_options(m5flash_lane PRIVATE -O3 "-mtune=${M5F_CPU_TUNE}")

set(QE_M5F_OBJS $<TARGET_OBJECTS:m5flash_cu> $<TARGET_OBJECTS:m5flash_host> $<TARGET_OBJECTS:m5flash_lane>)

add_executable(m5flash_run main.cpp ${QE_M5F_OBJS})
set_target_properties(m5flash_run PROPERTIES POSITION_INDEPENDENT_CODE OFF)
target_compile_options(m5flash_run PRIVATE -O3 "-mtune=${M5F_CPU_TUNE}")

add_library(qm5flash SHARED capi.cpp ${QE_M5F_OBJS})
set_target_properties(qm5flash PROPERTIES DEFINE_SYMBOL "")
target_compile_options(qm5flash PRIVATE -O3 "-mtune=${M5F_CPU_TUNE}")

foreach(t m5flash_cu m5flash_host m5flash_lane m5flash_run qm5flash)
  target_include_directories(${t} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${QE_M5F_CUDA_INC}>)
  set_target_properties(${t} PROPERTIES EXCLUDE_FROM_ALL ON)
endforeach()

foreach(t m5flash_run qm5flash)
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CUDA CUDA_RUNTIME_LIBRARY Static
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
                        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_link_libraries(${t} PRIVATE cublas pthread)
  if(TARGET qe_build_id)
    add_dependencies(${t} qe_build_id)
  endif()
endforeach()
