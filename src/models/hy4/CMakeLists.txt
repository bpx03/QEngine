# Hy4-flash engine (Tencent HY-V4-Flash W8A16 + Engram + DFly2): hy4_run (CLI) and libqhy4.so (server C API),
# added by the top-level CMakeLists.txt (Linux only, not in `all`). Build: `cmake --build <dir> --target hy4_run qhy4`,
# or `bash src/models/hy4/build.sh` (configures and builds <repo>/build_hy4/, where the server looks).
#
# Flags:
# - Multi-arch CUDA SASS + PTX: honors HY4_CUDA_ARCH (if set) -> CMAKE_CUDA_ARCHITECTURES -> 86 (RTX 3090);
#   emits `-gencode=arch=compute_<a>,code=[sm_<a>,compute_<a>]` per target (same as Mistral 5 / top-level CMake);
# - no --use_fast_math (reference numerics need IEEE exp / division), starting from QE_CUDA_FLAGS_USER;
# - -O3 on every object and no -DNDEBUG (host asserts stay);
# - portable baseline x86-64 on tier_lane.cpp (`-mtune=${HY4_CPU_TUNE}`, default `generic`, never `-march=native`):
#   AVX2/FMA/F16C kernels use function-level `__attribute__((target("avx2,fma,f16c")))` with runtime CPUID dispatch;
# - C++20 without GNU extensions; cuBLAS + cuBLASLt; static CUDA runtime; shared OBJECT libraries so hy4_run
#   and libqhy4.so link the exact same objects.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  message(STATUS "QEngine: Hy4 targets skipped: ${CMAKE_CXX_COMPILER} is GCC ${CMAKE_CXX_COMPILER_VERSION}; "
                 "Hy4 needs GCC >= 13")
  return()
endif()
list(GET CUDAToolkit_INCLUDE_DIRS 0 QE_HY4_CUDA_INC)

set(_hy4_archs_raw "")
if(DEFINED HY4_CUDA_ARCH AND NOT "${HY4_CUDA_ARCH}" STREQUAL "")
  set(_hy4_archs_raw "${HY4_CUDA_ARCH}")
elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "" AND
       NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "OFF")
  set(_hy4_archs_raw "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(_hy4_archs_raw "86")
endif()
string(REPLACE "," ";" _hy4_archs_raw "${_hy4_archs_raw}")
string(REPLACE " " ";" _hy4_archs_raw "${_hy4_archs_raw}")
set(_hy4_archs "")
foreach(_a IN LISTS _hy4_archs_raw)
  string(STRIP "${_a}" _a)
  string(REGEX REPLACE "-(real|virtual)$" "" _a "${_a}")
  string(REGEX REPLACE "^(sm_|compute_)" "" _a "${_a}")
  if(_a MATCHES "^[0-9]+$")
    list(APPEND _hy4_archs "${_a}")
  endif()
endforeach()
list(REMOVE_DUPLICATES _hy4_archs)
if(NOT _hy4_archs)
  set(_hy4_archs "86")
endif()
set(QE_HY4_GENCODE "")
foreach(_a IN LISTS _hy4_archs)
  list(APPEND QE_HY4_GENCODE "-gencode=arch=compute_${_a},code=[sm_${_a},compute_${_a}]")
endforeach()

if(NOT DEFINED HY4_CPU_TUNE OR "${HY4_CPU_TUNE}" STREQUAL "")
  set(HY4_CPU_TUNE "generic")
endif()
message(STATUS "QEngine: Hy4 CUDA archs: ${_hy4_archs} (SASS+PTX), CPU_TUNE=${HY4_CPU_TUNE}")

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

set(QE_HY4_COMMON $<$<COMPILE_LANGUAGE:CUDA>:${QE_HY4_GENCODE}> -O3)

add_library(hy4_obj OBJECT
  engine.cu
  engine_plan.cpp
  exchange_comm.cu
  format_q8.cu
  sample.cu
  stubs.cpp
  ../../common/load_safetensors.cpp
  ../../common/kernels/sample.cu
  ../../common/kernels/gemv.cu
  ../../common/kernels/skinny.cu
  ../../common/kernels/gemv_x.cu
)
set_source_files_properties(engine.cu exchange_comm.cu format_q8.cu
  PROPERTIES COMPILE_OPTIONS "-lineinfo;-Xcompiler=-O3")

add_library(hy4_gemm OBJECT ../../common/kernels/gemm.cu)
target_compile_options(hy4_gemm PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${QE_HY4_GENCODE};--expt-relaxed-constexpr;-diag-suppress=549> -O3)

add_library(hy4_lane OBJECT tier_lane.cpp)
target_compile_options(hy4_lane PRIVATE -O3 "-mtune=${HY4_CPU_TUNE}")

set(QE_HY4_OBJS $<TARGET_OBJECTS:hy4_obj> $<TARGET_OBJECTS:hy4_gemm> $<TARGET_OBJECTS:hy4_lane>)

add_executable(hy4_run main.cpp ${QE_HY4_OBJS})
set_target_properties(hy4_run PROPERTIES POSITION_INDEPENDENT_CODE OFF)
add_library(qhy4 SHARED capi.cpp ${QE_HY4_OBJS})
set_target_properties(qhy4 PROPERTIES DEFINE_SYMBOL "")

foreach(t hy4_obj hy4_gemm hy4_lane hy4_run qhy4)
  if(NOT t STREQUAL "hy4_gemm" AND NOT t STREQUAL "hy4_lane")
    target_compile_options(${t} PRIVATE ${QE_HY4_COMMON})
  endif()
  target_include_directories(${t} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${QE_HY4_CUDA_INC}>)
  set_target_properties(${t} PROPERTIES EXCLUDE_FROM_ALL ON)
endforeach()
foreach(t hy4_run qhy4)
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CUDA CUDA_RUNTIME_LIBRARY Static
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
                        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_link_libraries(${t} PRIVATE cublas cublasLt pthread)
  if(TARGET qe_build_id)
    add_dependencies(${t} qe_build_id)
  endif()
endforeach()
