# DSV4 engine (DeepSeek-V4.1-Flash): dsv4_run (CLI) and libqdsv4.so (server C API), added by the top-level
# CMakeLists.txt (Linux only, not in `all`). Build: `cmake --build <dir> --target dsv4_run qdsv4`, or
# `bash src/models/dsv4/build.sh` (configures and builds <repo>/build_dsv4/, where the server and the gates look).
#
# The flags are the ones the former build.sh used and must not change:
# - sm_86 only (`-arch=sm_86`, whatever CMAKE_CUDA_ARCHITECTURES the rest of the tree builds for);
# - no --use_fast_math (the reference numerics need IEEE exp / division), so this directory starts from the user's
#   own CUDA flags, not the top-level ones; `-lineinfo` on engine.cu only;
# - -O3 on every object and no -DNDEBUG (the host asserts stay): the build-type flags are cleared here;
# - no -march: the CPU lane kernels (tier_lane_isa.cpp) are compiled three times, AVX-512 (Zen 4 set),
#   AVX-512BW (Skylake-SP / Cascade Lake, opt-in DSV4_CPU_ISA=skx), and AVX2 (x86-64-v3), each by a target pragma
#   inside the file, picked at run time (cpuid); -mtune never changes the ISA; GCC >= 13;
# - no project-wide defines (QE_CUDA_ARCHS); C++20 without GNU extensions; cuBLAS + cuBLASLt; the CUDA runtime
#   linked static (as the nvcc link did); nvcc runs through cmake/nvcc_repro.sh (the top-level launcher).
# Every source compiles once (OBJECT libraries, position independent); dsv4_run and libqdsv4.so link the same
# objects, only main.cpp / capi.cpp are their own.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  message(STATUS "QEngine: DSV4 targets skipped: ${CMAKE_CXX_COMPILER} is GCC ${CMAKE_CXX_COMPILER_VERSION}; "
                 "the DSV4 CPU kernels need GCC >= 13")
  return()
endif()
list(GET CUDAToolkit_INCLUDE_DIRS 0 QE_DSV4_CUDA_INC)   # the host compiles see the CUDA headers (nvcc's own -I)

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

set(QE_DSV4_COMMON $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_86> -O3)

# the engine: one device TU + sampling + the plain CPU lane, GGUF reader, safetensors reader
add_library(dsv4_obj OBJECT engine.cu tier_lane.cpp load_gguf.cpp ../../common/load_safetensors.cpp sample.cu
                            ../../common/kernels/sample.cu)
set_source_files_properties(engine.cu PROPERTIES COMPILE_OPTIONS "-lineinfo;-Xcompiler=-O3")
# the CPU lane kernels, three tiers (tools/dsv4/isa_check.sh finds them by these target names)
foreach(isa avx512 skx avx2)
  add_library(dsv4_lane_${isa} OBJECT tier_lane_isa.cpp)
endforeach()
target_compile_options(dsv4_lane_avx512 PRIVATE -mtune=znver4)
target_compile_options(dsv4_lane_skx PRIVATE -mtune=skylake-avx512)
target_compile_options(dsv4_lane_avx2 PRIVATE -mtune=znver4)
target_compile_definitions(dsv4_lane_avx512 PRIVATE DSV4_ISA_AVX512=1 DSV4_ISA_SKX=0)
target_compile_definitions(dsv4_lane_skx PRIVATE DSV4_ISA_AVX512=1 DSV4_ISA_SKX=1)
target_compile_definitions(dsv4_lane_avx2 PRIVATE DSV4_ISA_AVX512=0 DSV4_ISA_SKX=0)

set(QE_DSV4_OBJS $<TARGET_OBJECTS:dsv4_obj> $<TARGET_OBJECTS:dsv4_lane_avx512> $<TARGET_OBJECTS:dsv4_lane_skx> $<TARGET_OBJECTS:dsv4_lane_avx2>)
add_executable(dsv4_run main.cpp ${QE_DSV4_OBJS})
set_target_properties(dsv4_run PROPERTIES POSITION_INDEPENDENT_CODE OFF)
add_library(qdsv4 SHARED capi.cpp ${QE_DSV4_OBJS})
set_target_properties(qdsv4 PROPERTIES DEFINE_SYMBOL "")   # no qdsv4_EXPORTS define (the former build had none)

foreach(t dsv4_obj dsv4_lane_avx512 dsv4_lane_skx dsv4_lane_avx2 dsv4_run qdsv4)
  target_compile_options(${t} PRIVATE ${QE_DSV4_COMMON})
  target_include_directories(${t} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${QE_DSV4_CUDA_INC}>)
  set_target_properties(${t} PROPERTIES EXCLUDE_FROM_ALL ON)
endforeach()
foreach(t dsv4_run qdsv4)   # linked as nvcc linked them: static CUDA runtime, -lcublas -lcublasLt -lpthread
  set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CUDA CUDA_RUNTIME_LIBRARY Static
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR} LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_link_libraries(${t} PRIVATE cublas cublasLt pthread)
endforeach()
