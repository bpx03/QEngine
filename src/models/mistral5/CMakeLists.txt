# Mistral 5 Nano on Windows (added by the top-level CMakeLists.txt under if(WIN32)); Linux builds with build.sh, which this file mirrors: qmistral5.dll + m5_run.exe, for 2 to 4 cards alike (one card:
# the server refuses it there unless the library is named by hand, and the engine warns: engine_cards in step.cuh).
# As build.sh: no --use_fast_math (IEEE exp / division), so this directory starts from the user's CUDA flags and adds only the
# Windows shims (QE_WIN_CUDA_FLAGS, src/compat/win). The cards to build for: CMAKE_CUDA_ARCHITECTURES, as the other engines.
set(CMAKE_CUDA_FLAGS "${QE_CUDA_FLAGS_USER} ${QE_WIN_CUDA_FLAGS}")
# moe_lane.cpp: the CPU lane for experts of a prompt in host RAM; MSVC builds its scalar form only (the vector forms need GCC's target pragma)
set(M5_COMMON ${CMAKE_SOURCE_DIR}/src/common/load_safetensors.cpp moe_lane.cpp moe_lane_step.cpp ${QE_WIN_SRC})
# the device files (engine.cu: host code and what does not depend on the number of cards; engine_cardsN.cu: the kernels for N cards), the start-up choice of P2P or host memory (no warnings, as in build.sh) and the
# plain C++ files, once
set(M5_DEVICE engine.cu engine_cards1.cu engine_cards2.cu engine_cards3.cu engine_cards4.cu)
add_library(m5_obj OBJECT EXCLUDE_FROM_ALL ${M5_DEVICE} exchange_comm.cu ${M5_COMMON})
add_executable(m5_run EXCLUDE_FROM_ALL main.cpp $<TARGET_OBJECTS:m5_obj>)
add_library(qmistral5 SHARED EXCLUDE_FROM_ALL capi.cpp capi_srv.cpp capi_cache.cpp $<TARGET_OBJECTS:m5_obj>)
foreach(t m5_obj m5_run qmistral5)
  target_link_libraries(${t} PRIVATE CUDA::cudart CUDA::cuda_driver)
endforeach()
foreach(t m5_run qmistral5)
  target_link_libraries(${t} PRIVATE psapi)
  set_target_properties(${t} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endforeach()
# the C API exported (a shared object exports everything on Linux)
set_target_properties(qmistral5 PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
set_source_files_properties(${M5_DEVICE} PROPERTIES COMPILE_OPTIONS "-lineinfo")
set_source_files_properties(exchange_comm.cu PROPERTIES COMPILE_OPTIONS "-w")
# the host memory of the exchanges on real cards (exit 77 = skipped without one)
if(EXISTS ${CMAKE_SOURCE_DIR}/tests/mistral5_win_host_unit.cpp)
  enable_testing()  # (the top level turns tests on only after this directory)
  add_executable(mistral5_win_host_unit EXCLUDE_FROM_ALL ${CMAKE_SOURCE_DIR}/tests/mistral5_win_host_unit.cpp $<TARGET_OBJECTS:m5_obj>)
  target_include_directories(mistral5_win_host_unit PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(mistral5_win_host_unit PRIVATE CUDA::cudart CUDA::cuda_driver psapi)
  set_target_properties(mistral5_win_host_unit PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  add_test(NAME mistral5_win_host_unit COMMAND mistral5_win_host_unit)
  set_tests_properties(mistral5_win_host_unit PROPERTIES SKIP_RETURN_CODE 77)
endif()
