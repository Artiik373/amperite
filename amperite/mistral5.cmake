# Mistral 5 Nano kernels (Amperite only: no Basalt source is replaced) and their tests. Included from tests.cmake.
include(${AMPERITE_ROOT}/mistral5_kernels.cmake)

# every kernel against its CPU reference at the real geometry, window invariance, microbench lines
add_executable(mistral5_kernels_parity ${_amp_tests}/models/mistral5/kernels_parity.cpp)
target_include_directories(mistral5_kernels_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
set_tests_properties(mistral5_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

# Mistral 5 native-IQ experts and new kernels parity (pack parity runs when a pack path argument is given).
add_executable(mistral5_iq_test ${_amp_tests}/models/mistral5/iq_test.cpp)
target_include_directories(mistral5_iq_test PRIVATE ${AMPERITE_ROOT}/sm86/include ${CMAKE_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(mistral5_iq_test PRIVATE mistral5_kernels kernels kernels_cpu mmq ${_gpu_runtime_target})
basalt_gpu_test(NAME mistral5_iq_test COMMAND mistral5_iq_test)
set_tests_properties(mistral5_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

# the block plan from the release's pattern
add_executable(mistral5_geometry_test ${_amp_tests}/models/mistral5/geometry_test.cpp)
target_include_directories(mistral5_geometry_test PRIVATE ${AMPERITE_ROOT}/sm86/include)
basalt_cpu_test(NAME mistral5_geometry_test COMMAND mistral5_geometry_test)

# compact per-expert slot/arena planning
add_executable(mistral5_compact_memory_test ${_amp_tests}/models/mistral5/compact_memory_test.cpp)
target_include_directories(mistral5_compact_memory_test PRIVATE ${AMPERITE_ROOT}/sm86/include)
basalt_cpu_test(NAME mistral5_compact_memory_test COMMAND mistral5_compact_memory_test)

# CPU AVX2 planar MXFP4 expert parity and microbench
add_executable(mistral5_cpu_experts_test
  ${_amp_tests}/models/mistral5/cpu_experts_test.cpp
  ${AMPERITE_ROOT}/sm86/models/mistral5/cpu_experts.cpp
  ${AMPERITE_ROOT}/sm86/models/mistral5/cpu_experts_vnni.cpp)
if(NOT BASALT_ARM64 AND DEFINED _isa_avx2_flags)
  set_source_files_properties(${AMPERITE_ROOT}/sm86/models/mistral5/cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
endif()
if(NOT BASALT_ARM64 AND DEFINED _isa_avxvnni_flags)
  set_source_files_properties(${AMPERITE_ROOT}/sm86/models/mistral5/cpu_experts_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
endif()
target_include_directories(mistral5_cpu_experts_test PRIVATE ${AMPERITE_ROOT}/sm86/include)
target_link_libraries(mistral5_cpu_experts_test PRIVATE kernels_cpu)
basalt_cpu_test(NAME mistral5_cpu_experts_test COMMAND mistral5_cpu_experts_test)
