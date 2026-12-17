# Mistral 5 Nano kernels (Amperite only: no Basalt source is replaced) and their tests. Included from tests.cmake.
set(_m5 ${AMPERITE_ROOT}/sm86/models/mistral5/kernels)
add_library(mistral5_kernels STATIC
  ${_m5}/wide_residual.cu
  ${_m5}/gdp.cu
  ${_m5}/indexer.cu
  ${_m5}/attention.cu
  ${_m5}/experts.cu
  ${_m5}/linear.cu)
target_include_directories(mistral5_kernels PUBLIC ${AMPERITE_ROOT}/sm86/include PRIVATE ${_m5} ${_gpu_include_directories})
target_link_libraries(mistral5_kernels PUBLIC ${_gpu_runtime_target})

# every kernel against its CPU reference at the real geometry, window invariance, microbench lines
add_executable(mistral5_kernels_parity ${_amp_tests}/models/mistral5/kernels_parity.cpp)
target_include_directories(mistral5_kernels_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
set_tests_properties(mistral5_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

# the block plan from the release's pattern
add_executable(mistral5_geometry_test ${_amp_tests}/models/mistral5/geometry_test.cpp)
target_include_directories(mistral5_geometry_test PRIVATE ${AMPERITE_ROOT}/sm86/include)
basalt_cpu_test(NAME mistral5_geometry_test COMMAND mistral5_geometry_test)
