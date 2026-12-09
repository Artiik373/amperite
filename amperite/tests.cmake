# Amperite's own tests (sources in amperite/tests/), registered at the end of the top CMakeLists.txt by overlay.cmake.
if(NOT BUILD_TESTING)
  return()
endif()
set(_amp_tests ${AMPERITE_ROOT}/tests)

# F8_B128 (block-scaled FP8) grouped experts against double references and the MXFP8 kernels, draft-layer geometry
add_executable(f8b128_expert_parity ${_amp_tests}/kernels/f8b128_expert_parity.cpp)
target_include_directories(f8b128_expert_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(f8b128_expert_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME f8b128_expert_parity COMMAND f8b128_expert_parity)
set_tests_properties(f8b128_expert_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

if(TARGET model_qwen4exp_prefill)
  # the prompt product of FP16 activations and BF16 weights as stored: exact split, real shapes vs a double reference
  add_executable(prefill_bf16_x16_test ${_amp_tests}/models/qwen4exp/prefill/prefill_bf16_x16_test.cpp)
  target_link_libraries(prefill_bf16_x16_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_bf16_x16_test COMMAND prefill_bf16_x16_test)
  set_tests_properties(prefill_bf16_x16_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()

if(TARGET model_qwen4exp_kernels)
  # a synthetic F8_E4M3 PLE table through PleTable against a CPU decode of its codes and one scale
  add_executable(ple_f8_parity ${_amp_tests}/kernels/ple_f8_parity.cpp)
  target_include_directories(ple_f8_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_f8_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_embed_manifest(ple_f8_parity)
  basalt_cpu_test(NAME ple_f8_parity COMMAND ple_f8_parity)
endif()
