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

# D1: per-segment LRU cache in Tokenizer::encode_plain (bit-identical + speedup)
if(TARGET tokenizer)
  add_executable(tokenizer_seg_lru_test ${_amp_tests}/program/tokenizer_seg_lru_test.cpp)
  target_link_libraries(tokenizer_seg_lru_test PRIVATE tokenizer)
  basalt_cpu_test(NAME tokenizer_seg_lru_test COMMAND tokenizer_seg_lru_test)
  add_executable(pretok_tekken_test ${_amp_tests}/program/pretok_tekken_test.cpp)
  target_link_libraries(pretok_tekken_test PRIVATE tokenizer)
  basalt_cpu_test(NAME pretok_tekken_test COMMAND pretok_tekken_test)
endif()

# A1: shadow-view suffix drafter (JSON/diff) + BurstEdit predicted-output AIMD cursor
if(TARGET spec)
  add_executable(suffix_shadow_burst_test ${_amp_tests}/spec/suffix_shadow_burst_test.cpp)
  target_link_libraries(suffix_shadow_burst_test PRIVATE spec)
  basalt_cpu_test(NAME suffix_shadow_burst_test COMMAND suffix_shadow_burst_test)
endif()

# A2: in-graph verify truncation via MoE routing masking (GPU parity)
add_executable(verify_moe_mask_parity ${_amp_tests}/kernels/verify_moe_mask_parity.cpp ${AMPERITE_ROOT}/sm86/kernels/cuda/verify_moe_mask.cu)
target_include_directories(verify_moe_mask_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(verify_moe_mask_parity PRIVATE ${_gpu_runtime_target})
basalt_gpu_test(NAME verify_moe_mask_parity COMMAND verify_moe_mask_parity)
set_tests_properties(verify_moe_mask_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# B1/B3/B4/B6: sm_86 CUDA kernel parity + microbench suite
add_executable(sm86_kernels_parity
  ${_amp_tests}/kernels/sm86_kernels_parity.cpp
  ${AMPERITE_ROOT}/sm86/kernels/cuda/sage_attn_sm86.cu
  ${AMPERITE_ROOT}/sm86/kernels/cuda/gdn_transposed_sm86.cu
  ${AMPERITE_ROOT}/sm86/kernels/cuda/small_m_bf16_gemv_sm86.cu
  ${AMPERITE_ROOT}/sm86/kernels/cuda/had128_reg_sm86.cu)
target_include_directories(sm86_kernels_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(sm86_kernels_parity PRIVATE ${_gpu_runtime_target})
basalt_gpu_test(NAME sm86_kernels_parity COMMAND sm86_kernels_parity)
set_tests_properties(sm86_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

# C1/C2/C3/C4: offload, write-combined handoff, miss-burst swap budget, UVA embedding, page-cache prewarm
add_executable(offload_overlays_test
  ${_amp_tests}/core/offload_overlays_test.cpp
  ${AMPERITE_ROOT}/sm86/core/wc_handoff.cu
  ${AMPERITE_ROOT}/sm86/core/uva_embedding.cu)
target_include_directories(offload_overlays_test PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(offload_overlays_test PRIVATE ${_gpu_runtime_target})
basalt_gpu_test(NAME offload_overlays_test COMMAND offload_overlays_test)
set_tests_properties(offload_overlays_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# FITQ 1.0 .fitq CPU kernels: specification vectors, ISA parity, microbench
add_executable(fitq1_cpu_parity ${_amp_tests}/kernels/fitq1_cpu_parity.cpp)
target_include_directories(fitq1_cpu_parity PRIVATE ${AMPERITE_ROOT}/sm86/include)
target_link_libraries(fitq1_cpu_parity PRIVATE kernels_cpu)
basalt_cpu_test(NAME fitq1_cpu_parity COMMAND fitq1_cpu_parity)
# needs the files of kernels/vision_int8_mmproj.py: not a ctest
add_executable(vision_int8_parity ${_amp_tests}/kernels/vision_int8_parity.cpp)
target_link_libraries(vision_int8_parity PRIVATE vision_core vision_cuda)
# needs converted experts from a .fitq file: not a ctest
add_executable(fitq1_expert_check ${_amp_tests}/kernels/fitq1_expert_check.cpp)
target_include_directories(fitq1_expert_check PRIVATE ${AMPERITE_ROOT}/sm86/include)
target_link_libraries(fitq1_expert_check PRIVATE kernels_cpu)
add_executable(fitq1_dense_parity ${_amp_tests}/kernels/fitq1_dense_parity.cpp)
target_include_directories(fitq1_dense_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(fitq1_dense_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME fitq1_dense_parity COMMAND fitq1_dense_parity)
set_tests_properties(fitq1_dense_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
add_executable(fitq1_expert_parity ${_amp_tests}/kernels/fitq1_expert_parity.cpp)
target_include_directories(fitq1_expert_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(fitq1_expert_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME fitq1_expert_parity COMMAND fitq1_expert_parity)
set_tests_properties(fitq1_expert_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

# FITQ (types 58-63) codec conformance, CPU AVX2 vs scalar, GPU dequant + grouped experts + MMVQ parity & microbench
add_executable(fitq_parity ${_amp_tests}/kernels/fitq_parity.cpp)
target_include_directories(fitq_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(fitq_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME fitq_parity COMMAND fitq_parity)
set_tests_properties(fitq_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

# Q4_U (type 50) uniform-INT4 mma.m16n8k64.s4/u4 GEMM + embed + i8 unpack parity & microbench
add_executable(q4u_parity ${_amp_tests}/kernels/q4u_parity.cpp)
target_include_directories(q4u_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(q4u_parity PRIVATE window_gemm ${_gpu_runtime_target})
basalt_gpu_test(NAME q4u_parity COMMAND q4u_parity)
set_tests_properties(q4u_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)

# Q4_U (type 50) routed experts: grouped GPU kernel, CPU rows and prompt dequant parity + decode microbench
add_executable(q4u_expert_parity ${_amp_tests}/kernels/q4u_expert_parity.cpp)
target_include_directories(q4u_expert_parity PRIVATE ${AMPERITE_ROOT}/sm86/include ${_gpu_include_directories})
target_link_libraries(q4u_expert_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME q4u_expert_parity COMMAND q4u_expert_parity)
set_tests_properties(q4u_expert_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)

if(TARGET museglimmer_kernels)
  # Muse Glimmer Q4_U prompt products: quantize + m16n8k64 s4 GEMM against a double reference, plus microbench
  add_executable(museglimmer_q4u_prompt_parity ${_amp_tests}/models/museglimmer/q4u_prompt_parity.cpp)
  target_include_directories(museglimmer_q4u_prompt_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_q4u_prompt_parity PRIVATE museglimmer_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_q4u_prompt_parity COMMAND museglimmer_q4u_prompt_parity)
  set_tests_properties(museglimmer_q4u_prompt_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

# Mistral 5 Nano: kernels, parity test, block plan
include(${AMPERITE_ROOT}/mistral5.cmake)
