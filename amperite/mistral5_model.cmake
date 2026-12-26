# Mistral 5 Nano model library (adapter and engine). Included from cmake/model_libs.cmake when the model is built.
include(${AMPERITE_ROOT}/mistral5_kernels.cmake)
include(${AMPERITE_ROOT}/mistral5_vision.cmake)
add_library(model_mistral5 STATIC
  ${AMPERITE_ROOT}/sm86/models/mistral5/adapter.cpp
  ${AMPERITE_ROOT}/sm86/models/mistral5/cpu_experts.cpp
  ${AMPERITE_ROOT}/sm86/models/mistral5/cpu_experts_vnni.cpp
  ${AMPERITE_ROOT}/sm86/models/mistral5/engine.cpp)
if(NOT BASALT_ARM64 AND DEFINED _isa_avx2_flags)
  set_source_files_properties(${AMPERITE_ROOT}/sm86/models/mistral5/cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
endif()
if(NOT BASALT_ARM64 AND DEFINED _isa_avxvnni_flags)
  set_source_files_properties(${AMPERITE_ROOT}/sm86/models/mistral5/cpu_experts_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
endif()
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${AMPERITE_ROOT}/sm86/include PRIVATE ${_gpu_include_directories})
target_link_libraries(model_mistral5 PUBLIC mistral5_kernels mistral5_image model tokenizer spec core kernels tiers prefill_q8 mmq window_gemm ${_gpu_runtime_target})
