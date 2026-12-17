# Mistral 5 Nano model library (adapter and engine). Included from cmake/model_libs.cmake when the model is built.
include(${AMPERITE_ROOT}/mistral5_kernels.cmake)
add_library(model_mistral5 STATIC
  ${AMPERITE_ROOT}/sm86/models/mistral5/adapter.cpp
  ${AMPERITE_ROOT}/sm86/models/mistral5/engine.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${AMPERITE_ROOT}/sm86/include PRIVATE ${_gpu_include_directories})
target_link_libraries(model_mistral5 PUBLIC mistral5_kernels model tokenizer core kernels ${_gpu_runtime_target})
