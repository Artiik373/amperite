# Basalt's Mistral 5 image encoder for the Amperite model. Basalt's and Amperite's mistral5 types share names and differ,
# so the encoder is built under a namespace of its own and without the sm86 header twins; the engine sees only
# basalt/models/mistral5/image.hpp.
add_library(mistral5_image STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/models/mistral5/vision.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/models/mistral5/kernels/vision.cu
  ${AMPERITE_ROOT}/sm86/models/mistral5/image.cpp)
target_include_directories(mistral5_image PUBLIC ${AMPERITE_ROOT}/sm86/include PRIVATE ${_gpu_include_directories})
# Basalt's include/ before everything: its basalt/models/mistral5/kernels.hpp is the one the encoder is written against
target_include_directories(mistral5_image BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(mistral5_image PRIVATE mistral5=mistral5_image_ns)
target_link_libraries(mistral5_image PUBLIC core kernels vision_core cublas_library ${_gpu_runtime_target})
