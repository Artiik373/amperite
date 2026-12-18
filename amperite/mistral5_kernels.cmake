# Mistral 5 Nano device kernels (Amperite only: no Basalt source is replaced). Included by the model and by its tests.
if(NOT TARGET mistral5_kernels)
  set(_m5 ${AMPERITE_ROOT}/sm86/models/mistral5/kernels)
  add_library(mistral5_kernels STATIC
    ${_m5}/wide_residual.cu
    ${_m5}/gdp.cu
    ${_m5}/indexer.cu
    ${_m5}/attention.cu
    ${_m5}/experts.cu
    ${_m5}/linear.cu
    ${_m5}/q8_gemv.cu
    ${_m5}/glue.cu)
  target_include_directories(mistral5_kernels PUBLIC ${AMPERITE_ROOT}/sm86/include PRIVATE ${_m5} ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels PUBLIC ${_gpu_runtime_target})
endif()
