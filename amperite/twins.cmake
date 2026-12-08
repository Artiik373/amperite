# Basalt source -> sm_86 twin under amperite/sm86/, one pair per line, for example
#   src/prefill/q8_gemm.cu  prefill/q8_gemm.cu
set(AMPERITE_TWINS
  src/prefill/q8_gemm.cu  prefill/q8_gemm.cu
  src/models/inkling2/kernels/attn.cu  models/inkling2/kernels/attn.cu
  src/models/inkling2/kernels/glue.cu  models/inkling2/kernels/glue.cu
  src/models/inkling2/kernels/ops.cu  models/inkling2/kernels/ops.cu
  src/models/inkling2/dspark.cpp  models/inkling2/dspark.cpp
)
