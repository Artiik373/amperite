# Basalt source -> sm_86 twin under amperite/sm86/, one pair per line, for example
#   src/prefill/q8_gemm.cu  prefill/q8_gemm.cu
set(AMPERITE_TWINS
  src/prefill/q8_gemm.cu  prefill/q8_gemm.cu
  src/models/inkling2/kernels/attn.cu  models/inkling2/kernels/attn.cu
  src/models/inkling2/kernels/glue.cu  models/inkling2/kernels/glue.cu
  src/models/inkling2/kernels/ops.cu  models/inkling2/kernels/ops.cu
  src/models/inkling2/dspark.cpp  models/inkling2/dspark.cpp
  src/prefill/i8_gemm.cu  prefill/i8_gemm.cu
  src/kernels/cuda/fp8_gemm.cu  kernels/cuda/fp8_gemm.cu
  src/prefill/fp4_dense.cu  prefill/fp4_dense.cu
  src/kernels/cuda/gdn_prompt.cu  kernels/cuda/gdn_prompt.cu
  src/models/qwen4exp/kernels/dec_moe_vram.cu  models/qwen4exp/kernels/dec_moe_vram.cu
  src/models/qwen4exp/kernels/hc_fp8_mix.cu  models/qwen4exp/kernels/hc_fp8_mix.cu
  src/models/qwen4exp/kernels/qsa_mid.cu  models/qwen4exp/kernels/qsa_mid.cu
  src/models/qwen4exp/kernels/verify_kernels.cu  models/qwen4exp/kernels/verify_kernels.cu
  src/models/ernie55/kernels/ops.cu  models/ernie55/kernels/ops.cu
  src/models/hy4flash/kernels/ops.cu  models/hy4flash/kernels/ops.cu
)
