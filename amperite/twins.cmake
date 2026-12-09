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
  src/prefill/moe_fp4.cu  prefill/moe_fp4.cu
  src/kernels/cuda/gdn_prompt.cu  kernels/cuda/gdn_prompt.cu
  src/models/qwen4exp/kernels/dec_moe_vram.cu  models/qwen4exp/kernels/dec_moe_vram.cu
  src/models/qwen4exp/kernels/hc_fp8_mix.cu  models/qwen4exp/kernels/hc_fp8_mix.cu
  src/models/qwen4exp/kernels/qsa_mid.cu  models/qwen4exp/kernels/qsa_mid.cu
  src/models/qwen4exp/kernels/verify_kernels.cu  models/qwen4exp/kernels/verify_kernels.cu
  src/models/ernie55/kernels/ops.cu  models/ernie55/kernels/ops.cu
  src/models/hy4flash/kernels/ops.cu  models/hy4flash/kernels/ops.cu
  src/kernels/cuda/iq_kernels.cu  kernels/cuda/iq_kernels.cu
  src/models/qwen4exp/decode/dflash2.cpp  models/qwen4exp/decode/dflash2.cpp
  src/models/qwen4exp/decode/layer.cpp  models/qwen4exp/decode/layer.cpp
  src/models/qwen4exp/decode/mtp/forward.cpp  models/qwen4exp/decode/mtp/forward.cpp
  src/models/qwen4exp/decode/mtp/load.cpp  models/qwen4exp/decode/mtp/load.cpp
  src/models/qwen4exp/decode/mtp/tensors.cpp  models/qwen4exp/decode/mtp/tensors.cpp
  src/models/qwen4exp/decode/native_dense.cpp  models/qwen4exp/decode/native_dense.cpp
  src/models/qwen4exp/decode/native_head.cpp  models/qwen4exp/decode/native_head.cpp
  src/models/qwen4exp/decode/verify/head_split.cpp  models/qwen4exp/decode/verify/head_split.cpp
  src/models/qwen4exp/decode/verify/projection.cpp  models/qwen4exp/decode/verify/projection.cpp
  src/models/qwen4exp/decode/verify/record_gdn.cpp  models/qwen4exp/decode/verify/record_gdn.cpp
  src/models/qwen4exp/decode/verify/record_head.cpp  models/qwen4exp/decode/verify/record_head.cpp
  src/models/qwen4exp/decode/verify/record_layer.cpp  models/qwen4exp/decode/verify/record_layer.cpp
  src/models/qwen4exp/decode/verify/record_moe.cpp  models/qwen4exp/decode/verify/record_moe.cpp
  src/models/qwen4exp/decode/verify/record_qsa.cpp  models/qwen4exp/decode/verify/record_qsa.cpp
  src/models/qwen4exp/kernels/native_ple_postops.cu  models/qwen4exp/kernels/native_ple_postops.cu
  src/models/qwen4exp/kernels/ngram.cpp  models/qwen4exp/kernels/ngram.cpp
  src/models/qwen4exp/kernels/ple_dev.cu  models/qwen4exp/kernels/ple_dev.cu
  src/models/qwen4exp/kernels/shared_expert.cu  models/qwen4exp/kernels/shared_expert.cu
  src/models/qwen4exp/load/vision.cpp  models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/prefill/gemm.cu  models/qwen4exp/prefill/gemm.cu
  tests/models/qwen4exp/kernels/ple_win_parity.cpp  tests/models/qwen4exp/kernels/ple_win_parity.cpp
)
