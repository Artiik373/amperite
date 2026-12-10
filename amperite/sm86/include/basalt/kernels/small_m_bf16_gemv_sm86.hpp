// amperite/sm86/include/basalt/kernels/small_m_bf16_gemv_sm86.hpp - B4: small-M BF16 tensor-core GEMV on sm_86.
//
// For M in [1..8] tokens (decode/verify) and narrow N projections (router, HC, GDN a/b, QSA), runs mma.sync.m16n8k16
// (bf16 -> fp32) with 16-byte cp.async.cg double-buffered weight staging, ldmatrix.x4, and deterministic split-K
// sized to fill all SMs without float atomics.
#pragma once

#include <cstdint>

namespace basalt::kernels {

void small_m_bf16_gemv_sm86(const uint16_t* w_bf16,   // [N, K] row-major BF16 weights
                            const uint16_t* x_bf16,   // [M, K] row-major BF16 activations (M <= 8)
                            float* y_f32,             // [M, N] row-major FP32 output
                            int M, int N, int K,
                            void* stream);

}  // namespace basalt::kernels
