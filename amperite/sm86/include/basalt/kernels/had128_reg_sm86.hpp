// amperite/sm86/include/basalt/kernels/had128_reg_sm86.hpp - B6: zero-smem in-register had128 + sign + fp32->fp16 cast.
//
// Computes normalized 128-point Walsh-Hadamard transform (2 per-thread butterfly stages + 5 warp-shuffle stages, zero
// shared memory) fused with optional per-channel input signs and FP32 -> FP16 cast for EXL3/MS trellis GEMV inputs.
#pragma once

#include <cstdint>

namespace basalt::kernels {

void had128_sign_f32_to_f16_sm86(const float* x_f32,      // [rows, cols] (cols multiple of 128)
                                 const int8_t* signs,     // optional [cols] (+1/-1), or nullptr
                                 uint16_t* y_f16,         // [rows, cols] fp16 output
                                 int rows, int cols,
                                 void* stream);

}  // namespace basalt::kernels
