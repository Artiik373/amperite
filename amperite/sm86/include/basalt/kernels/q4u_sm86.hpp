// amperite/sm86/include/basalt/kernels/q4u_sm86.hpp - Q4_U uniform-INT4 (133 B / 256 weights) kernels for sm_86.
#pragma once

#include "basalt/kernels/window_gemm.hpp"

#include <cstdint>

namespace basalt::kernels::q4u {

constexpr int kTypeQ4U = 50;
constexpr int64_t kBlockBytes = 133;  ///< 128 B nibbles + 4 B half2(d, dmin) + 1 B min_scale per 256 weights

inline bool fits(int64_t rows, int64_t K) { return rows > 0 && K > 0 && (rows % 16) == 0 && (K % 256) == 0; }
inline int64_t bytes(int64_t rows, int64_t K) { return rows * (K / 256) * kBlockBytes; }

/// Decode/verify window GEMM for Format::Q4U using 12-bit 3-plane activations and mma.m16n8k64.s4.{s4|u4}.
/// Supports any T > 0, c.n = 1..3, and Epilogue::{Store, Add, AddBf16, SwiGLU}.
bool gemm(const wgemm::Call& c, const uint16_t* act_bf16, int T, void* stream);

/// Decode `rows` embedding rows of width E from a Q4_U table, optionally applying weightless RMSNorm.
void embed_rows(const uint8_t* table, int64_t n_rows, const int32_t* tokens, int rows, int E, float rms_eps, float* out,
                bool norm, void* stream);

/// Unpack a Q4_U weight slice [row0 .. row0 + n_rows) into per-row symmetric INT8 codes and fp32 scales (for prompt GEMM).
void to_i8_slice(const uint8_t* w, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, int8_t* dst_codes,
                 float* dst_scales, void* stream);

}  // namespace basalt::kernels::q4u
