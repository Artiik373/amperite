// amperite/sm86/include/basalt/kernels/fitq_kernels.hpp
// CUDA kernels for FITQ 128-element rotated trellis quantization (types 58-63):
//   - Grouped MoE expert decode/verify (dp4a.u32.s32 with in-register warp-shuffle FWHT128 + INT8 activation quant)
//   - Warp-shuffle inverse-FWHT128 dequantization to FP16 and FP32 (for prefill GEMM and parity checks)
//   - Dense FP32-input MMVQ (dp4a.u32.s32)
#pragma once

#include "basalt/kernels/fitq.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

bool fitq_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1) noexcept;

size_t fitq_expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff) noexcept;

// Grouped FITQ experts: x is device FP32 rows [n_tok][n_embd]; out is device FP32 rows [cap_entries][n_embd].
void fitq_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups = 0, float swiglu_limit = 0.0f);

// Dequantize n (multiple of 128) contiguous FITQ values to unrotated FP16 or FP32.
void fitq_dequant_f16(int type, const void* src, int64_t n, uint16_t* dst, void* stream);
void fitq_dequant_f32(int type, const void* src, int64_t n, float* dst, void* stream);

// Dequantize gate and up matrices (n_ff rows x n_embd cols each) into interleaved FP16 rows:
// row 2*r = gate row r, row 2*r + 1 = up row r.
void fitq_dequant_gu_f16(int gu_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                         uint16_t* dst, void* stream, int up_type = -1);

// Dense MMVQ: y[c][r] = W[r] . x[c] for ncols in 1..8, x is FP32 [ncols][n_in].
void fitq_mmvq_f32(int type, const void* weights, const float* x, float* y, int n_in, int n_out, int ncols,
                   void* stream);

}  // namespace basalt::kernels
