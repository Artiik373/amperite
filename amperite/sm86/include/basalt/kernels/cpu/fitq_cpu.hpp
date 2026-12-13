// amperite/sm86/include/basalt/kernels/cpu/fitq_cpu.hpp
// CPU kernels for FITQ 128-element rotated trellis experts (types 58-63).
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/fitq.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

inline bool fitq_supported(int type) noexcept { return fitq::is_fitq(type); }

inline size_t fitq_row_bytes(int type, int64_t n) noexcept { return fitq::row_bytes(type, n); }

// Dequantize one row of n (multiple of 128) unrotated weights to fp32.
void fitq_dequant_row(int type, const uint8_t* src, int64_t n, float* dst);

// Expert gate+up+activation and down row kernels (FP32 activations, rotated once per token chunk).
void fitq_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                  int r0, int r1);
void fitq_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out,
                    int r0, int r1);

// Direct ISA entry points for parity testing.
void fitq_gu_rows_scalar(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                         int r0, int r1);
void fitq_down_rows_scalar(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out,
                           int r0, int r1);

void fitq_gu_rows_avx2(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                       int r0, int r1);
void fitq_down_rows_avx2(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out,
                         int r0, int r1);

}  // namespace basalt::kernels::cpu
