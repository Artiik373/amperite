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

// An activation as the row kernels take it: rotated (and on x86 quantized to int16, with each block's scale and sum).
// Made once a token and read by every row part.  It fits fitq_prep_bytes(n).
inline size_t fitq_prep_bytes(int64_t n) noexcept { return sizeof(float) * static_cast<size_t>(n); }
void fitq_prep(const float* x, int64_t n, void* dst);

// Expert gate+up+activation and down row kernels over prepared activations.
void fitq_gu_rows_prepped(const NativeFmt& f, const uint8_t* blob, const void* const* xp, int nt, float* const* ff,
                          int r0, int r1);
void fitq_down_rows_prepped(const NativeFmt& f, const uint8_t* blob, const void* const* hp, int nt, float* const* out,
                            int r0, int r1);

// The gate/up rows over fp32 activations: prepares them, then the above.
void fitq_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                  int r0, int r1);

// Direct ISA entry points for parity testing: scalar, and AVX2 (without VNNI) over fp32 activations.
void fitq_gu_rows_scalar(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                         int r0, int r1);
void fitq_down_rows_scalar(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out,
                           int r0, int r1);
void fitq_gu_rows_avx2(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                       int r0, int r1);
void fitq_down_rows_avx2(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out,
                         int r0, int r1);

void fitq_prep_avx2(const float* x, int64_t n, void* dst);
void fitq_gu_rows_prepped_avx2(const NativeFmt& f, const uint8_t* blob, const void* const* xp, int nt,
                               float* const* ff, int r0, int r1);
void fitq_down_rows_prepped_avx2(const NativeFmt& f, const uint8_t* blob, const void* const* hp, int nt,
                                 float* const* out, int r0, int r1);
void fitq_gu_rows_prepped_avx2_vnni(const NativeFmt& f, const uint8_t* blob, const void* const* xp, int nt,
                                    float* const* ff, int r0, int r1);
void fitq_down_rows_prepped_avx2_vnni(const NativeFmt& f, const uint8_t* blob, const void* const* hp, int nt,
                                      float* const* out, int r0, int r1);

}  // namespace basalt::kernels::cpu
