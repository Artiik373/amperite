#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu).
//
// AMPERITE (sm_86): upstream uses cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2, which exist only on the arch- and
// family-specific Blackwell targets. These are the same conversions in integer and fp8-header code, exact on every
// architecture. Kept as a listed patch in amperite/overrides.toml.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace basalt::kernels {

// two E2M1 codes (the low byte, the first in its low nibble) as an f16 pair, exactly
// (an f16 E2M1 value has a zero low byte: the high byte of magnitude m comes from a table, the sign from bit 3)
__device__ __forceinline__ uint32_t e2m1x2_f16x2(uint32_t w) {
    const uint32_t hi = __byte_perm(0x3E3C3800u, 0x46444240u, ((w & 7u) << 4) | ((w & 0x70u) << 8));
    return hi | ((w & 8u) << 12) | ((w & 0x80u) << 24);
}
// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j]
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    d[0] = e2m1x2_f16x2(w & 0xFFu);
    d[1] = e2m1x2_f16x2((w >> 8) & 0xFFu);
    d[2] = e2m1x2_f16x2((w >> 16) & 0xFFu);
    d[3] = e2m1x2_f16x2(w >> 24);
}
// two E4M3 codes (the low 16 bits) as an f16 pair, exactly
__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint32_t w) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    lo = e4m3x2_f16x2(w);
    hi = e4m3x2_f16x2(w >> 16);
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
}

}  // namespace basalt::kernels
