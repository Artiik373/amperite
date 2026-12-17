// basalt/models/mistral5/numerics.hpp - the scalar rules the Mistral 5 kernels and their CPU references share: bf16 rounding,
// the E4M3 codec and the power-of-two scale. Host and device bodies are the same code.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define M5_HD __host__ __device__ inline
#else
#define M5_HD inline
#endif

namespace basalt::models::mistral5 {

M5_HD uint32_t f32_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

M5_HD float bits_f32(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof x);
    return x;
}

/// The bf16 nearest to x (ties to even) as an fp32.
M5_HD float bf16r(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;  // inf and nan stay
    u += 0x7FFFu + ((u >> 16) & 1u);
    return bits_f32(u & 0xFFFF0000u);
}

M5_HD float bf16_to_f32(uint16_t b) { return bits_f32((uint32_t) b << 16); }

/// E4M3 (bias 7, no infinity, 0x7F is NaN): the nearest code to x, ties to even, saturating at 448.
M5_HD uint8_t e4m3_encode(float x) {
    const uint32_t xb = f32_bits(x);
    const uint8_t sign = (xb >> 24) & 0x80;
    const uint32_t ab = xb & 0x7FFFFFFFu;
    const float a = bits_f32(ab);
    if (ab > 0x7F800000u) return 0x7F;
    if (a >= 448.0f) return sign | 0x7E;
    if (a < 0.015625f) {  // below 2^-6: subnormal codes in steps of 2^-9, and 8 is the smallest normal
        const float q = a * 512.0f;
        const float r = (float) (int) q;
        float d = q - r;
        int c = (int) r;
        if (d > 0.5f || (d == 0.5f && (c & 1))) ++c;
        return sign | (uint8_t) c;
    }
    int e = (int) (ab >> 23) - 127;
    uint32_t m = ab & 0x7FFFFFu;
    uint32_t r = m >> 20;
    const uint32_t rem = m & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) ++r;
    if (r == 8u) {
        r = 0;
        ++e;
    }
    const int ec = e + 7;
    if (ec > 15 || (ec == 15 && r == 7u)) return sign | 0x7E;
    return sign | (uint8_t) ((ec << 3) | (int) r);
}

M5_HD float e4m3_decode(uint8_t c) {
    const float s = (c & 0x80) ? -1.0f : 1.0f;
    const int e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return bits_f32(0x7FC00000u);
    if (e == 0) return s * (float) m * (1.0f / 512.0f);
    return s * bits_f32((uint32_t) (e - 7 + 127) << 23) * (1.0f + (float) m * 0.125f);
}

/// The scale of a vector with largest magnitude amax: amax / 448 rounded up to a power of two (amax floored at 1e-10).
M5_HD float ue8m0_scale(float amax) {
    if (!(amax > 1e-10f)) amax = 1e-10f;
    const uint32_t b = f32_bits(amax / 448.0f);
    return bits_f32((b + 0x007FFFFFu) & 0x7F800000u);
}

/// e2m1 magnitudes by code 0..7; bit 3 is the sign.
M5_HD float e2m1_decode(uint32_t nib) {
    const int e = (nib >> 1) & 3, m = nib & 1;
    const float v = e == 0 ? 0.5f * (float) m : (1.0f + 0.5f * (float) m) * (float) (1 << (e - 1));
    return (nib & 8u) ? -v : v;
}

/// 2^(e - 127), the E8M0 scale.
M5_HD float e8m0_decode(uint8_t e) { return e == 0 ? bits_f32(0x00400000u) : bits_f32((uint32_t) e << 23); }

}  // namespace basalt::models::mistral5
