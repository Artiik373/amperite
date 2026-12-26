// amperite/sm86/models/mistral5/cpu_experts_vnni.cpp - AVX-VNNI int16 dot path for planar MXFP4 CPU experts.
#include "basalt/models/mistral5/cpu_experts_vnni.hpp"

#include "basalt/models/mistral5/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <immintrin.h>

namespace basalt::models::mistral5 {
namespace {

struct E8M0HalfTable {
    float v[256];
    E8M0HalfTable() {
        for (int i = 0; i < 256; ++i) v[i] = e8m0_decode((uint8_t) i) * 0.5f;
    }
};
const E8M0HalfTable kE8M0Half;

inline float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline __m256i decode_weight16(__m128i nibbles, __m128i lut) {
    return _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, nibbles));
}

inline void row2_body_nt2(const uint8_t* qs0, const uint8_t* sc0, const uint8_t* qs1, const uint8_t* sc1, int units,
                          const int16_t* x0, const float* xs0, const int16_t* x1, const float* xs1, float out0[2],
                          float out1[2]) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 t00 = _mm256_setzero_ps(), t01 = _mm256_setzero_ps();
    __m256 t10 = _mm256_setzero_ps(), t11 = _mm256_setzero_ps();
    for (int u = 0; u < units; ++u) {
        const int xoff = u * 32;
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + (size_t) u * 16));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + (size_t) u * 16));
        const __m256i we0 = decode_weight16(_mm_and_si128(raw0, mask0f), lut);
        const __m256i wo0 = decode_weight16(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f), lut);
        const __m256i we1 = decode_weight16(_mm_and_si128(raw1, mask0f), lut);
        const __m256i wo1 = decode_weight16(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f), lut);
        const __m256i a00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + xoff));
        const __m256i a01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + xoff + 16));
        const __m256i a10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + xoff));
        const __m256i a11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + xoff + 16));
        const __m256 ss0 = _mm256_loadu_ps(xs0 + (size_t) u * 8);
        const __m256 ss1 = _mm256_loadu_ps(xs1 + (size_t) u * 8);
        const float sw0 = kE8M0Half.v[sc0[u]], sw1 = kE8M0Half.v[sc1[u]];
        __m256i d = _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), we0, a00);
        d = _mm256_dpwssd_avx_epi32(d, wo0, a01);
        t00 = _mm256_fmadd_ps(_mm256_mul_ps(ss0, _mm256_set1_ps(sw0)), _mm256_cvtepi32_ps(d), t00);
        d = _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), we0, a10);
        d = _mm256_dpwssd_avx_epi32(d, wo0, a11);
        t01 = _mm256_fmadd_ps(_mm256_mul_ps(ss1, _mm256_set1_ps(sw0)), _mm256_cvtepi32_ps(d), t01);
        d = _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), we1, a00);
        d = _mm256_dpwssd_avx_epi32(d, wo1, a01);
        t10 = _mm256_fmadd_ps(_mm256_mul_ps(ss0, _mm256_set1_ps(sw1)), _mm256_cvtepi32_ps(d), t10);
        d = _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), we1, a10);
        d = _mm256_dpwssd_avx_epi32(d, wo1, a11);
        t11 = _mm256_fmadd_ps(_mm256_mul_ps(ss1, _mm256_set1_ps(sw1)), _mm256_cvtepi32_ps(d), t11);
    }
    out0[0] = hsum256_ps(t00);
    out0[1] = hsum256_ps(t01);
    out1[0] = hsum256_ps(t10);
    out1[1] = hsum256_ps(t11);
}

inline void row2_body_nt1(const uint8_t* qs0, const uint8_t* sc0, const uint8_t* qs1, const uint8_t* sc1, int units,
                          const int16_t* x0, const float* xs0, float& out0, float& out1) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
    for (int u = 0; u < units; ++u) {
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + (size_t) u * 16));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + (size_t) u * 16));
        const __m256i we0 = decode_weight16(_mm_and_si128(raw0, mask0f), lut);
        const __m256i wo0 = decode_weight16(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f), lut);
        const __m256i we1 = decode_weight16(_mm_and_si128(raw1, mask0f), lut);
        const __m256i wo1 = decode_weight16(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f), lut);
        const __m256i ae = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + u * 32));
        const __m256i ao = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + u * 32 + 16));
        const __m256 sc = _mm256_loadu_ps(xs0 + (size_t) u * 8);
        __m256i d = _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), we0, ae);
        d = _mm256_dpwssd_avx_epi32(d, wo0, ao);
        t0 = _mm256_fmadd_ps(_mm256_mul_ps(sc, _mm256_set1_ps(kE8M0Half.v[sc0[u]])), _mm256_cvtepi32_ps(d), t0);
        d = _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), we1, ae);
        d = _mm256_dpwssd_avx_epi32(d, wo1, ao);
        t1 = _mm256_fmadd_ps(_mm256_mul_ps(sc, _mm256_set1_ps(kE8M0Half.v[sc1[u]])), _mm256_cvtepi32_ps(d), t1);
    }
    out0 = hsum256_ps(t0);
    out1 = hsum256_ps(t1);
}

}  // namespace

bool cpu_experts_vnni_ok() {
    static const bool ok = basalt::kernels::cpu::cpu_avxvnni_ok();
    return ok;
}

void cpu_experts_quantize_vnni(const float* xe, const float* xo, int units, int16_t* out16, float* scales) {
    for (int u = 0; u < units; ++u) {
        const float* pe = xe + (size_t) u * 16;
        const float* po = xo + (size_t) u * 16;
        int16_t* dst = out16 + (size_t) u * 32;
        float* sc = scales + (size_t) u * 8;
        for (int j = 0; j < 8; ++j) {
            const float a0 = pe[2 * j], a1 = pe[2 * j + 1], b0 = po[2 * j], b1 = po[2 * j + 1];
            const float amax = std::max(std::max(std::fabs(a0), std::fabs(a1)), std::max(std::fabs(b0), std::fabs(b1)));
            const float scale = amax > 0.f ? amax * (1.0f / 32767.0f) : 0.f;
            const float inv = amax > 0.f ? 32767.0f / amax : 0.f;
            sc[j] = scale;
            auto q = [inv](float v) -> int16_t {
                const long k = std::lrintf(v * inv);
                return (int16_t) std::max<long>(-32767, std::min<long>(32767, k));
            };
            dst[2 * j] = q(a0);
            dst[2 * j + 1] = q(a1);
            dst[16 + 2 * j] = q(b0);
            dst[16 + 2 * j + 1] = q(b1);
        }
    }
}

void row2_dot_mxfp4_vnni_nt1(const uint8_t* qs0, const uint8_t* sc0, const uint8_t* qs1, const uint8_t* sc1,
                             int units, const int16_t* x0, const float* xs0, float& out0, float& out1) {
    row2_body_nt1(qs0, sc0, qs1, sc1, units, x0, xs0, out0, out1);
}

void row2_dot_mxfp4_vnni_nt2(const uint8_t* qs0, const uint8_t* sc0, const uint8_t* qs1, const uint8_t* sc1,
                             int units, const int16_t* x0, const float* xs0, const int16_t* x1, const float* xs1,
                             float out0[2], float out1[2]) {
    row2_body_nt2(qs0, sc0, qs1, sc1, units, x0, xs0, x1, xs1, out0, out1);
}

}  // namespace basalt::models::mistral5

#else

namespace basalt::models::mistral5 {
bool cpu_experts_vnni_ok() { return false; }
void cpu_experts_quantize_vnni(const float*, const float*, int, int16_t*, float*) {}
void row2_dot_mxfp4_vnni_nt1(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int, const int16_t*,
                             const float*, float&, float&) {}
void row2_dot_mxfp4_vnni_nt2(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int, const int16_t*,
                             const float*, const int16_t*, const float*, float*, float*) {}
}  // namespace basalt::models::mistral5

#endif
