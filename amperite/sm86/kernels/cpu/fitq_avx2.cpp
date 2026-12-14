// amperite/sm86/kernels/cpu/fitq_avx2.cpp
// Rotated-activation AVX2 + FMA + F16C CPU kernels for FITQ (types 58-63, 128-element superblocks).
// Compiled with AVX2/FMA/F16C flags and reached behind cpu_avx2_ok().
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/log.hpp"

#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

inline float h2f_f16c(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint32_t rd32_u(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline void pf_bytes(const uint8_t* p, size_t n) {
    for (size_t off = 0; off < n; off += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(p + off), _MM_HINT_T0);
    }
}

inline float max8(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
}

inline int32_t hsum8_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// In-register AVX2 R_128 = H_128 * D(s_128) + int16 block quantization ([-16384..16384], overflow-free for all FITQ types).
inline void rot128_quant_i16_avx2(const float* src, int16_t* qdst, float& scale_out, float& qsum_out) {
    __m256 r[16];
    const __m256i bit_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i sign_bit = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    for (int i = 0; i < 16; ++i) {
        const uint32_t word = fitq::sign128_word(i >> 2);
        const uint32_t byte8 = (word >> ((i & 3) * 8)) & 0xFFu;
        const __m256i mask = _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(byte8)), _mm256_sub_epi32(_mm256_set1_epi32(31), bit_idx));
        const __m256 sgn = _mm256_castsi256_ps(_mm256_and_si256(mask, sign_bit));
        __m256 v = _mm256_xor_ps(_mm256_loadu_ps(src + 8 * i), sgn);
        __m256 b = _mm256_permute_ps(v, 0xB1);
        v = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xAA);
        b = _mm256_permute_ps(v, 0x4E);
        v = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xCC);
        b = _mm256_permute2f128_ps(v, v, 1);
        r[i] = _mm256_blend_ps(_mm256_add_ps(v, b), _mm256_sub_ps(b, v), 0xF0);
    }
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const __m256 a = r[j], c = r[j + len];
                r[j] = _mm256_add_ps(a, c);
                r[j + len] = _mm256_sub_ps(a, c);
            }
        }
    }
    const __m256 abs_mask = _mm256_set1_ps(-0.0f);
    __m256 am = _mm256_andnot_ps(abs_mask, r[0]);
    for (int i = 1; i < 16; ++i) am = _mm256_max_ps(am, _mm256_andnot_ps(abs_mask, r[i]));
    const float raw_max = max8(am);
    if (!(raw_max > 0.0f)) {
        std::memset(qdst, 0, 128 * sizeof(int16_t));
        scale_out = 0.0f;
        qsum_out = 0.0f;
        return;
    }
    // Fold kInvSqrt128 directly into scale_out so quantization skips 16 vector muls.
    const __m256 inv = _mm256_set1_ps(16384.0f / raw_max);
    scale_out = (raw_max * fitq::kInvSqrt128) * (1.0f / 16384.0f);
    __m256i qs = _mm256_setzero_si256();
    for (int i = 0; i < 16; i += 2) {
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(r[i], inv));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(r[i + 1], inv));
        qs = _mm256_add_epi32(qs, _mm256_add_epi32(q0, q1));
        const __m256i q16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qdst + 8 * i), q16);
    }
    qsum_out = static_cast<float>(hsum8_i32(qs));
    // Each 32 values are stored as the 16 even then the 16 odd ones: the dot takes the weight bytes that way with a
    // mask and a shift, no cross-lane unpack.
    const __m256i split = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
                                           0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
    for (int g = 0; g < 4; ++g) {
        __m256i* q = reinterpret_cast<__m256i*>(qdst + 32 * g);
        const __m256i a = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256(q), split), 0xD8);
        const __m256i b = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_loadu_si256(q + 1), split), 0xD8);
        _mm256_storeu_si256(q, _mm256_permute2x128_si256(a, b, 0x20));
        _mm256_storeu_si256(q + 1, _mm256_permute2x128_si256(a, b, 0x31));
    }
}

// 16 bytes in both lanes, one load.
inline __m256i bcast128(const uint8_t* p) {
    return _mm256_castps_si256(_mm256_broadcast_ps(reinterpret_cast<const __m128*>(p)));
}

// acc + the int16 products of a and b summed in pairs.
inline __m256i add_madd(__m256i acc, __m256i a, __m256i b) {
#if defined(BASALT_FITQ_VNNI)
    return _mm256_dpwssd_avx_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}

// One token's prepared activation: n int16 rotated values, then a scale and a sum for each 128-block.
struct PrepX {
    const int16_t* q;
    const float* scale;
    const float* qsum;
};

inline PrepX prep_view(const void* p, int ncols) {
    const int16_t* q = static_cast<const int16_t*>(p);
    const float* s = reinterpret_cast<const float*>(q + ncols);
    return {q, s, s + ncols / 128};
}

template <int TYPE, int T>
inline void dot_row_avx2(const uint8_t* row, int nb, const PrepX* x, float out[T]) {
    using Tr = fitq::Traits<TYPE>;
    __m256 sum_v[T];
    float centre[T];
    for (int r = 0; r < T; ++r) {
        sum_v[r] = _mm256_setzero_ps();
        centre[r] = 0.0f;
    }

    const __m256i vK_syav = _mm256_setr_epi32(
        static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u), static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu),
        static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u), static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu));
    const __m256i vK0 = _mm256_setr_epi32(
        static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu), static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u),
        static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu), static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u));
    const __m256i vK1 = _mm256_setr_epi32(
        static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u), static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u),
        static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u), static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u));
    const __m256i v87 = _mm256_set1_epi32(static_cast<int>(0x87878787u));
    const __m256i v0F = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i v03 = _mm256_set1_epi32(0x03030303);
    const __m256i vsh_f2 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    (void) vK_syav; (void) vK0; (void) vK1; (void) v87; (void) v0F; (void) v03; (void) vsh_f2;

    // Bit-extraction index and shift tables per format.
    const __m256i vsh_l_8 = _mm256_setr_epi32(8, 16, 24, 0, 8, 16, 24, 0);
    const __m256i vsh_r_8 = _mm256_setr_epi32(24, 16, 8, 32, 24, 16, 8, 32);
    const __m256i idx_wi_8[4] = {
        _mm256_setr_epi32(7, 7, 7, 0, 0, 0, 0, 1),
        _mm256_setr_epi32(1, 1, 1, 2, 2, 2, 2, 3),
        _mm256_setr_epi32(3, 3, 3, 4, 4, 4, 4, 5),
        _mm256_setr_epi32(5, 5, 5, 6, 6, 6, 6, 7),
    };
    const __m256i idx_wn_8[4] = {
        _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 1, 2),
        _mm256_setr_epi32(2, 2, 2, 3, 3, 3, 3, 4),
        _mm256_setr_epi32(4, 4, 4, 5, 5, 5, 5, 6),
        _mm256_setr_epi32(6, 6, 6, 7, 7, 7, 7, 0),
    };
    // T3: 4-word sliding window per j=0..3, identical indices/shifts across all 4 quarters.
    const __m256i t3_wi = _mm256_setr_epi32(0, 0, 1, 1, 1, 2, 2, 3);
    const __m256i t3_wn = _mm256_setr_epi32(1, 1, 2, 2, 2, 3, 3, 3);
    const __m256i t3_shl = _mm256_setr_epi32(12, 24, 4, 16, 28, 8, 20, 0);
    const __m256i t3_shr = _mm256_setr_epi32(20, 8, 28, 16, 4, 24, 12, 32);
    // T2P5: 4-word window per j=0..3, even/odd j share identical indices/shifts.
    const __m256i t2p5_wi[2] = {
        _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2),
        _mm256_setr_epi32(0, 1, 1, 1, 2, 2, 2, 3),
    };
    const __m256i t2p5_wn[2] = {
        _mm256_setr_epi32(1, 1, 1, 2, 2, 2, 3, 3),
        _mm256_setr_epi32(1, 2, 2, 2, 3, 3, 3, 3),
    };
    const __m256i t2p5_shl[2] = {
        _mm256_setr_epi32(10, 20, 30, 8, 18, 28, 6, 16),
        _mm256_setr_epi32(26, 4, 14, 24, 2, 12, 22, 0),
    };
    const __m256i t2p5_shr[2] = {
        _mm256_setr_epi32(22, 12, 2, 24, 14, 4, 26, 16),
        _mm256_setr_epi32(6, 28, 18, 8, 30, 20, 10, 32),
    };
    // T3P5: 6 coarse words fit in one __m256i (blk+2 .. blk+33, inside 58B block).
    const __m256i t3p5_wi[4] = {
        _mm256_setr_epi32(5, 5, 5, 0, 0, 0, 0, 0),
        _mm256_setr_epi32(0, 1, 1, 1, 1, 1, 2, 2),
        _mm256_setr_epi32(2, 2, 2, 3, 3, 3, 3, 3),
        _mm256_setr_epi32(3, 4, 4, 4, 4, 4, 5, 5),
    };
    const __m256i t3p5_wn[4] = {
        _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 1, 1),
        _mm256_setr_epi32(1, 2, 2, 2, 2, 2, 3, 3),
        _mm256_setr_epi32(3, 3, 3, 4, 4, 4, 4, 4),
        _mm256_setr_epi32(4, 5, 5, 5, 5, 5, 0, 0),
    };
    const __m256i t3p5_shl[2] = {
        _mm256_setr_epi32(14, 20, 26, 0, 6, 12, 18, 24),
        _mm256_setr_epi32(30, 4, 10, 16, 22, 28, 2, 8),
    };
    const __m256i t3p5_shr[2] = {
        _mm256_setr_epi32(18, 12, 6, 32, 26, 20, 14, 8),
        _mm256_setr_epi32(2, 28, 22, 16, 10, 4, 30, 24),
    };
    const __m256i fine_idx[4] = {
        _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
        _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3),
        _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5),
        _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7),
    };
    (void) fine_idx;
    // T5 fine-bit SIMD unpack tables: 3 words (u0, u1, u2) -> 8 x 3-bit lanes.
    const __m256i t5_p0 = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 0, 1);
    const __m256i t5_s0 = _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7);
    const __m256i t5_m0 = _mm256_setr_epi32(0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                            0x07070707, 0x07070707, 0x03030303, 0x01010101);
    const __m256i t5_p1 = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 1, 2);
    const __m256i t5_s1 = _mm256_setr_epi32(32, 32, 32, 32, 32, 32, 4, 5);
    const __m256i t5_m1 = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606);
    (void) vsh_l_8; (void) vsh_r_8; (void) idx_wi_8; (void) idx_wn_8;
    (void) t3_wi; (void) t3_wn; (void) t3_shl; (void) t3_shr;
    (void) t2p5_wi; (void) t2p5_wn; (void) t2p5_shl; (void) t2p5_shr;
    (void) t3p5_wi; (void) t3p5_wn; (void) t3p5_shl; (void) t3p5_shr;
    (void) t5_p0; (void) t5_s0; (void) t5_m0; (void) t5_p1; (void) t5_s1; (void) t5_m1;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
        const float d = h2f_f16c(blk);

        __m256i vw_all = _mm256_setzero_si256();
        if constexpr (TYPE == fitq::kFITQ_T2 || TYPE == fitq::kFITQ_T4 || TYPE == fitq::kFITQ_T5 || TYPE == fitq::kFITQ_T3P5) {
            vw_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
        }

        __m256i fine_all = _mm256_setzero_si256();   // T3P5 and T4: the block's eight f=2 words
        if constexpr (TYPE == fitq::kFITQ_T3P5) {
            fine_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 26));
        } else if constexpr (TYPE == fitq::kFITQ_T4) {
            fine_all = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 34));
        }

        __m256i acc[T];
        for (int r = 0; r < T; ++r) acc[r] = _mm256_setzero_si256();

        for (int j = 0; j < 4; ++j) {
            __m256i vq;
            if constexpr (TYPE == fitq::kFITQ_T2 || TYPE == fitq::kFITQ_T4 || TYPE == fitq::kFITQ_T5) {
                const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw_all, idx_wi_8[j]);
                const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw_all, idx_wn_8[j]);
                const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, vsh_l_8), _mm256_srlv_epi32(vx_lo, vsh_r_8));
                if constexpr (TYPE == fitq::kFITQ_T2) {
                    const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
                    const __m256i vm = _mm256_and_si256(vr1, v87);
                    vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
                } else {
                    const __m256i vA = _mm256_mullo_epi32(vx, vK0);
                    const __m256i vB = _mm256_mullo_epi32(vx, vK1);
                    const __m256i vAh = _mm256_and_si256(_mm256_srli_epi32(vA, 4), v0F);
                    const __m256i v15 = _mm256_sub_epi32(_mm256_slli_epi32(vAh, 4), vAh);
                    const __m256i vcv = _mm256_add_epi32(_mm256_sub_epi32(vA, v15), _mm256_and_si256(vB, v0F));
                    if constexpr (TYPE == fitq::kFITQ_T4) {
                        const __m256i vwf = _mm256_permutevar8x32_epi32(fine_all, fine_idx[j]);
                        const __m256i vfv = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh_f2), v03);
                        vq = _mm256_add_epi32(vcv, _mm256_slli_epi32(vfv, 2));
                    } else {
                        // Load 3 fine words (12 bytes); j==3 reads 12 bytes + 4 bytes (safe: only 12 bytes used, load 8+4).
                        __m128i f128;
                        if (j < 3) {
                            f128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 34 + 12 * j));
                        } else {
                            const __m128i lo8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 70));
                            f128 = _mm_insert_epi32(lo8, static_cast<int>(rd32_u(blk + 78)), 2);
                        }
                        const __m256i vf = _mm256_broadcastsi128_si256(f128);
                        const __m256i fa = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(vf, t5_p0), t5_s0), t5_m0);
                        const __m256i fb = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(vf, t5_p1), t5_s1), t5_m1);
                        const __m256i vfv = _mm256_or_si256(fa, fb);
                        const __m256i v7 = _mm256_sub_epi32(_mm256_slli_epi32(vfv, 3), vfv);
                        vq = _mm256_add_epi32(_mm256_slli_epi32(vcv, 2), v7);
                    }
                }
            } else if constexpr (TYPE == fitq::kFITQ_T3P5) {
                const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw_all, t3p5_wi[j]);
                const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw_all, t3p5_wn[j]);
                const __m256i vx = _mm256_srli_epi32(
                    _mm256_or_si256(_mm256_sllv_epi32(vx_hi, t3p5_shl[j & 1]), _mm256_srlv_epi32(vx_lo, t3p5_shr[j & 1])), 8);
                const __m256i vA = _mm256_mullo_epi32(vx, vK0);
                const __m256i vAh = _mm256_and_si256(_mm256_srli_epi32(vA, 4), v0F);
                const __m256i v15 = _mm256_sub_epi32(_mm256_slli_epi32(vAh, 4), vAh);
                const __m256i vcv = _mm256_sub_epi32(vA, v15);
                const __m256i vwf = _mm256_permutevar8x32_epi32(fine_all, fine_idx[j]);
                const __m256i vfv = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh_f2), v03);
                vq = _mm256_add_epi32(vcv, _mm256_slli_epi32(vfv, 2));
            } else if constexpr (TYPE == fitq::kFITQ_T3) {
                __m256i vw;   // words 3j-1 .. 3j+2 of the ring, in both lanes
                if (j == 0) {
                    vw = _mm256_alignr_epi8(bcast128(blk + 2), bcast128(blk + 34), 12);
                } else {
                    vw = bcast128(blk + 2 + 4 * (3 * j - 1));
                }
                const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw, t3_wi);
                const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw, t3_wn);
                const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, t3_shl), _mm256_srlv_epi32(vx_lo, t3_shr));
                const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
                const __m256i vm = _mm256_and_si256(vr1, v87);
                vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
            } else {
                // kFITQ_T2P5: 10 words at blk+2..blk+41
                __m128i w4;
                if (j == 0) {
                    const __m128i lo4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
                    const __m128i hi4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 26));
                    w4 = _mm_alignr_epi8(lo4, hi4, 12);
                } else if (j == 1) {
                    w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
                } else if (j == 2) {
                    w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
                } else {
                    w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 26));
                }
                const __m256i vw = _mm256_broadcastsi128_si256(w4);
                const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw, t2p5_wi[j & 1]);
                const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw, t2p5_wn[j & 1]);
                const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, t2p5_shl[j & 1]), _mm256_srlv_epi32(vx_lo, t2p5_shr[j & 1]));
                const __m256i vr1 = _mm256_mullo_epi32(vx, vK_syav);
                const __m256i vm = _mm256_and_si256(vr1, v87);
                vq = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(vm, 4), vm), vr1);
            }

            const __m256i w0 = _mm256_and_si256(vq, _mm256_set1_epi16(0x00FF));   // the even weights
            const __m256i w1 = _mm256_srli_epi16(vq, 8);                             // the odd ones
            const int xoff = b * 128 + j * 32;
            for (int r = 0; r < T; ++r) {
                const int16_t* xr = x[r].q + xoff;
                acc[r] = add_madd(acc[r], w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr)));
                acc[r] = add_madd(acc[r], w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + 16)));
            }
        }
        // sum over blocks of d*s*(acc - centre*qsum): the lanes stay apart until the row ends.
        for (int r = 0; r < T; ++r) {
            const float w = d * x[r].scale[b];
            sum_v[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[r]), _mm256_set1_ps(w), sum_v[r]);
            centre[r] += w * x[r].qsum[b];
        }
    }
    for (int r = 0; r < T; ++r) {
        __m128 v = _mm_add_ps(_mm256_castps256_ps128(sum_v[r]), _mm256_extractf128_ps(sum_v[r], 1));
        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
        out[r] = _mm_cvtss_f32(v) - Tr::kCentre * centre[r];
    }
}

template <int T>
inline void dot_row_dispatch(int type, const uint8_t* row, int nb, const PrepX* x, float out[T]) {
    switch (type) {
    case fitq::kFITQ_T2:   dot_row_avx2<fitq::kFITQ_T2, T>(row, nb, x, out); break;
    case fitq::kFITQ_T2P5: dot_row_avx2<fitq::kFITQ_T2P5, T>(row, nb, x, out); break;
    case fitq::kFITQ_T3:   dot_row_avx2<fitq::kFITQ_T3, T>(row, nb, x, out); break;
    case fitq::kFITQ_T3P5: dot_row_avx2<fitq::kFITQ_T3P5, T>(row, nb, x, out); break;
    case fitq::kFITQ_T4:   dot_row_avx2<fitq::kFITQ_T4, T>(row, nb, x, out); break;
    case fitq::kFITQ_T5:   dot_row_avx2<fitq::kFITQ_T5, T>(row, nb, x, out); break;
    default:
        basalt::log::error("basalt", "fitq_avx2: unsupported type %d", type);
        std::exit(1);
    }
}

template <int T>
void gu_chunk_avx2(const NativeFmt& f, const uint8_t* blob, const PrepX* x, float* const* ff, int r0, int r1) {
    const int nb = static_cast<int>(f.n_embd) / 128;
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    float gv[T], uv[T];
    for (int r = r0; r < r1; ++r) {
        if (r + 2 < r1) {
            pf_bytes(blob + static_cast<size_t>(r + 2) * f.gu_row, f.gu_row);
            pf_bytes(blob + f.up_off + static_cast<size_t>(r + 2) * f.up_row, f.up_row);
        }
        dot_row_dispatch<T>(f.gu_type, blob + static_cast<size_t>(r) * f.gu_row, nb, x, gv);
        dot_row_dispatch<T>(f.up_type, blob + f.up_off + static_cast<size_t>(r) * f.up_row, nb, x, uv);
        for (int t = 0; t < T; ++t) ff[t][r] = swiglu(glu, gv[t], uv[t]);
    }
}

template <int T>
void down_chunk_avx2(const NativeFmt& f, const uint8_t* blob, const PrepX* h, float* const* out, int r0, int r1) {
    const int nb = static_cast<int>(f.n_ff) / 128;
    const uint8_t* base = blob + f.down_off;
    float dv[T];
    for (int r = r0; r < r1; ++r) {
        if (r + 2 < r1) pf_bytes(base + static_cast<size_t>(r + 2) * f.d_row, f.d_row);
        dot_row_dispatch<T>(f.d_type, base + static_cast<size_t>(r) * f.d_row, nb, h, dv);
        for (int t = 0; t < T; ++t) out[t][r] = dv[t];
    }
}

}  // namespace

#if !defined(BASALT_FITQ_VNNI)
#define BASALT_FITQ_EXPORT(name) name

void fitq_prep_avx2(const float* x, int64_t n, void* dst) {
    int16_t* q = static_cast<int16_t*>(dst);
    float* scale = reinterpret_cast<float*>(q + n);
    float* qsum = scale + n / 128;
    for (int64_t b = 0; b < n / 128; ++b) rot128_quant_i16_avx2(x + b * 128, q + b * 128, scale[b], qsum[b]);
}
#endif

void BASALT_FITQ_EXPORT(fitq_gu_rows_prepped_avx2)(const NativeFmt& f, const uint8_t* blob, const void* const* xp,
                                                   int nt, float* const* ff, int r0, int r1) {
    if (r0 >= r1) return;
    PrepX x[8];
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int tn = (nt - t0 < 8) ? (nt - t0) : 8;
        for (int t = 0; t < tn; ++t) x[t] = prep_view(xp[t0 + t], static_cast<int>(f.n_embd));
        switch (tn) {
        case 1: gu_chunk_avx2<1>(f, blob, x, ff + t0, r0, r1); break;
        case 2: gu_chunk_avx2<2>(f, blob, x, ff + t0, r0, r1); break;
        case 3: gu_chunk_avx2<3>(f, blob, x, ff + t0, r0, r1); break;
        case 4: gu_chunk_avx2<4>(f, blob, x, ff + t0, r0, r1); break;
        case 5: gu_chunk_avx2<5>(f, blob, x, ff + t0, r0, r1); break;
        case 6: gu_chunk_avx2<6>(f, blob, x, ff + t0, r0, r1); break;
        case 7: gu_chunk_avx2<7>(f, blob, x, ff + t0, r0, r1); break;
        default: gu_chunk_avx2<8>(f, blob, x, ff + t0, r0, r1); break;
        }
    }
}

void BASALT_FITQ_EXPORT(fitq_down_rows_prepped_avx2)(const NativeFmt& f, const uint8_t* blob, const void* const* hp,
                                                     int nt, float* const* out, int r0, int r1) {
    if (r0 >= r1) return;
    PrepX h[8];
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int tn = (nt - t0 < 8) ? (nt - t0) : 8;
        for (int t = 0; t < tn; ++t) h[t] = prep_view(hp[t0 + t], static_cast<int>(f.n_ff));
        switch (tn) {
        case 1: down_chunk_avx2<1>(f, blob, h, out + t0, r0, r1); break;
        case 2: down_chunk_avx2<2>(f, blob, h, out + t0, r0, r1); break;
        case 3: down_chunk_avx2<3>(f, blob, h, out + t0, r0, r1); break;
        case 4: down_chunk_avx2<4>(f, blob, h, out + t0, r0, r1); break;
        case 5: down_chunk_avx2<5>(f, blob, h, out + t0, r0, r1); break;
        case 6: down_chunk_avx2<6>(f, blob, h, out + t0, r0, r1); break;
        case 7: down_chunk_avx2<7>(f, blob, h, out + t0, r0, r1); break;
        default: down_chunk_avx2<8>(f, blob, h, out + t0, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
