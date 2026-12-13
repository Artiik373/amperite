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

inline float hsum8(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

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

void prepare_x_avx2(const float* const* x, int nt, int ncols, float* x_rot, float* x_sum) {
    const int nb = ncols / 128;
    for (int r = 0; r < nt; ++r) {
        const float* xt = x[r];
        float* xr = x_rot + static_cast<size_t>(r) * static_cast<size_t>(ncols);
        float* xs = x_sum + static_cast<size_t>(r) * static_cast<size_t>(nb);
        for (int b = 0; b < nb; ++b) {
            float tmp[128];
            std::memcpy(tmp, xt + static_cast<size_t>(b) * 128, sizeof(tmp));
            fitq::rot128_fwd(tmp);
            std::memcpy(xr + static_cast<size_t>(b) * 128, tmp, sizeof(tmp));
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            for (int i = 0; i < 128; i += 16) {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(tmp + i));
                s1 = _mm256_add_ps(s1, _mm256_loadu_ps(tmp + i + 8));
            }
            xs[b] = hsum8(_mm256_add_ps(s0, s1));
        }
    }
}

template <int TYPE, int T>
inline void dot_row_avx2(const uint8_t* row, int nb, const float* x_rot, int ncols, const float* x_sum, float out[T]) {
    using Tr = fitq::Traits<TYPE>;
    const __m256i v_bias = _mm256_set1_epi32(Tr::kBiasInt);
    float sum_f[T];
    for (int r = 0; r < T; ++r) sum_f[r] = 0.0f;

    if constexpr (TYPE == fitq::kFITQ_T2 || TYPE == fitq::kFITQ_T4 || TYPE == fitq::kFITQ_T5) {
        const __m256i vsh_l = _mm256_setr_epi32(8, 16, 24, 0, 8, 16, 24, 0);
        const __m256i vsh_r = _mm256_setr_epi32(24, 16, 8, 32, 24, 16, 8, 32);
        const __m256i idx_wi[4] = {
            _mm256_setr_epi32(7, 7, 7, 0, 0, 0, 0, 1),
            _mm256_setr_epi32(1, 1, 1, 2, 2, 2, 2, 3),
            _mm256_setr_epi32(3, 3, 3, 4, 4, 4, 4, 5),
            _mm256_setr_epi32(5, 5, 5, 6, 6, 6, 6, 7),
        };
        const __m256i idx_wn[4] = {
            _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 1, 2),
            _mm256_setr_epi32(2, 2, 2, 3, 3, 3, 3, 4),
            _mm256_setr_epi32(4, 4, 4, 5, 5, 5, 5, 6),
            _mm256_setr_epi32(6, 6, 6, 7, 7, 7, 7, 0),
        };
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

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
            const float d = h2f_f16c(blk);
            const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
            __m256 a0[T], a1[T];
            for (int r = 0; r < T; ++r) a0[r] = a1[r] = _mm256_setzero_ps();
            for (int j = 0; j < 4; ++j) {
                const __m256i vx_hi = _mm256_permutevar8x32_epi32(vw, idx_wi[j]);
                const __m256i vx_lo = _mm256_permutevar8x32_epi32(vw, idx_wn[j]);
                const __m256i vx = _mm256_or_si256(_mm256_sllv_epi32(vx_hi, vsh_l), _mm256_srlv_epi32(vx_lo, vsh_r));
                __m256i vq;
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
                        const int wf0 = static_cast<int>(rd32_u(blk + 34 + 8 * j));
                        const int wf1 = static_cast<int>(rd32_u(blk + 34 + 8 * j + 4));
                        const __m256i vwf = _mm256_setr_epi32(wf0, wf0, wf0, wf0, wf1, wf1, wf1, wf1);
                        const __m256i vfv = _mm256_and_si256(_mm256_srlv_epi32(vwf, vsh_f2), v03);
                        vq = _mm256_add_epi32(vcv, _mm256_slli_epi32(vfv, 2));
                    } else {
                        const uint32_t u0 = rd32_u(blk + 34 + 12 * j);
                        const uint32_t u1 = rd32_u(blk + 34 + 12 * j + 4);
                        const uint32_t u2 = rd32_u(blk + 34 + 12 * j + 8);
                        const __m256i vfv = _mm256_setr_epi32(
                            static_cast<int>(u0 & 0x07070707u),
                            static_cast<int>((u0 >> 3) & 0x07070707u),
                            static_cast<int>(u1 & 0x07070707u),
                            static_cast<int>((u1 >> 3) & 0x07070707u),
                            static_cast<int>(u2 & 0x07070707u),
                            static_cast<int>((u2 >> 3) & 0x07070707u),
                            static_cast<int>(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u)),
                            static_cast<int>(((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u)));
                        const __m256i v7 = _mm256_sub_epi32(_mm256_slli_epi32(vfv, 3), vfv);
                        vq = _mm256_add_epi32(_mm256_slli_epi32(vcv, 2), v7);
                    }
                }
                const __m128i lo = _mm256_castsi256_si128(vq);
                const __m128i hi = _mm256_extracti128_si256(vq, 1);
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), v_bias));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), v_bias));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), v_bias));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), v_bias));
                const int xoff = b * 128 + j * 32;
                for (int r = 0; r < T; ++r) {
                    const float* xr = x_rot + static_cast<size_t>(r) * static_cast<size_t>(ncols) + xoff;
                    a0[r] = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xr), a0[r]);
                    a1[r] = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xr + 8), a1[r]);
                    a0[r] = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xr + 16), a0[r]);
                    a1[r] = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xr + 24), a1[r]);
                }
            }
            for (int r = 0; r < T; ++r) {
                const float dot_b = hsum8(_mm256_add_ps(a0[r], a1[r])) -
                                    Tr::kCentreRem * x_sum[static_cast<size_t>(r) * static_cast<size_t>(nb) + b];
                sum_f[r] += d * dot_b;
            }
        }
    } else {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
            const float d = h2f_f16c(blk);
            uint32_t w[Tr::kW128];
            std::memcpy(w, blk + 2, sizeof(w));
            __m256 a0[T], a1[T];
            for (int r = 0; r < T; ++r) a0[r] = a1[r] = _mm256_setzero_ps();
            for (int g = 0; g < 8; ++g) {
                const uint32_t q0 = Tr::decode_step(w, 4 * g + 0);
                const uint32_t q1 = Tr::decode_step(w, 4 * g + 1);
                const uint32_t q2 = Tr::decode_step(w, 4 * g + 2);
                const uint32_t q3 = Tr::decode_step(w, 4 * g + 3);
                const uint64_t q01 = static_cast<uint64_t>(q0) | (static_cast<uint64_t>(q1) << 32);
                const uint64_t q23 = static_cast<uint64_t>(q2) | (static_cast<uint64_t>(q3) << 32);
                const __m256 f01 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(q01))), v_bias));
                const __m256 f23 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(q23))), v_bias));
                const int xoff = b * 128 + g * 16;
                for (int r = 0; r < T; ++r) {
                    const float* xr = x_rot + static_cast<size_t>(r) * static_cast<size_t>(ncols) + xoff;
                    a0[r] = _mm256_fmadd_ps(f01, _mm256_loadu_ps(xr), a0[r]);
                    a1[r] = _mm256_fmadd_ps(f23, _mm256_loadu_ps(xr + 8), a1[r]);
                }
            }
            for (int r = 0; r < T; ++r) {
                const float dot_b = hsum8(_mm256_add_ps(a0[r], a1[r])) -
                                    Tr::kCentreRem * x_sum[static_cast<size_t>(r) * static_cast<size_t>(nb) + b];
                sum_f[r] += d * dot_b;
            }
        }
    }
    for (int r = 0; r < T; ++r) out[r] = sum_f[r];
}

template <int T>
inline void dot_row_dispatch(int type, const uint8_t* row, int nb, const float* x_rot, int ncols, const float* x_sum,
                             float out[T]) {
    switch (type) {
    case fitq::kFITQ_T2:   dot_row_avx2<fitq::kFITQ_T2, T>(row, nb, x_rot, ncols, x_sum, out); break;
    case fitq::kFITQ_T2P5: dot_row_avx2<fitq::kFITQ_T2P5, T>(row, nb, x_rot, ncols, x_sum, out); break;
    case fitq::kFITQ_T3:   dot_row_avx2<fitq::kFITQ_T3, T>(row, nb, x_rot, ncols, x_sum, out); break;
    case fitq::kFITQ_T3P5: dot_row_avx2<fitq::kFITQ_T3P5, T>(row, nb, x_rot, ncols, x_sum, out); break;
    case fitq::kFITQ_T4:   dot_row_avx2<fitq::kFITQ_T4, T>(row, nb, x_rot, ncols, x_sum, out); break;
    case fitq::kFITQ_T5:   dot_row_avx2<fitq::kFITQ_T5, T>(row, nb, x_rot, ncols, x_sum, out); break;
    default:
        basalt::log::error("basalt", "fitq_avx2: unsupported type %d", type);
        std::exit(1);
    }
}

template <int T>
void gu_chunk_avx2(const NativeFmt& f, const uint8_t* blob, const float* x_rot, const float* x_sum,
                   float* const* ff, int r0, int r1) {
    const int ncols = static_cast<int>(f.n_embd);
    const int nb = ncols / 128;
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    float gv[T], uv[T];
    for (int r = r0; r < r1; ++r) {
        if (r + 2 < r1) {
            pf_bytes(blob + static_cast<size_t>(r + 2) * f.gu_row, f.gu_row);
            pf_bytes(blob + f.up_off + static_cast<size_t>(r + 2) * f.up_row, f.up_row);
        }
        dot_row_dispatch<T>(f.gu_type, blob + static_cast<size_t>(r) * f.gu_row, nb, x_rot, ncols, x_sum, gv);
        dot_row_dispatch<T>(f.up_type, blob + f.up_off + static_cast<size_t>(r) * f.up_row, nb, x_rot, ncols, x_sum, uv);
        for (int t = 0; t < T; ++t) ff[t][r] = swiglu(glu, gv[t], uv[t]);
    }
}

template <int T>
void down_chunk_avx2(const NativeFmt& f, const uint8_t* blob, const float* h_rot, const float* h_sum,
                     float* const* out, int r0, int r1) {
    const int ncols = static_cast<int>(f.n_ff);
    const int nb = ncols / 128;
    const uint8_t* base = blob + f.down_off;
    float dv[T];
    for (int r = r0; r < r1; ++r) {
        if (r + 2 < r1) pf_bytes(base + static_cast<size_t>(r + 2) * f.d_row, f.d_row);
        dot_row_dispatch<T>(f.d_type, base + static_cast<size_t>(r) * f.d_row, nb, h_rot, ncols, h_sum, dv);
        for (int t = 0; t < T; ++t) out[t][r] = dv[t];
    }
}

}  // namespace

void fitq_gu_rows_avx2(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                       int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int ncols = static_cast<int>(f.n_embd);
    const int nb = ncols / 128;
    thread_local std::vector<float> x_rot, x_sum;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int tn = (nt - t0 < 4) ? (nt - t0) : 4;
        x_rot.resize(static_cast<size_t>(tn) * static_cast<size_t>(ncols));
        x_sum.resize(static_cast<size_t>(tn) * static_cast<size_t>(nb));
        prepare_x_avx2(act + t0, tn, ncols, x_rot.data(), x_sum.data());
        switch (tn) {
        case 1: gu_chunk_avx2<1>(f, blob, x_rot.data(), x_sum.data(), ff + t0, r0, r1); break;
        case 2: gu_chunk_avx2<2>(f, blob, x_rot.data(), x_sum.data(), ff + t0, r0, r1); break;
        case 3: gu_chunk_avx2<3>(f, blob, x_rot.data(), x_sum.data(), ff + t0, r0, r1); break;
        default: gu_chunk_avx2<4>(f, blob, x_rot.data(), x_sum.data(), ff + t0, r0, r1); break;
        }
    }
}

void fitq_down_rows_avx2(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int ncols = static_cast<int>(f.n_ff);
    const int nb = ncols / 128;
    thread_local std::vector<float> h_rot, h_sum;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int tn = (nt - t0 < 4) ? (nt - t0) : 4;
        h_rot.resize(static_cast<size_t>(tn) * static_cast<size_t>(ncols));
        h_sum.resize(static_cast<size_t>(tn) * static_cast<size_t>(nb));
        prepare_x_avx2(h + t0, tn, ncols, h_rot.data(), h_sum.data());
        switch (tn) {
        case 1: down_chunk_avx2<1>(f, blob, h_rot.data(), h_sum.data(), out + t0, r0, r1); break;
        case 2: down_chunk_avx2<2>(f, blob, h_rot.data(), h_sum.data(), out + t0, r0, r1); break;
        case 3: down_chunk_avx2<3>(f, blob, h_rot.data(), h_sum.data(), out + t0, r0, r1); break;
        default: down_chunk_avx2<4>(f, blob, h_rot.data(), h_sum.data(), out + t0, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
