// amperite/sm86/kernels/cpu/fitq1_avx2.cpp
// FITQ 1.0 rows on AVX2: eight steps (two tile rows) decode in one register and multiply the 16 activations of the
// tile's columns. Built again with AVX-VNNI by fitq1_avx2_vnni.cpp.
#include "basalt/kernels/cpu/fitq1_cpu.hpp"
#include "basalt/log.hpp"

#include <cstdlib>
#include <cstring>
#include <immintrin.h>

namespace basalt::kernels::cpu {
namespace {

using namespace basalt::kernels::fitq1;

// Where the eight windows of steps 8g .. 8g + 7 are in the byte-swapped coarse stream: a 16-byte load, the four bytes
// of each window and the four a byte later, and the bit shift between them.
struct Group {
    int off;
    alignas(32) uint8_t m0[32], m1[32];
    alignas(32) int32_t sl[8], sr[8];
};

struct Windows {
    Group g[8];
};

Windows make_windows(int code) {
    const CodeInfo& c = kCode[code];
    const int bits = 64 * c.ks_c;
    Windows w{};
    for (int g = 0; g < 8; ++g) {
        Group& gr = w.g[g];
        const int first = ((8 * g + 1) * c.ks_c - c.window + bits) % bits;
        gr.off = first >> 3;
        for (int l = 0; l < 8; ++l) {
            const int bit = (first & 7) + l * c.ks_c, b = bit >> 3, s = bit & 7;
            for (int k = 0; k < 4; ++k) {   // byte b is the window's most significant
                gr.m0[4 * l + k] = static_cast<uint8_t>(b + 3 - k);
                gr.m1[4 * l + k] = static_cast<uint8_t>(b + 4 - k < 16 ? b + 4 - k : 0x80);
            }
            gr.sl[l] = s;
            gr.sr[l] = 8 - s;
        }
    }
    return w;
}

inline __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

inline __m256i nib(__m256i v) { return _mm256_and_si256(v, _mm256_set1_epi32(0x0F0F0F0F)); }

// The fine values of steps 8g .. 8g + 7 (f bits a weight).
template <int F>
inline __m256i fine(const uint32_t* wf, int g) {
    const uint32_t* u = wf + (F == 2 ? 2 : (F == 3 ? 3 : 4)) * g;
    const __m256i v = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u)));
    if constexpr (F == 2) {
        const __m256i x = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));
        return _mm256_and_si256(_mm256_srlv_epi32(x, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)),
                                _mm256_set1_epi32(0x03030303));
    } else if constexpr (F == 4) {
        const __m256i x = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
        return nib(_mm256_srlv_epi32(x, _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4)));
    } else {
        const __m256i a = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 0, 1)),
                              _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7)),
            _mm256_setr_epi32(0x07070707, 0x07070707, 0x07070707, 0x07070707, 0x07070707, 0x07070707, 0x03030303,
                              0x01010101));
        const __m256i b = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 1, 2)),
                              _mm256_setr_epi32(32, 32, 32, 32, 32, 32, 4, 5)),
            _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606));
        return _mm256_or_si256(a, b);
    }
}

// One tile's 256 values: q[g] holds rows 2g and 2g + 1.
template <int CODE>
inline void decode(const uint32_t* w, const Windows& win, __m256i q[8]) {
    constexpr CodeInfo c = kCode[CODE];
    constexpr int bytes = 8 * c.ks_c;   // of the coarse stream
    alignas(32) uint8_t s[96 + 32];
    const __m256i bswap = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5,
                                           4, 11, 10, 9, 8, 15, 14, 13, 12);
    for (int k = 0; k < 2 * c.ks_c; k += 4)   // words to stream order (2 ks_c is a multiple of 4)
        _mm_store_si128(reinterpret_cast<__m128i*>(s + 4 * k),
                        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k)),
                                         _mm256_castsi256_si128(bswap)));
    std::memcpy(s + bytes, s, 32);   // the windows that run past the end of the ring
    alignas(32) uint32_t wf[36] = {};
    if constexpr (c.f != 0) std::memcpy(wf, w + 2 * c.ks_c, static_cast<size_t>(8 * c.f) * sizeof(uint32_t));

    const __m256i k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c.f ? kK0 : kSyAv)));
    const __m256i k1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kK1)));
    for (int g = 0; g < 8; ++g) {
        const Group& gr = win.g[g];
        const __m256i src = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + gr.off)));
        __m256i x = _mm256_or_si256(_mm256_sllv_epi32(_mm256_shuffle_epi8(src, load256(gr.m0)), load256(gr.sl)),
                                    _mm256_srlv_epi32(_mm256_shuffle_epi8(src, load256(gr.m1)), load256(gr.sr)));
        if constexpr (c.window == 24) x = _mm256_srli_epi32(x, 8);
        const __m256i a = _mm256_mullo_epi32(x, k0);
        if constexpr (c.f == 0) {
            const __m256i m = _mm256_and_si256(a, _mm256_set1_epi32(static_cast<int>(0x87878787u)));
            q[g] = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(m, 4), m), a);
        } else {
            __m256i cv = _mm256_add_epi32(nib(a), nib(_mm256_srli_epi32(a, 4)));
            if constexpr (CODE != kT3P5) cv = _mm256_add_epi32(cv, nib(_mm256_mullo_epi32(x, k1)));
            if constexpr (c.sc == 4) cv = _mm256_slli_epi32(cv, 2);
            const __m256i f = fine<c.f>(wf, g);
            __m256i fd;
            if constexpr (c.delta == 3) {
                fd = _mm256_add_epi32(_mm256_add_epi32(f, f), f);
            } else if constexpr (c.delta == 4) {
                fd = _mm256_slli_epi32(f, 2);
            } else {
                fd = _mm256_sub_epi32(_mm256_slli_epi32(f, 3), f);
            }
            q[g] = _mm256_add_epi32(cv, fd);
        }
    }
}

// acc + the sums of four u8 x s8 products.
inline __m256i dot4(__m256i acc, __m256i q, __m256i a) {
#if defined(BASALT_FITQ_VNNI)
    return _mm256_dpbusd_avx_epi32(acc, q, a);
#else
    // no saturating pair sum: the even and the odd bytes as int16
    const __m256i lo = _mm256_set1_epi16(0x00FF);
    const __m256i even = _mm256_madd_epi16(_mm256_and_si256(q, lo), _mm256_srai_epi16(_mm256_slli_epi16(a, 8), 8));
    const __m256i odd = _mm256_madd_epi16(_mm256_srli_epi16(q, 8), _mm256_srai_epi16(a, 8));
    return _mm256_add_epi32(acc, _mm256_add_epi32(even, odd));
#endif
}

inline int32_t hsum4(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

template <int CODE, int T>
void tile_rows(const Fitq1Matrix& m, const Windows& win, const Fitq1Act* acts, float* const* out, int r0, int r1) {
    constexpr int words = tile_words(CODE);
    const int kt = m.cols / kTile;
    for (int i = r0 / kTile; i < r1 / kTile; ++i) {
        __m256i acc[T][8];
        for (int t = 0; t < T; ++t)
            for (int g = 0; g < 8; ++g) acc[t][g] = _mm256_setzero_si256();
        const uint32_t* row = m.streams + static_cast<size_t>(i) * kt * words;
        for (int j = 0; j < kt; ++j) {
            __m256i q[8];
            decode<CODE>(row + static_cast<size_t>(j) * words, win, q);
            for (int t = 0; t < T; ++t) {
                const __m256i a = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(acts[t].a + 16 * j)));
                for (int g = 0; g < 8; ++g) acc[t][g] = dot4(acc[t][g], q[g], a);
            }
        }
        for (int t = 0; t < T; ++t)
            for (int g = 0; g < 8; ++g) {
                const int r = 16 * i + 2 * g;
                out[t][r] = fitq1_value(m, acts[t], hsum4(_mm256_castsi256_si128(acc[t][g])), r);
                out[t][r + 1] = fitq1_value(m, acts[t], hsum4(_mm256_extracti128_si256(acc[t][g], 1)), r + 1);
            }
    }
}

template <int CODE>
void code_rows(const Fitq1Matrix& m, const Fitq1Act* acts, int nt, float* const* out, int r0, int r1) {
    static const Windows win = make_windows(CODE);
    switch (nt) {
    case 1: tile_rows<CODE, 1>(m, win, acts, out, r0, r1); break;
    case 2: tile_rows<CODE, 2>(m, win, acts, out, r0, r1); break;
    case 3: tile_rows<CODE, 3>(m, win, acts, out, r0, r1); break;
    case 4: tile_rows<CODE, 4>(m, win, acts, out, r0, r1); break;
    case 5: tile_rows<CODE, 5>(m, win, acts, out, r0, r1); break;
    case 6: tile_rows<CODE, 6>(m, win, acts, out, r0, r1); break;
    case 7: tile_rows<CODE, 7>(m, win, acts, out, r0, r1); break;
    default: tile_rows<CODE, 8>(m, win, acts, out, r0, r1); break;
    }
}

}  // namespace

#if !defined(BASALT_FITQ_VNNI)
#define BASALT_FITQ_EXPORT(name) name
#endif

void BASALT_FITQ_EXPORT(fitq1_rows_avx2)(const Fitq1Matrix& m, const Fitq1Act* acts, int nt, float* const* out, int r0,
                                         int r1) {
    switch (m.code) {
    case kT2:   code_rows<kT2>(m, acts, nt, out, r0, r1); break;
    case kT2P5: code_rows<kT2P5>(m, acts, nt, out, r0, r1); break;
    case kT3:   code_rows<kT3>(m, acts, nt, out, r0, r1); break;
    case kT3P5: code_rows<kT3P5>(m, acts, nt, out, r0, r1); break;
    case kT4:   code_rows<kT4>(m, acts, nt, out, r0, r1); break;
    case kT5:   code_rows<kT5>(m, acts, nt, out, r0, r1); break;
    case kT6:   code_rows<kT6>(m, acts, nt, out, r0, r1); break;
    default:
        basalt::log::error("basalt", "fitq1: unsupported code %d", m.code);
        std::exit(1);
    }
    fitq1_rotate_out(m, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
