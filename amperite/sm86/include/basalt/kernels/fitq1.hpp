// amperite/sm86/include/basalt/kernels/fitq1.hpp
// The code types of FITQ 1.0 .fitq files and the reference decode of one 16 x 16 tile.
// Format: github.com/Morrowmake/fitq, FORMAT.md (CC BY 4.0, Copyright 2026 Morrowmake); decoder after its section 6.6.
//
// A tile is one stream of 64 steps of 4 weights: value p = 4t + v is weight (p / 16, p % 16) of the tile. The stream of
// a code of kS bits a step is 2 kS u32 words: a tail-biting MSB-first coarse stream of kS_c bits a step (2 kS_c words),
// then the fine bits, f a weight, one byte lane a weight.
#pragma once

#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define FITQ1_HD __host__ __device__ __forceinline__
#else
#define FITQ1_HD inline
#endif

namespace basalt::kernels::fitq1 {

enum Code : int { kT2 = 0, kT2P5, kT3, kT3P5, kT4, kT5, kT6, kCodes };
// A dense matrix stored as plain bytes [N][K]: value = s_row (q - 128), the unit 1.
inline constexpr int kPlain8 = kCodes;

inline constexpr int kTile = 16;

struct CodeInfo {
    int ks, ks_c, window, f, sc, delta, c256;
};

inline constexpr CodeInfo kCode[kCodes + 1] = {
    {8, 8, 32, 0, 1, 0, 32347}, {10, 10, 32, 0, 1, 0, 32347}, {12, 12, 32, 0, 1, 0, 32347}, {14, 6, 24, 2, 1, 4, 5376},
    {16, 8, 32, 2, 1, 4, 7296}, {20, 8, 32, 3, 4, 7, 29312},  {24, 8, 32, 4, 4, 3, 28800}, {0, 0, 0, 0, 0, 0, 32768},
};

// The multipliers by step phase, for host SIMD (kSyAv, kK0, kK1) and as function locals in device code.
#define FITQ1_K_SYAV 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu
#define FITQ1_K0 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
#define FITQ1_K1 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
inline constexpr uint32_t kSyAv[4] = {FITQ1_K_SYAV};
inline constexpr uint32_t kK0[4] = {FITQ1_K0};
inline constexpr uint32_t kK1[4] = {FITQ1_K1};

inline constexpr int tile_words(int code) { return 2 * kCode[code].ks; }

FITQ1_HD uint32_t fine_word(const uint32_t* wf, int f, int t) {
    if (f == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f == 4) return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    // eight steps in three words, selected without branches (the lanes of a warp hold different steps)
    const uint32_t* u = wf + 3 * (t >> 3);
    const int s = t & 7;
    const uint32_t plain = (u[s < 6 ? s >> 1 : 2] >> (3 * (s & 1))) & 0x07070707u;
    const uint32_t six = ((u[0] >> 6) & 0x03030303u) | ((u[1] >> 4) & 0x04040404u);
    const uint32_t seven = ((u[1] >> 7) & 0x01010101u) | ((u[2] >> 5) & 0x06060606u);
    return s < 6 ? plain : (s == 6 ? six : seven);
}

// The multiplier of step phase p from a table's four words.  A select, not an array: device code would keep an array
// indexed at run time in local memory and read it at every step.
FITQ1_HD uint32_t by_phase(int p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return p < 2 ? (p == 0 ? a : b) : (p == 2 ? c : d);
}

// Step t's four values (byte v = value 4t + v) of the tile stream at w.
template <int CODE>
FITQ1_HD uint32_t step_values(const uint32_t* w, int t) {
    constexpr CodeInfo c = kCode[CODE];
    constexpr int bits = 64 * c.ks_c, words = 2 * c.ks_c;
    const int start = ((t + 1) * c.ks_c - c.window + bits) % bits;   // the window ends before bit (t + 1) kS_c
    const int i = start >> 5, s = start & 31;
    uint32_t x = s ? (w[i] << s) | (w[(i + 1) % words] >> (32 - s)) : w[i];
    x >>= 32 - c.window;
    const int phase = t & 3;
    if constexpr (c.f == 0) {
        const uint32_t r1 = x * by_phase(phase, FITQ1_K_SYAV);
        return (r1 & 0x87878787u) * 0x11u + r1;
    } else {
        const uint32_t a = x * by_phase(phase, FITQ1_K0);
        uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        if constexpr (CODE != kT3P5) cv += (x * by_phase(phase, FITQ1_K1)) & 0x0F0F0F0Fu;
        return cv * static_cast<uint32_t>(c.sc) + fine_word(w + words, c.f, t) * static_cast<uint32_t>(c.delta);
    }
}

// The 256 values of a tile, in ring order (row major).
inline void decode_tile(const uint32_t* w, int code, uint8_t q[256]) {
    auto run = [&](auto k) {
        for (int t = 0; t < 64; ++t) {
            const uint32_t r = step_values<decltype(k)::value>(w, t);
            for (int v = 0; v < 4; ++v) q[4 * t + v] = static_cast<uint8_t>(r >> (8 * v));
        }
    };
    switch (code) {
    case kT2: run(std::integral_constant<int, kT2>{}); break;
    case kT2P5: run(std::integral_constant<int, kT2P5>{}); break;
    case kT3: run(std::integral_constant<int, kT3>{}); break;
    case kT3P5: run(std::integral_constant<int, kT3P5>{}); break;
    case kT4: run(std::integral_constant<int, kT4>{}); break;
    case kT5: run(std::integral_constant<int, kT5>{}); break;
    default: run(std::integral_constant<int, kT6>{}); break;
    }
}

}  // namespace basalt::kernels::fitq1
