// amperite/sm86/include/basalt/kernels/narrow_bf16.cuh - sm_86 twin of include/basalt/kernels/narrow_bf16.cuh.
// Uses __byte_perm lookup tables for exact E2M1 -> BF16 decode on Ampere without the per-nibble branch chain.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

namespace basalt::kernels {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
#define BASALT_NARROW_SOFT 1
#else
#define BASALT_NARROW_SOFT 0
#endif

/// a * b per half, rounded once (exact for the products below)
__device__ __forceinline__ unsigned bf16x2_mul_rn(unsigned a, unsigned b) {
    unsigned d;
#if BASALT_NARROW_SOFT
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
#else
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
#endif
    return d;
}

/// one E4M3 byte as bf16 bits (exact; NaN as the canonical bf16 NaN), branchless on sm_86
__device__ __forceinline__ unsigned e4m3_bf16_soft(unsigned b) {
    const unsigned s = (b & 0x80u) << 8;
    const unsigned mag = b & 0x7Fu;
    const unsigned h = ((mag << 7) & 0x3F80u);
    const float f = __half2float(*reinterpret_cast<const __half*>(&h)) * 256.0f;
    const unsigned norm = s | (__float_as_uint(f) >> 16);
    return (mag == 0x7Fu) ? 0x7FFFu : norm;
}

/// four bytes of E2M1 pairs -> 4x f16x2 (exact, zero lo byte, single prmt per 4 values)
__device__ __forceinline__ void e2m1x8_f16x2_narrow(unsigned w, unsigned (&h)[4]) {
    const unsigned idx = w & 0x77777777u;
    const unsigned hi0 = __byte_perm(0x3E3C3800u, 0x46444240u, idx);
    const unsigned hi1 = __byte_perm(0x3E3C3800u, 0x46444240u, idx >> 16);
    h[0] = ((hi0 & 0x000000FFu) << 8) | ((hi0 & 0x0000FF00u) << 16) | ((w << 12) & 0x8000u) | ((w << 24) & 0x80000000u);
    h[1] = ((hi0 & 0x00FF0000u) >> 8) | (hi0 & 0xFF000000u)         | ((w << 4)  & 0x8000u) | ((w << 16) & 0x80000000u);
    h[2] = ((hi1 & 0x000000FFu) << 8) | ((hi1 & 0x0000FF00u) << 16) | ((w >> 4)  & 0x8000u) | ((w << 8)  & 0x80000000u);
    h[3] = ((hi1 & 0x00FF0000u) >> 8) | (hi1 & 0xFF000000u)         | ((w >> 12) & 0x8000u) | (w         & 0x80000000u);
}

/// two E4M3 bytes (the low 16 bits of x, the low byte .x) as fp32, exact
__device__ __forceinline__ float2 e4m3x2_float2(unsigned x) {
    const unsigned t = __byte_perm(x, 0u, 0x4140u);   // bytes [b0, 0, b1, 0]
    const unsigned h = ((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    return make_float2(f.x * 256.0f, f.y * 256.0f);
}

/// one E2M1 nibble as bf16 bits (exact): magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6
__device__ __forceinline__ unsigned e2m1_bf16_soft(unsigned n) {
    const unsigned m = n & 7u;
    const unsigned hi = __byte_perm(0x3F3F3F00u, 0x40404040u, m) & 0xFFu;
    const unsigned lo = __byte_perm(0xC0800000u, 0xC0804000u, m) & 0xFFu;
    return ((n & 8u) << 12) | (hi << 8) | lo;
}

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
    unsigned f;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return f16x2_bf16x2(f);
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
    unsigned f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_NARROW_SOFT
    return e4m3_bf16_soft(x & 0xFFu) | (e4m3_bf16_soft((x >> 8) & 0xFFu) << 16);
#elif BASALT_CVT_BF16X2_NARROW
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_NARROW_SOFT
    // Byte-perm tables for E2M1 magnitudes 0..7 in BF16:
    //   hi: [0x00, 0x3F, 0x3F, 0x3F | 0x40, 0x40, 0x40, 0x40]
    //   lo: [0x00, 0x00, 0x80, 0xC0 | 0x00, 0x40, 0x80, 0xC0]
    const unsigned idx = w & 0x77777777u;
    const unsigned hi0 = __byte_perm(0x3F3F3F00u, 0x40404040u, idx);
    const unsigned lo0 = __byte_perm(0xC0800000u, 0xC0804000u, idx);
    const unsigned hi1 = __byte_perm(0x3F3F3F00u, 0x40404040u, idx >> 16);
    const unsigned lo1 = __byte_perm(0xC0800000u, 0xC0804000u, idx >> 16);
    const unsigned sg0 = ((w << 12) & 0x8000u) | ((w << 24) & 0x80000000u);
    const unsigned sg1 = ((w << 4)  & 0x8000u) | ((w << 16) & 0x80000000u);
    const unsigned sg2 = ((w >> 4)  & 0x8000u) | ((w << 8)  & 0x80000000u);
    const unsigned sg3 = ((w >> 12) & 0x8000u) | (w         & 0x80000000u);
    h[0] = bf16x2_mul_rn(__byte_perm(lo0, hi0, 0x5140u) | sg0, sc);
    h[1] = bf16x2_mul_rn(__byte_perm(lo0, hi0, 0x7362u) | sg1, sc);
    h[2] = bf16x2_mul_rn(__byte_perm(lo1, hi1, 0x5140u) | sg2, sc);
    h[3] = bf16x2_mul_rn(__byte_perm(lo1, hi1, 0x7362u) | sg3, sc);
#elif BASALT_CVT_BF16X2_NARROW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(h[i]) : "r"(t[i]), "r"(sc));
#endif
}

}  // namespace basalt::kernels
