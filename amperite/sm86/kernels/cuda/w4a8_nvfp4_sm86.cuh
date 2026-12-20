// amperite/sm86/kernels/cuda/w4a8_nvfp4_sm86.cuh - exact per-16 W4A8 NVFP4 decode kernels for sm_86.
// Weights stay exact (E2M1*2 in [-12, +12], exact per-16 UE4M3 scale applied in fp32); only activations are
// symmetrically quantized per row to int8. Uses dp4a at T=1 and mma.m16n8k32.s32.s8.s8.s32 with cp.async-staged
// activations at T=2..16.
#pragma once

#include "basalt/kernels/w4a8_nvfp4_sm86.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

namespace basalt::kernels::wgemm::detail {
namespace {

__device__ __forceinline__ unsigned w4a8_smem_u32(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

template <int N>
__device__ __forceinline__ void w4a8_cp_async(void* smem, const void* gmem) {
    const unsigned s = w4a8_smem_u32(smem);
    if constexpr (N == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s), "l"(gmem), "n"(N));
}

__device__ __forceinline__ void w4a8_cp_async_z16(void* smem, const void* gmem, bool valid) {
    const unsigned s = w4a8_smem_u32(smem);
    const unsigned n = valid ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void w4a8_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void w4a8_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ uint4 w4a8_ld_nc16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void w4a8_mma_s8_k16(int (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Decode 8 E2M1 nibbles in w to two int8x4 words representing exact 2 * E2M1 values in [-12, +12].
__device__ __forceinline__ void w4a8_e2m1x8_s8x4(unsigned w, unsigned& d0, unsigned& d1) {
    const unsigned p0 = __byte_perm(0x03020100u, 0x0C080604u, w);
    const unsigned n0 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, w);
    const unsigned w1 = w >> 16;
    const unsigned p1 = __byte_perm(0x03020100u, 0x0C080604u, w1);
    const unsigned n1 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, w1);
    unsigned s0, s1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(s0) : "r"(0x80808080u), "r"(0x80808080u), "r"(w));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(s1) : "r"(0x80808080u), "r"(0x80808080u), "r"(w1));
    const unsigned m0 = (s0 & 0x01010101u) * 0xFFu;
    const unsigned m1 = (s1 & 0x01010101u) * 0xFFu;
    d0 = (p0 & ~m0) | (n0 & m0);
    d1 = (p1 & ~m1) | (n1 & m1);
}

// Exact UE4M3 (0..0x7E) -> fp32 * 2^-8 via fp16 bit shift (256x factor folded into epilogue).
__device__ __forceinline__ float w4a8_e4m3_raw(unsigned b) {
    const unsigned h = ((b & 0x7Fu) << 7) | ((b & 0x80u) << 8);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

// Exact UE4M3 (0..0x7E) -> fp32 via fp16 bit shift and 2^8 rescale.
__device__ __forceinline__ float w4a8_e4m3_f32(unsigned b) {
    return w4a8_e4m3_raw(b) * 256.0f;
}

__device__ __forceinline__ void w4a8_store_scalar(int epi, float* y, uint16_t* y16, int64_t ld, int col, int64_t r,
                                                  float acc, float sc) {
    if (epi == (int) Epilogue::AddBf16) {
        uint16_t* d16 = y16 + (int64_t) col * ld + r;
        *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
            __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(acc, sc))));
    } else if (epi == (int) Epilogue::Add) {
        float* dst = y + (int64_t) col * ld + r;
        *dst = __fadd_rn(*dst, __fmul_rn(acc, sc));
    } else {
        y[(int64_t) col * ld + r] = acc * sc;
    }
}

// Quantize T BF16 activation rows of length K (multiple of 8) into symmetric per-row int8 codes and fp32 scales.
__global__ void __launch_bounds__(256)
w4a8_quant_bf16_kernel(const uint16_t* __restrict__ src, int64_t K, int8_t* __restrict__ dst,
                       float* __restrict__ scales) {
    __shared__ float red[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t row = blockIdx.x;
    const int64_t K8 = K >> 3;
    const uint4* s8 = reinterpret_cast<const uint4*>(src + row * K);
    uint2* d8 = reinterpret_cast<uint2*>(dst + row * K);
    float mx = 0.0f;
    for (int64_t i = tid; i < K8; i += 256) {
        const uint4 raw = s8[i];
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = lane < 8 ? red[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        red[0] = t;
    }
    __syncthreads();
    const float rmax = red[0];
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    if (tid == 0) scales[row] = rmax * (1.0f / 127.0f);
    for (int64_t i = tid; i < K8; i += 256) {
        const uint4 raw = s8[i];
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        const int q0 = max(-127, min(127, __float2int_rn(a0.x * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(a0.y * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(a1.x * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(a1.y * inv)));
        const int q4 = max(-127, min(127, __float2int_rn(a2.x * inv)));
        const int q5 = max(-127, min(127, __float2int_rn(a2.y * inv)));
        const int q6 = max(-127, min(127, __float2int_rn(a3.x * inv)));
        const int q7 = max(-127, min(127, __float2int_rn(a3.y * inv)));
        uint2 out;
        out.x = (unsigned) (q0 & 0xFF) | ((unsigned) (q1 & 0xFF) << 8) | ((unsigned) (q2 & 0xFF) << 16) |
                ((unsigned) (q3 & 0xFF) << 24);
        out.y = (unsigned) (q4 & 0xFF) | ((unsigned) (q5 & 0xFF) << 8) | ((unsigned) (q6 & 0xFF) << 16) |
                ((unsigned) (q7 & 0xFF) << 24);
        d8[i] = out;
    }
}

struct W4a8Args {
    const uint8_t* w[2];
    const uint8_t* sp[2];
    const float* scale[2];
    float* y;
    uint16_t* y16;
    int64_t ld_y;
    uint16_t* act_out;
    const int8_t* act;
    const float* asc;
    float* partial;
    int32_t* tickets;
    int64_t rows, K;
    int T, tiles, epi, ks, cps, nchunks;
};

// Streaming T=1 dp4a kernel: one warp per row, exact per-16 UE4M3 scaling in fp32.
template <int WARPS, int NM>
__global__ void __launch_bounds__(32 * WARPS, 1)
w4a8_dp4a_t1_kernel(const W4a8Args a) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t row_bytes = a.K / 2;
    const int64_t nblk64 = a.K / 64;
    const int64_t n32 = a.K / 32;
    const int64_t rstep = (int64_t) gridDim.x * WARPS;
    for (int64_t row = (int64_t) blockIdx.x * WARPS + warp; row < a.rows; row += rstep) {
        float acc[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) acc[m] = 0.0f;
        const int64_t row_tile = (row >> 7) * nblk64;
        const int sc_off = (int) ((row & 31) * 16 + ((row & 127) >> 5) * 4);
        for (int64_t c = lane; c < n32; c += 32) {
            const uint4 x0 = w4a8_ld_nc16(a.act + c * 32);
            const uint4 x1 = w4a8_ld_nc16(a.act + c * 32 + 16);
            const int64_t kb = c >> 1;
            const int h = (int) (c & 1) * 2;
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const uint4 wv = w4a8_ld_nc16(a.w[m] + row * row_bytes + c * 16);
                const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(a.sp[m] + (row_tile + kb) * 512 + sc_off + h);
                unsigned q0, q1, q2, q3, q4, q5, q6, q7;
                w4a8_e2m1x8_s8x4(wv.x, q0, q1);
                w4a8_e2m1x8_s8x4(wv.y, q2, q3);
                w4a8_e2m1x8_s8x4(wv.z, q4, q5);
                w4a8_e2m1x8_s8x4(wv.w, q6, q7);
                int d0 = 0, d1 = 0;
                d0 = __dp4a((int) q0, (int) x0.x, d0);
                d0 = __dp4a((int) q1, (int) x0.y, d0);
                d0 = __dp4a((int) q2, (int) x0.z, d0);
                d0 = __dp4a((int) q3, (int) x0.w, d0);
                d1 = __dp4a((int) q4, (int) x1.x, d1);
                d1 = __dp4a((int) q5, (int) x1.y, d1);
                d1 = __dp4a((int) q6, (int) x1.z, d1);
                d1 = __dp4a((int) q7, (int) x1.w, d1);
                acc[m] = fmaf((float) d0, w4a8_e4m3_f32(sc2 & 0xFFu),
                              fmaf((float) d1, w4a8_e4m3_f32(sc2 >> 8), acc[m]));
            }
        }
        float v0 = acc[0];
        for (int off = 16; off > 0; off >>= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, off);
        if constexpr (NM == 2) {
            float v1 = acc[1];
            for (int off = 16; off > 0; off >>= 1) v1 += __shfl_xor_sync(0xffffffffu, v1, off);
            if (lane == 0) {
                const float sa = a.asc[0] * 0.5f;
                const float sg = (a.scale[0] ? *a.scale[0] : 1.0f) * sa;
                const float su = (a.scale[1] ? *a.scale[1] : 1.0f) * sa;
                const float gv = v0 * sg, uv = v1 * su;
                const float hv = gv / (1.0f + expf(-gv)) * uv;
                if (a.y) a.y[row] = hv;
                if (a.act_out) a.act_out[row] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
            }
        } else {
            if (lane == 0) {
                const float sc = (a.scale[0] ? *a.scale[0] : 1.0f) * a.asc[0] * 0.5f;
                w4a8_store_scalar(a.epi, a.y, a.y16, a.ld_y, 0, row, v0, sc);
            }
        }
    }
}

// W4A8 imma kernel for T = 2..16 (NT = 1 or 2) with activations cp.async-staged inside each pipeline stage.
// Uses full-rate mma.m16n8k16.s8 (matching NVFP4's 16-element scale blocks), bank-conflict-free swizzled xs,
// and optional Split-K (ks > 1 for NM == 1) to saturate all SMs on narrow-row projections (o_proj, down_proj).
template <int RS, int NM, int CH, int ST, int NT>
__global__ void __launch_bounds__(32 * NM * (RS / 16), 1)
w4a8_imma_kernel(const W4a8Args a) {
    constexpr int kWarpsPerM = RS / 16;
    constexpr int kThreads = 32 * NM * kWarpsPerM;
    constexpr int CB = CH / 2, P = CB / 16, KB = CH / 64;
    constexpr int kScalePiece = RS / 8;
    constexpr int SB = KB * RS * 4;
    constexpr int MB = RS * CB + SB;
    constexpr int kT = NT * 8;
    constexpr int XB = kT * CH;
    constexpr int kStage = NM * MB + XB;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float xchg[NM == 2 ? RS * kT : 1];
    __shared__ bool is_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int wm = NM == 1 ? 0 : warp / kWarpsPerM;
    const int rw = warp % kWarpsPerM;
    const int64_t row_bytes = a.K / 2;
    const int nchunks = a.nchunks;
    const int ks = NM == 1 ? a.ks : 1;
    const int total_items = a.tiles * ks;
    const int G = gridDim.x;

    auto issue = [&](int tile, int kc, int stage) {
        const int64_t row0 = (int64_t) tile * RS;
        uint8_t* st = smem + stage * kStage;
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            uint8_t* sm = st + m * MB;
            for (int p = threadIdx.x; p < RS * P; p += kThreads) {
                const int r = p / P, q = p - r * P;
                const int64_t row = min(row0 + r, a.rows - 1);
                const int sw = (P >= 8) ? ((r & 3) << 1) : (P == 4 ? (((r >> 1) & 1) << 1) : 0);
                w4a8_cp_async<16>(sm + r * CB + ((q ^ sw) << 4),
                                  a.w[m] + row * row_bytes + (int64_t) kc * CB + q * 16);
            }
            const int64_t tbase = (row0 >> 7) * (a.K / 64);
            const int quart = (int) ((row0 & 127) >> 5) * 4;
            for (int p = threadIdx.x; p < KB * 32; p += kThreads) {
                const int kb = p >> 5, l = p & 31;
                w4a8_cp_async<kScalePiece>(sm + RS * CB + kb * RS * 4 + l * kScalePiece,
                                           a.sp[m] + (tbase + (int64_t) kc * KB + kb) * 512 + l * 16 + quart);
            }
        }
        uint8_t* xs = st + NM * MB;
        constexpr int nvec = kT * (CH / 16);
        for (int idx = threadIdx.x; idx < nvec; idx += kThreads) {
            const int tt = idx / (CH / 16), c16 = idx - tt * (CH / 16);
            const bool ok = tt < a.T;
            w4a8_cp_async_z16(xs + tt * CH + ((c16 ^ (tt & 7)) << 4),
                              a.act + (int64_t) (ok ? tt : 0) * a.K + (int64_t) kc * CH + c16 * 16, ok);
        }
        w4a8_cp_commit();
    };
    int iss_item = blockIdx.x, iss_q = 0;
    int iss_tile = iss_item / ks, iss_sl = iss_item - iss_tile * ks;
    int iss_c = ks > 1 ? iss_sl * a.cps : 0;
    int iss_end = ks > 1 ? min(iss_c + a.cps, nchunks) : nchunks;
    auto iss_next = [&]() {
        if (iss_item < total_items) {
            issue(iss_tile, iss_c, iss_q % ST);
            ++iss_q;
            if (++iss_c == iss_end) {
                iss_item += G;
                if (iss_item < total_items) {
                    iss_tile = iss_item / ks;
                    iss_sl = iss_item - iss_tile * ks;
                    iss_c = ks > 1 ? iss_sl * a.cps : 0;
                    iss_end = ks > 1 ? min(iss_c + a.cps, nchunks) : nchunks;
                }
            }
        } else {
            w4a8_cp_commit();
        }
    };
#pragma unroll
    for (int i = 0; i < ST - 1; ++i) iss_next();
    int q = 0;
    for (int item = blockIdx.x; item < total_items; item += G) {
        const int tile = item / ks;
        const int slice = item - tile * ks;
        const int c0 = ks > 1 ? slice * a.cps : 0;
        const int c1 = ks > 1 ? min(c0 + a.cps, nchunks) : nchunks;
        const int64_t row0 = (int64_t) tile * RS;
        float acc[NT][4];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
        for (int i = c0; i < c1; ++i, ++q) {
            iss_next();
            w4a8_cp_wait<ST - 1>();
            __syncthreads();
            const uint8_t* st = smem + (q % ST) * kStage;
            const uint8_t* sm = st + wm * MB;
            const uint8_t* xs = st + NM * MB;
            const int r0l = rw * 16 + g, r1l = r0l + 8;
            const uint8_t* q0 = sm + r0l * CB;
            const uint8_t* q1 = sm + r1l * CB;
            const int sw0 = (P >= 8) ? ((r0l & 3) << 1) : (P == 4 ? (((r0l >> 1) & 1) << 1) : 0);
            const int sw1 = (P >= 8) ? ((r1l & 3) << 1) : (P == 4 ? (((r1l >> 1) & 1) << 1) : 0);
#pragma unroll
            for (int b = 0; b < KB; ++b) {
                const uint8_t* ss = sm + RS * CB + b * RS * 4;
                const unsigned sc0_4 = *reinterpret_cast<const unsigned*>(ss + (r0l & 31) * kScalePiece + (r0l >> 5) * 4);
                const unsigned sc1_4 = *reinterpret_cast<const unsigned*>(ss + (r1l & 31) * kScalePiece + (r1l >> 5) * 4);
                const unsigned w0_0 = *reinterpret_cast<const uint16_t*>(q0 + (((2 * b + 0) ^ sw0) << 4) + 0 + c * 2);
                const unsigned w0_1 = *reinterpret_cast<const uint16_t*>(q0 + (((2 * b + 0) ^ sw0) << 4) + 8 + c * 2);
                const unsigned w0_2 = *reinterpret_cast<const uint16_t*>(q0 + (((2 * b + 1) ^ sw0) << 4) + 0 + c * 2);
                const unsigned w0_3 = *reinterpret_cast<const uint16_t*>(q0 + (((2 * b + 1) ^ sw0) << 4) + 8 + c * 2);
                const unsigned w1_0 = *reinterpret_cast<const uint16_t*>(q1 + (((2 * b + 0) ^ sw1) << 4) + 0 + c * 2);
                const unsigned w1_1 = *reinterpret_cast<const uint16_t*>(q1 + (((2 * b + 0) ^ sw1) << 4) + 8 + c * 2);
                const unsigned w1_2 = *reinterpret_cast<const uint16_t*>(q1 + (((2 * b + 1) ^ sw1) << 4) + 0 + c * 2);
                const unsigned w1_3 = *reinterpret_cast<const uint16_t*>(q1 + (((2 * b + 1) ^ sw1) << 4) + 8 + c * 2);
                unsigned a0, a1, a2, a3;
                w4a8_e2m1x8_s8x4(w0_0 | (w0_1 << 16), a0, a2);
                w4a8_e2m1x8_s8x4(w1_0 | (w1_1 << 16), a1, a3);
                const float s0_0 = w4a8_e4m3_raw(sc0_4 & 0xFFu), s1_0 = w4a8_e4m3_raw(sc1_4 & 0xFFu);
                const float s0_1 = w4a8_e4m3_raw((sc0_4 >> 8) & 0xFFu), s1_1 = w4a8_e4m3_raw((sc1_4 >> 8) & 0xFFu);
                const int o0 = (((4 * b + 0) ^ g) << 4) + c * 4;
                const int o1 = (((4 * b + 1) ^ g) << 4) + c * 4;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint8_t* xp = xs + (t * 8 + g) * CH;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(xp + o0);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(xp + o1);
                    int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                    w4a8_mma_s8_k16(d0, a0, a1, b0);
                    w4a8_mma_s8_k16(d1, a2, a3, b1);
                    acc[t][0] = fmaf((float) d0[0], s0_0, fmaf((float) d1[0], s0_1, acc[t][0]));
                    acc[t][1] = fmaf((float) d0[1], s0_0, fmaf((float) d1[1], s0_1, acc[t][1]));
                    acc[t][2] = fmaf((float) d0[2], s1_0, fmaf((float) d1[2], s1_1, acc[t][2]));
                    acc[t][3] = fmaf((float) d0[3], s1_0, fmaf((float) d1[3], s1_1, acc[t][3]));
                }
                w4a8_e2m1x8_s8x4(w0_2 | (w0_3 << 16), a0, a2);
                w4a8_e2m1x8_s8x4(w1_2 | (w1_3 << 16), a1, a3);
                const float s0_2 = w4a8_e4m3_raw((sc0_4 >> 16) & 0xFFu), s1_2 = w4a8_e4m3_raw((sc1_4 >> 16) & 0xFFu);
                const float s0_3 = w4a8_e4m3_raw((sc0_4 >> 24) & 0xFFu), s1_3 = w4a8_e4m3_raw((sc1_4 >> 24) & 0xFFu);
                const int o2 = (((4 * b + 2) ^ g) << 4) + c * 4;
                const int o3 = (((4 * b + 3) ^ g) << 4) + c * 4;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint8_t* xp = xs + (t * 8 + g) * CH;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(xp + o2);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(xp + o3);
                    int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                    w4a8_mma_s8_k16(d0, a0, a1, b0);
                    w4a8_mma_s8_k16(d1, a2, a3, b1);
                    acc[t][0] = fmaf((float) d0[0], s0_2, fmaf((float) d1[0], s0_3, acc[t][0]));
                    acc[t][1] = fmaf((float) d0[1], s0_2, fmaf((float) d1[1], s0_3, acc[t][1]));
                    acc[t][2] = fmaf((float) d0[2], s1_2, fmaf((float) d1[2], s1_3, acc[t][2]));
                    acc[t][3] = fmaf((float) d0[3], s1_2, fmaf((float) d1[3], s1_3, acc[t][3]));
                }
            }
            __syncthreads();
        }
        if constexpr (NM == 2) {
            const float sg = a.scale[0] ? *a.scale[0] : 1.0f;
            const float su = a.scale[1] ? *a.scale[1] : 1.0f;
            if (wm == 1) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = t * 8 + 2 * c + (j & 1);
                        const int rl = rw * 16 + g + 8 * (j >> 1);
                        if (col < a.T) xchg[rl * kT + col] = acc[t][j] * (su * a.asc[col] * 128.0f);
                    }
                }
            }
            __syncthreads();
            if (wm == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = t * 8 + 2 * c + (j & 1);
                        const int rl = rw * 16 + g + 8 * (j >> 1);
                        if (col >= a.T || row0 + rl >= a.rows) continue;
                        const float gv = acc[t][j] * (sg * a.asc[col] * 128.0f);
                        const float uv = xchg[rl * kT + col];
                        const float hv = gv / (1.0f + expf(-gv)) * uv;
                        if (a.y) a.y[(int64_t) col * a.ld_y + row0 + rl] = hv;
                        if (a.act_out)
                            a.act_out[(int64_t) col * a.rows + row0 + rl] =
                                __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                    }
                }
            }
            __syncthreads();
        } else if (ks > 1) {
            const float sc0 = a.scale[0] ? *a.scale[0] : 1.0f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = t * 8 + 2 * c + (j & 1);
                    const int64_t r = row0 + rw * 16 + g + 8 * (j >> 1);
                    if (col < a.T && r < a.rows) a.partial[((int64_t) slice * kT + col) * a.rows + r] = acc[t][j];
                }
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) is_last = (atomicAdd(a.tickets + tile, 1) == ks - 1);
            __syncthreads();
            if (is_last) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = t * 8 + 2 * c + (j & 1);
                        const int64_t r = row0 + rw * 16 + g + 8 * (j >> 1);
                        if (col >= a.T || r >= a.rows) continue;
                        float sum = 0.0f;
                        for (int s = 0; s < ks; ++s) sum += a.partial[((int64_t) s * kT + col) * a.rows + r];
                        w4a8_store_scalar(a.epi, a.y, a.y16, a.ld_y, col, r, sum, sc0 * a.asc[col] * 128.0f);
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0) a.tickets[tile] = 0;
            }
            __syncthreads();
        } else {
            const float sc0 = a.scale[0] ? *a.scale[0] : 1.0f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = t * 8 + 2 * c + (j & 1);
                    const int64_t r = row0 + rw * 16 + g + 8 * (j >> 1);
                    if (col >= a.T || r >= a.rows) continue;
                    w4a8_store_scalar(a.epi, a.y, a.y16, a.ld_y, col, r, acc[t][j], sc0 * a.asc[col] * 128.0f);
                }
            }
        }
    }
    w4a8_cp_wait<0>();
}

struct W4a8Buf {
    int8_t* codes = nullptr;
    float* scales = nullptr;
    float* partial = nullptr;
    int32_t* tickets = nullptr;
    size_t cap = 0;
    size_t part_cap = 0;
    size_t tick_cap = 0;
};

W4a8Buf w4a8_scratch(cudaStream_t st, size_t need_bytes, size_t need_part_floats, size_t need_tickets) {
    static std::mutex mu;
    static std::map<std::pair<int, cudaStream_t>, W4a8Buf> pool;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    W4a8Buf& b = pool[{dev, st}];
    if (b.cap < need_bytes) {
        if (b.codes) cudaFree(b.codes);
        if (b.scales) cudaFree(b.scales);
        const size_t cap = std::max<size_t>(need_bytes, (size_t) 16 * 32768);
        if (cudaMalloc(&b.codes, cap) != cudaSuccess || cudaMalloc(&b.scales, 64 * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            basalt::log::error("basalt", "w4a8_nvfp4: out of memory for activation buffer");
            std::exit(1);
        }
        b.cap = cap;
    }
    if (need_part_floats > b.part_cap) {
        if (b.partial) cudaFree(b.partial);
        const size_t pcap = std::max<size_t>(need_part_floats, (size_t) 4 * 16 * 16384);
        if (cudaMalloc(&b.partial, pcap * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            basalt::log::error("basalt", "w4a8_nvfp4: out of memory for split-k buffer");
            std::exit(1);
        }
        b.part_cap = pcap;
    }
    if (need_tickets > b.tick_cap) {
        if (b.tickets) cudaFree(b.tickets);
        const size_t tcap = std::max<size_t>(need_tickets, (size_t) 1024);
        if (cudaMalloc(&b.tickets, tcap * sizeof(int32_t)) != cudaSuccess ||
            cudaMemset(b.tickets, 0, tcap * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            basalt::log::error("basalt", "w4a8_nvfp4: out of memory for split-k tickets");
            std::exit(1);
        }
        b.tick_cap = tcap;
    }
    return b;
}

template <int RS, int NM, int CH, int ST, int NT>
void launch_w4a8_imma(W4a8Args a, int dev, cudaStream_t st) {
    constexpr int KB = CH / 64, kT = NT * 8;
    constexpr int smem = ST * (NM * (RS * (CH / 2) + KB * RS * 4) + kT * CH);
    constexpr int threads = 32 * NM * (RS / 16);
    static std::mutex mu;
    static std::map<int, int> per_sm_map;
    int per_sm = 0;
    auto k = w4a8_imma_kernel<RS, NM, CH, ST, NT>;
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = per_sm_map.find(dev);
        if (it != per_sm_map.end()) {
            per_sm = it->second;
        } else {
            cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, threads, smem);
            per_sm = per_sm_map[dev] = std::max(1, per_sm);
        }
    }
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int target = std::max(1, per_sm * sms);
    a.nchunks = (int) (a.K / CH);
    a.ks = 1;
    if constexpr (NM == 1) {
        if (a.tiles < target && a.nchunks >= 8) {
            const int want = (target + a.tiles - 1) / a.tiles;
            a.ks = std::max(1, std::min({want, 4, a.nchunks / 4}));
        }
    }
    a.cps = (a.nchunks + a.ks - 1) / a.ks;
    if (a.ks > 1) {
        const W4a8Buf sb = w4a8_scratch(st, 0, (size_t) a.ks * kT * (size_t) a.rows, (size_t) a.tiles);
        a.partial = sb.partial;
        a.tickets = sb.tickets;
    }
    const int grid = std::min(a.tiles * a.ks, target);
    k<<<grid, threads, smem, st>>>(a);
}

}  // namespace

bool w4a8_nvfp4_gemm(const Call& c, const uint16_t* act_bf16, int T, void* stream) {
    if (c.fmt != Format::Nvfp4 || T <= 0 || T > 16 || c.K % 256 != 0) return false;
    const bool swiglu = c.epi == Epilogue::SwiGLU;
    if (swiglu ? (c.n != 2 || c.m[1].rows != c.m[0].rows) : (c.n != 1)) return false;
    if (c.m[0].rows % 128 != 0) return false;
    if (((uintptr_t) c.m[0].w & 15) != 0) return false;
    if (swiglu && ((uintptr_t) c.m[1].w & 15) != 0) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    int dev = 0;
    cudaGetDevice(&dev);
    const W4a8Buf buf = w4a8_scratch(st, (size_t) T * (size_t) c.K, 0, 0);
    w4a8_quant_bf16_kernel<<<(unsigned) T, 256, 0, st>>>(act_bf16, c.K, buf.codes, buf.scales);

    W4a8Args a{};
    a.w[0] = c.m[0].w;
    a.sp[0] = c.m[0].scales ? c.m[0].scales : c.m[0].w + c.m[0].rows * (c.K / 2);
    a.scale[0] = c.m[0].scale;
    if (swiglu) {
        a.w[1] = c.m[1].w;
        a.sp[1] = c.m[1].scales ? c.m[1].scales : c.m[1].w + c.m[1].rows * (c.K / 2);
        a.scale[1] = c.m[1].scale;
    }
    a.y = c.m[0].y;
    a.y16 = c.m[0].y16;
    a.ld_y = c.m[0].ld_y;
    a.act_out = static_cast<uint16_t*>(c.act_out);
    a.act = buf.codes;
    a.asc = buf.scales;
    a.rows = c.m[0].rows;
    a.K = c.K;
    a.T = T;
    a.epi = (int) c.epi;

    if (T == 1) {
        constexpr int kWarps = 8;
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (swiglu) {
            static int per_sm = 0;
            if (!per_sm) {
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, w4a8_dp4a_t1_kernel<kWarps, 2>, 32 * kWarps, 0);
                per_sm = std::max(1, per_sm);
            }
            const int grid = (int) std::min<int64_t>((a.rows + kWarps - 1) / kWarps, (int64_t) per_sm * sms);
            w4a8_dp4a_t1_kernel<kWarps, 2><<<grid, 32 * kWarps, 0, st>>>(a);
        } else {
            static int per_sm = 0;
            if (!per_sm) {
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, w4a8_dp4a_t1_kernel<kWarps, 1>, 32 * kWarps, 0);
                per_sm = std::max(1, per_sm);
            }
            const int grid = (int) std::min<int64_t>((a.rows + kWarps - 1) / kWarps, (int64_t) per_sm * sms);
            w4a8_dp4a_t1_kernel<kWarps, 1><<<grid, 32 * kWarps, 0, st>>>(a);
        }
        return true;
    }

    if (swiglu) {
        a.tiles = (int) ((a.rows + 31) / 32);
        if (T <= 8) launch_w4a8_imma<32, 2, 256, 2, 1>(a, dev, st);
        else launch_w4a8_imma<32, 2, 256, 2, 2>(a, dev, st);
    } else {
        a.tiles = (int) ((a.rows + 63) / 64);
        if (T <= 8) launch_w4a8_imma<64, 1, 256, 2, 1>(a, dev, st);
        else launch_w4a8_imma<64, 1, 256, 2, 2>(a, dev, st);
    }
    return true;
}

}  // namespace basalt::kernels::wgemm::detail
