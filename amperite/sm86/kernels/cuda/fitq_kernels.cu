// amperite/sm86/kernels/cuda/fitq_kernels.cu
// CUDA kernels for FITQ 128-element rotated trellis quantization (types 58-63, sm_86).
//
// Fast path on Ampere (sm_86):
//   - Token-deduplicated in-register warp-shuffle FWHT128 + INT8 activation quantizer (FitqAct128).
//   - 2-stage cp.async.cg.16B pipelined Fused Gate+Up+SwiGLU kernel (zero gate/up HBM round-trip).
//   - 2-stage cp.async.cg.16B pipelined Fused FWHT128+INT8+Down kernel (hides FWHT128 behind first weight fetch).
//   - General dp4a fallback for mixed gate/up types, clamp/softcap/GELU, or n_ff > 640.
//   - Warp-shuffle inverse-FWHT128 FP16/FP32 dequantizers and dense FP32-input MMVQ.
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr size_t al256(size_t n) noexcept { return (n + 255u) & ~size_t(255); }

// 128-element rotated INT8 activation block: 144 bytes, 16-byte aligned qs[32].
struct alignas(16) FitqAct128 {
    float scale;
    float sum_a;
    uint32_t pad[2];
    int32_t qs[32];
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must be 144 bytes");

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
    return d;
}

__device__ __forceinline__ void cp_async_cg_16B(void* smem_dst, const void* gmem_src) {
    const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_ca_4B(void* smem_dst, const void* gmem_src) {
    const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst_addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int KeepStages>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(KeepStages) : "memory");
}

__device__ __forceinline__ float silu_fast(float g) {
    return __fdividef(g, 1.0f + __expf(-g));
}

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    return static_cast<int32_t>(u);
}

// 100%-in-register forward R_128 = D(s_128) * H_128 across one warp (32 lanes x 4 floats).
__device__ __forceinline__ void fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
    const uint32_t sm = (fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
    if (sm & 1u) v0 = -v0;
    if (sm & 2u) v1 = -v1;
    if (sm & 4u) v2 = -v2;
    if (sm & 8u) v3 = -v3;

    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= fitq::kInvSqrt128;
    v1 *= fitq::kInvSqrt128;
    v2 *= fitq::kInvSqrt128;
    v3 *= fitq::kInvSqrt128;
}

// 100%-in-register inverse R_128^T = H_128 * D(s_128) across one warp (32 lanes x 4 floats).
__device__ __forceinline__ void fwht128_inv_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= fitq::kInvSqrt128;
    v1 *= fitq::kInvSqrt128;
    v2 *= fitq::kInvSqrt128;
    v3 *= fitq::kInvSqrt128;

    const uint32_t sm = (fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
    if (sm & 1u) v0 = -v0;
    if (sm & 2u) v1 = -v1;
    if (sm & 4u) v2 = -v2;
    if (sm & 8u) v3 = -v3;
}

// Quantize one warp's 128 floats -> FitqAct128 (in-register R_128 + per-128 amax/sum_a).
__device__ __forceinline__ void quant_act128_in_reg(float v0, float v1, float v2, float v3, int lane, FitqAct128* dst) {
    fwht128_sign_in_reg(v0, v1, v2, v3, lane);
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    dst->qs[lane] = pack_s8x4(q0, q1, q2, q3);
    int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
    if (lane == 0) {
        dst->scale = scale;
        dst->sum_a = static_cast<float>(lsum);
    }
}

__device__ __forceinline__ uint32_t wld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <bool STREAM_CS>
__device__ __forceinline__ int stage_fitq_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    const int lead = static_cast<int>(addr & 3u);
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    const int total = lead + nbytes;
    const int nw_full = total >> 2;
    const int first_full = lead ? 1 : 0;
    if (lead && lane == 0) {
        sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
    }
    for (int i = first_full + lane; i < nw_full; i += 32) {
        sm_u32[i] = STREAM_CS ? wld_cs_u32(s4 + i) : __ldg(s4 + i);
    }
    if ((total & 2) != 0 && lane == 0) {
        sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
    }
    return lead;
}

// Pure async 16B/4B global->shared stager with zero global over-read when safe_head/safe_tail are false.
__device__ __forceinline__ int stage_fitq_bytes_cg16(
    const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32,
    bool safe_head = true, bool safe_tail = true) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    const int lead16 = static_cast<int>(addr & 15u);
    const uint8_t* base16 = reinterpret_cast<const uint8_t*>(addr & ~uintptr_t(15));
    const int end_off = lead16 + nbytes;
    const int first_v16 = (lead16 + 15) >> 4;
    const int end_v16 = end_off >> 4;

    for (int v = first_v16 + lane; v < end_v16; v += 32) {
        cp_async_cg_16B(sm_u32 + (v << 2), base16 + (v << 4));
    }
    if (lead16 != 0) {
        const int w_start = lead16 >> 2;
        const int lead4 = lead16 & 3;
        const int first_full_w = w_start + (lead4 ? 1 : 0);
        if (lead4 && lane == 0) {
            if (safe_head) {
                cp_async_ca_4B(sm_u32 + w_start, base16 + (w_start << 2));
            } else {
                sm_u32[w_start] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
            }
        }
        const int w_idx = first_full_w + lane;
        if (w_idx < 4 && (w_idx << 2) + 4 <= end_off) {
            cp_async_ca_4B(sm_u32 + w_idx, base16 + (w_idx << 2));
        }
    }
    const int tail_start = end_v16 << 4;
    if (tail_start < end_off) {
        const int w_tail_start = max(tail_start >> 2, (lead16 + 3) >> 2);
        const int w_tail_end = end_off >> 2;
        const int w_idx = w_tail_start + lane;
        if (w_idx < w_tail_end) {
            cp_async_ca_4B(sm_u32 + w_idx, base16 + (w_idx << 2));
        }
        if ((end_off & 2) != 0 && lane == 0) {
            if (safe_tail) {
                cp_async_ca_4B(sm_u32 + w_tail_end, base16 + (w_tail_end << 2));
            } else {
                sm_u32[w_tail_end] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(base16 + (w_tail_end << 2))));
            }
        }
    }
    return lead16;
}

__device__ __forceinline__ float fitq_smem_d(const uint32_t* sm_u32, int base_w, bool odd) {
    const uint32_t w0 = sm_u32[base_w];
    return __half2float(__ushort_as_half(static_cast<unsigned short>(odd ? (w0 >> 16) : (w0 & 0xFFFFu))));
}

__device__ __forceinline__ uint32_t fitq_smem_w(const uint32_t* sm_u32, int base_w, bool odd, int i) {
    return __byte_perm(sm_u32[base_w + i], sm_u32[base_w + i + 1], odd ? 0x7654u : 0x5432u);
}

__device__ __forceinline__ void fitq_smem_w2(
    const uint32_t* sm_u32, int base_w, bool odd, int wi0, int wi1, uint32_t& c0, uint32_t& c1) {
    const uint32_t sel = odd ? 0x7654u : 0x5432u;
    const uint32_t a0 = sm_u32[base_w + wi0];
    const uint32_t a1 = sm_u32[base_w + wi0 + 1];
    const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[base_w + wi1];
    const uint32_t b1 = sm_u32[base_w + wi1 + 1];
    c0 = __byte_perm(a0, a1, sel);
    c1 = __byte_perm(b0, b1, sel);
}

__device__ __forceinline__ void fitq_smem_w3(
    const uint32_t* sm_u32, int base_w, bool odd, int wi0, int wi1, int wi2,
    uint32_t& c0, uint32_t& c1, uint32_t& c2) {
    const uint32_t sel = odd ? 0x7654u : 0x5432u;
    const uint32_t a0 = sm_u32[base_w + wi0];
    const uint32_t a1 = sm_u32[base_w + wi0 + 1];
    const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[base_w + wi1];
    const uint32_t b1 = sm_u32[base_w + wi1 + 1];
    const uint32_t d0 = (wi2 == wi1 + 1) ? b1 : sm_u32[base_w + wi2];
    const uint32_t d1 = sm_u32[base_w + wi2 + 1];
    c0 = __byte_perm(a0, a1, sel);
    c1 = __byte_perm(b0, b1, sel);
    c2 = __byte_perm(d0, d1, sel);
}

// Vectorized 4-step SMEM decoder for steps [4*sub .. 4*sub+3] (sub in 0..7).
template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem(const uint32_t* sm_u32, int base_w, bool odd, int sub, uint32_t (&q)[4]) {
    using namespace fitq;
    if constexpr (FTYPE == kFITQ_T2) {
        uint32_t w_prev, w_cur;
        fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
        const uint32_t xs[4] = {
            __byte_perm(w_cur, w_prev, 0x6543u),
            __byte_perm(w_cur, w_prev, 0x5432u),
            __byte_perm(w_cur, w_prev, 0x4321u),
            w_cur,
        };
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint32_t r1 = xs[st] * k_syav(st);
            q[st] = (r1 & 0x87878787u) * 0x11u + r1;
        }
    } else if constexpr (FTYPE == kFITQ_T2P5) {
        const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
        const int wi0 = b_base >> 5;
        const int bo0 = b_base & 31;
        const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
        const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
        uint32_t c0, c1, c2;
        fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int bit = bo0 + 10 * st;
            uint32_t x;
            if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
            else if (bit == 32) x = c1;
            else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
            const uint32_t r1 = x * k_syav(st);
            q[st] = (r1 & 0x87878787u) * 0x11u + r1;
        }
    } else if constexpr (FTYPE == kFITQ_T3) {
        const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
        const int wi0 = b_base >> 5;
        const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
        const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
        uint32_t c0, c1, c2;
        fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
        uint32_t xs[4];
        if ((sub & 1) == 0) {
            xs[0] = __funnelshift_l(c1, c0, 12u);
            xs[1] = __funnelshift_l(c1, c0, 24u);
            xs[2] = __funnelshift_l(c2, c1, 4u);
            xs[3] = __funnelshift_l(c2, c1, 16u);
        } else {
            xs[0] = __funnelshift_l(c1, c0, 28u);
            xs[1] = __funnelshift_l(c2, c1, 8u);
            xs[2] = __funnelshift_l(c2, c1, 20u);
            xs[3] = c2;
        }
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint32_t r1 = xs[st] * k_syav(st);
            q[st] = (r1 & 0x87878787u) * 0x11u + r1;
        }
    } else if constexpr (FTYPE == kFITQ_T3P5) {
        const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
        const int wi0 = b_base >> 5;
        const int bo0 = b_base & 31;
        const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
        const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
        uint32_t c0, c1, c2;
        fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
        const uint32_t fw = fitq_smem_w(sm_u32, base_w, odd, 6 + sub);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int bit = bo0 + 6 * st;
            uint32_t x;
            if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
            else if (bit == 32) x = c1;
            else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
            x >>= 8;
            const uint32_t A = x * k_fitq0(st);
            const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
            q[st] = cv + (fv << 2);
        }
    } else if constexpr (FTYPE == kFITQ_T4) {
        uint32_t w_prev, w_cur;
        fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
        const uint32_t fw = fitq_smem_w(sm_u32, base_w, odd, 8 + sub);
        const uint32_t xs[4] = {
            __byte_perm(w_cur, w_prev, 0x6543u),
            __byte_perm(w_cur, w_prev, 0x5432u),
            __byte_perm(w_cur, w_prev, 0x4321u),
            w_cur,
        };
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint32_t A = xs[st] * k_fitq0(st);
            const uint32_t B = xs[st] * k_fitq1(st);
            const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
            const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
            q[st] = cv + (fv << 2);
        }
    } else {
        // kFITQ_T5
        uint32_t w_prev, w_cur;
        fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
        const int wf0 = 8 + 3 * (sub >> 1);
        uint32_t f0, f1;
        fitq_smem_w2(sm_u32, base_w, odd, wf0 + 0, wf0 + 1, f0, f1);
        uint32_t fv[4];
        if ((sub & 1) == 0) {
            fv[0] = f0 & 0x07070707u;
            fv[1] = (f0 >> 3) & 0x07070707u;
            fv[2] = f1 & 0x07070707u;
            fv[3] = (f1 >> 3) & 0x07070707u;
        } else {
            const uint32_t f2 = fitq_smem_w(sm_u32, base_w, odd, wf0 + 2);
            fv[0] = f2 & 0x07070707u;
            fv[1] = (f2 >> 3) & 0x07070707u;
            fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
            fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
        }
        const uint32_t xs[4] = {
            __byte_perm(w_cur, w_prev, 0x6543u),
            __byte_perm(w_cur, w_prev, 0x5432u),
            __byte_perm(w_cur, w_prev, 0x4321u),
            w_cur,
        };
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint32_t A = xs[st] * k_fitq0(st);
            const uint32_t B = xs[st] * k_fitq1(st);
            const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
            q[st] = (cv << 2) + 7u * fv[st];
        }
    }
}

// ============================================================================
// 1. Token-Deduplicated FWHT128 + INT8 Activation Quantizer
//    One CTA per 128-element input block b in [0, n_embd/128); finds max(ent_tok)
//    in SMEM and quantizes each unique token 0..max_tok once -> 8x smaller L2 xq.
// ============================================================================

__global__ void __launch_bounds__(256)
fitq_quant_x_tokens_kernel(const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                           const int32_t* __restrict__ ent_tok, const float* __restrict__ x, int n_embd,
                           int cap_entries, FitqAct128* __restrict__ xq) {
    const int ng = *n_groups;
    if (ng <= 0) return;
    const int e0 = grp_start[0];
    const int e1 = grp_start[ng];
    if (e1 <= e0) return;

    __shared__ int s_max_tok[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int mt = -1;
    for (int e = e0 + tid; e < e1; e += 256) {
        mt = max(mt, ent_tok[e]);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mt = max(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, m));
    if (lane == 0) s_max_tok[warp] = mt;
    __syncthreads();
    if (warp == 0) {
        int v = (lane < 8) ? s_max_tok[lane] : -1;
#pragma unroll
        for (int m = 4; m > 0; m >>= 1) v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
        if (lane == 0) s_max_tok[0] = min(v, cap_entries - 1);
    }
    __syncthreads();

    const int max_tok = s_max_tok[0];
    const int nb = n_embd >> 7;
    const int b = static_cast<int>(blockIdx.x);
    for (int tok = warp; tok <= max_tok; tok += 8) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(
            x + static_cast<int64_t>(tok) * n_embd + static_cast<int64_t>(b) * 128 + lane * 4));
        quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, xq + static_cast<int64_t>(tok) * nb + b);
    }
}

// Branchless 16-byte cp.async.cg stager for interior weight chunks.
__device__ __forceinline__ int stage_fitq_cg16_fast(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    const int lead16 = static_cast<int>(addr & 15u);
    const uint8_t* base16 = reinterpret_cast<const uint8_t*>(addr & ~uintptr_t(15));
    const int nv16 = (lead16 + nbytes + 15) >> 4;
    for (int v = lane; v < nv16; v += 32) {
        cp_async_cg_16B(sm_u32 + (v << 2), base16 + (v << 4));
    }
    return lead16;
}

// ============================================================================
// 2. Pipelined cp.async.cg.16B Gate+Up+SwiGLU (4 rows/warp) & Multi-Token Down
// ============================================================================

template <int FTYPE, bool SINGLE_TOK, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4)
fitq_gu_swiglu_ampere_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                             const int32_t* __restrict__ n_groups_ptr, const int32_t* __restrict__ ent_tok,
                             const FitqAct128* __restrict__ xq, size_t up_off, size_t gu_row,
                             int n_ff, int n_embd, float* __restrict__ hbuf_entries) {
    using Tr = fitq::Traits<FTYPE>;
    constexpr int BB = Tr::kBlockBytes;
    constexpr int kSmW = (((8 * BB + 32) >> 4) << 2);
    constexpr int kRowsPerW = SINGLE_TOK ? 1 : 4;

    __shared__ alignas(16) uint32_t sm_w[4][2][2][kSmW];

    const int ng = *n_groups_ptr;
    if (ng <= 0) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j_base = static_cast<int>(blockIdx.x) * (4 * kRowsPerW) + warp * kRowsPerW;
    if (j_base >= n_ff) return;

    const int bi = lane >> 3;
    const int sub = lane & 7;
    const int nb = n_embd >> 7;
    const int nchunks = (nb + 7) >> 3;
    const int total_steps = kRowsPerW * nchunks;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e1 <= e0) continue;

        const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);

        for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : GRP_NC_MAX)) {
            const int nc = SINGLE_TOK ? 1 : min(GRP_NC_MAX, e1 - ec);
            if (SINGLE_TOK || nc == 1) {
                const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
                float acc_g = 0.0f, acc_u = 0.0f;
                int lg_cur = stage_fitq_cg16_fast(base + static_cast<size_t>(j_base) * gu_row,
                                                  min(8, nb) * BB, lane, sm_w[warp][0][0]);
                int lu_cur = stage_fitq_cg16_fast(base + up_off + static_cast<size_t>(j_base) * gu_row,
                                                  min(8, nb) * BB, lane, sm_w[warp][0][1]);
                cp_async_commit();

                int rw = 0, ch = 0;
#pragma unroll 1
                for (int step = 0; step < total_steps; ++step) {
                    const int cur = step & 1;
                    const int nxt = cur ^ 1;
                    const int b0 = ch * 8;
                    const int rem = min(8, nb - b0);
                    int lg_nxt = 0, lu_nxt = 0;
                    if (step + 1 < total_steps) {
                        const int ch_n = (ch + 1 < nchunks) ? (ch + 1) : 0;
                        const int rw_n = (ch + 1 < nchunks) ? rw : (rw + 1);
                        const int bn = ch_n * 8;
                        const int rem_n = min(8, nb - bn);
                        const int jn = j_base + rw_n;
                        lg_nxt = stage_fitq_cg16_fast(base + static_cast<size_t>(jn) * gu_row + static_cast<size_t>(bn) * BB,
                                                      rem_n * BB, lane, sm_w[warp][nxt][0]);
                        lu_nxt = stage_fitq_cg16_fast(base + up_off + static_cast<size_t>(jn) * gu_row + static_cast<size_t>(bn) * BB,
                                                      rem_n * BB, lane, sm_w[warp][nxt][1]);
                        cp_async_commit();
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncwarp();

#pragma unroll
                    for (int bs = 0; bs < 8; bs += 4) {
                        const int b_idx = bs + bi;
                        float sc_g = 0.0f, sc_u = 0.0f;
                        int32_t ig = 0, iu = 0;
                        const FitqAct128* ax = nullptr;
                        if (b_idx < rem) {
                            ax = xq0 + (b0 + b_idx);
                            const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                            {
                                const int boff = lg_cur + b_idx * BB;
                                const int bw = boff >> 2;
                                const bool odd = (boff & 2) != 0;
                                sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
                                uint32_t q[4];
                                decode_4steps_smem<FTYPE>(sm_w[warp][cur][0], bw, odd, sub, q);
                                ig = dp4a_u8s8(q[0], xq4.x, 0);
                                ig = dp4a_u8s8(q[1], xq4.y, ig);
                                ig = dp4a_u8s8(q[2], xq4.z, ig);
                                ig = dp4a_u8s8(q[3], xq4.w, ig);
                            }
                            {
                                const int boff = lu_cur + b_idx * BB;
                                const int bw = boff >> 2;
                                const bool odd = (boff & 2) != 0;
                                sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
                                uint32_t q[4];
                                decode_4steps_smem<FTYPE>(sm_w[warp][cur][1], bw, odd, sub, q);
                                iu = dp4a_u8s8(q[0], xq4.x, 0);
                                iu = dp4a_u8s8(q[1], xq4.y, iu);
                                iu = dp4a_u8s8(q[2], xq4.z, iu);
                                iu = dp4a_u8s8(q[3], xq4.w, iu);
                            }
                        }
                        ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
                        ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2);
                        ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 4);
                        iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
                        iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2);
                        iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 4);
                        if (b_idx < rem && sub == 0) {
                            const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
                            acc_g = __fmaf_rn(__fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(ig)), sc_g * ss.x, acc_g);
                            acc_u = __fmaf_rn(__fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(iu)), sc_u * ss.x, acc_u);
                        }
                    }
                    __syncwarp();
                    if (ch + 1 == nchunks) {
                        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 8);
                        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 16);
                        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 8);
                        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 16);
                        if (lane == 0) {
                            hbuf_entries[static_cast<int64_t>(ec) * n_ff + (j_base + rw)] = silu_fast(acc_g) * acc_u;
                        }
                        acc_g = 0.0f;
                        acc_u = 0.0f;
                        ch = 0;
                        ++rw;
                    } else {
                        ++ch;
                    }
                    lg_cur = lg_nxt;
                    lu_cur = lu_nxt;
                }
            } else if constexpr (!SINGLE_TOK) {
                int toks[GRP_NC_MAX];
#pragma unroll
                for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];
                float acc_g[GRP_NC_MAX], acc_u[GRP_NC_MAX];
#pragma unroll
                for (int c = 0; c < GRP_NC_MAX; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

                int lg_cur = stage_fitq_cg16_fast(base + static_cast<size_t>(j_base) * gu_row,
                                                  min(8, nb) * BB, lane, sm_w[warp][0][0]);
                int lu_cur = stage_fitq_cg16_fast(base + up_off + static_cast<size_t>(j_base) * gu_row,
                                                  min(8, nb) * BB, lane, sm_w[warp][0][1]);
                cp_async_commit();

                int rw = 0, ch = 0;
#pragma unroll 1
                for (int step = 0; step < total_steps; ++step) {
                    const int cur = step & 1;
                    const int nxt = cur ^ 1;
                    const int b0 = ch * 8;
                    const int rem = min(8, nb - b0);
                    int lg_nxt = 0, lu_nxt = 0;
                    if (step + 1 < total_steps) {
                        const int ch_n = (ch + 1 < nchunks) ? (ch + 1) : 0;
                        const int rw_n = (ch + 1 < nchunks) ? rw : (rw + 1);
                        const int bn = ch_n * 8;
                        const int rem_n = min(8, nb - bn);
                        const int jn = j_base + rw_n;
                        lg_nxt = stage_fitq_cg16_fast(base + static_cast<size_t>(jn) * gu_row + static_cast<size_t>(bn) * BB,
                                                      rem_n * BB, lane, sm_w[warp][nxt][0]);
                        lu_nxt = stage_fitq_cg16_fast(base + up_off + static_cast<size_t>(jn) * gu_row + static_cast<size_t>(bn) * BB,
                                                      rem_n * BB, lane, sm_w[warp][nxt][1]);
                        cp_async_commit();
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncwarp();

#pragma unroll 1
                    for (int bs = 0; bs < 8; bs += 4) {
                        const int b_idx = bs + bi;
                        float sc_g = 0.0f, sc_u = 0.0f;
                        int32_t ig[GRP_NC_MAX], iu[GRP_NC_MAX];
#pragma unroll
                        for (int c = 0; c < GRP_NC_MAX; ++c) { ig[c] = 0; iu[c] = 0; }
                        if (b_idx < rem) {
                            uint32_t qg[4], qu[4];
                            {
                                const int boff = lg_cur + b_idx * BB;
                                const int bw = boff >> 2;
                                const bool odd = (boff & 2) != 0;
                                sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
                                decode_4steps_smem<FTYPE>(sm_w[warp][cur][0], bw, odd, sub, qg);
                            }
                            {
                                const int boff = lu_cur + b_idx * BB;
                                const int bw = boff >> 2;
                                const bool odd = (boff & 2) != 0;
                                sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
                                decode_4steps_smem<FTYPE>(sm_w[warp][cur][1], bw, odd, sub, qu);
                            }
#pragma unroll
                            for (int c = 0; c < GRP_NC_MAX; ++c) {
                                if (c < nc) {
                                    const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                                    const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                                    int32_t sg = dp4a_u8s8(qg[0], xq4.x, 0);
                                    sg = dp4a_u8s8(qg[1], xq4.y, sg);
                                    sg = dp4a_u8s8(qg[2], xq4.z, sg);
                                    ig[c] = dp4a_u8s8(qg[3], xq4.w, sg);
                                    int32_t su = dp4a_u8s8(qu[0], xq4.x, 0);
                                    su = dp4a_u8s8(qu[1], xq4.y, su);
                                    su = dp4a_u8s8(qu[2], xq4.z, su);
                                    iu[c] = dp4a_u8s8(qu[3], xq4.w, su);
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < GRP_NC_MAX; ++c) {
                            if (c < nc) {
                                int32_t sg = ig[c], su = iu[c];
                                sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
                                sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
                                sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
                                su += __shfl_xor_sync(0xFFFFFFFFu, su, 1);
                                su += __shfl_xor_sync(0xFFFFFFFFu, su, 2);
                                su += __shfl_xor_sync(0xFFFFFFFFu, su, 4);
                                if (b_idx < rem && sub == 0) {
                                    const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                                    const float2 ss = __ldg(reinterpret_cast<const float2*>(&ax->scale));
                                    acc_g[c] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(sg)), sc_g * ss.x, acc_g[c]);
                                    acc_u[c] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(su)), sc_u * ss.x, acc_u[c]);
                                }
                            }
                        }
                    }
                    __syncwarp();
                    if (ch + 1 == nchunks) {
#pragma unroll
                        for (int c = 0; c < GRP_NC_MAX; ++c) {
                            if (c < nc) {
                                acc_g[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[c], 8);
                                acc_g[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[c], 16);
                                acc_u[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[c], 8);
                                acc_u[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[c], 16);
                            }
                        }
                        if (lane == 0) {
#pragma unroll
                            for (int c = 0; c < GRP_NC_MAX; ++c) {
                                if (c < nc) {
                                    hbuf_entries[static_cast<int64_t>(ec + c) * n_ff + (j_base + rw)] = silu_fast(acc_g[c]) * acc_u[c];
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < GRP_NC_MAX; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }
                        ch = 0;
                        ++rw;
                    } else {
                        ++ch;
                    }
                    lg_cur = lg_nxt;
                    lu_cur = lu_nxt;
                }
            }
        }
    }
}

// Quantize L2-hot hbuf_entries -> FitqAct128* hq once per entry (1 warp per 128-elem block).
__global__ void __launch_bounds__(256)
fitq_hbuf_to_hq_kernel(const float* __restrict__ hbuf_entries, const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups, int n_ff, FitqAct128* __restrict__ hq) {
    const int ng = *n_groups;
    if (ng <= 0) return;
    const int e0 = grp_start[0];
    const int e1 = grp_start[ng];
    const int nb = n_ff >> 7;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int total = (e1 - e0) * nb;
    if (wid >= total) return;
    const int e = e0 + wid / nb;
    const int b = wid - (e - e0) * nb;
    const float4 hv = __ldg(reinterpret_cast<const float4*>(
        hbuf_entries + static_cast<int64_t>(e) * n_ff + static_cast<int64_t>(b) * 128 + lane * 4));
    quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, hq + static_cast<int64_t>(e) * nb + b);
}

// 2-stage cp.async.cg.16B multi-token down projection: decodes each slab once and reuses across nc=1..4 entries.
template <int FTYPE, bool SINGLE_TOK, int GRP_NC_MAX = 4, int GROUPS_PER_W = 2, bool NB4 = false, int SLAB_ROWS = 2>
__global__ void __launch_bounds__(128, (SINGLE_TOK && NB4 && SLAB_ROWS == 2) ? 8 : ((SINGLE_TOK || NB4) ? 6 : 4))
fitq_down_ampere_v2_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups_ptr, const int32_t* __restrict__ ent_dst,
                           const FitqAct128* __restrict__ hq, size_t down_off, size_t d_row,
                           int n_ff, int n_embd, float* __restrict__ dbuf) {
    static_assert(SLAB_ROWS == 2 || SLAB_ROWS == 4, "SLAB_ROWS must be 2 or 4");
    using Tr = fitq::Traits<FTYPE>;
    constexpr int BB = Tr::kBlockBytes;
    constexpr int kMaxNb = NB4 ? 4 : 5;
    constexpr int kSmW = (((SLAB_ROWS * kMaxNb * BB + 32) >> 4) << 2);

    __shared__ alignas(16) uint32_t sm_w[4][2][kSmW];

    const int ng = *n_groups_ptr;
    const int nb = NB4 ? 4 : (n_ff >> 7);
    if (ng <= 0 || nb <= 0 || nb > kMaxNb) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bi = lane >> 3;
    const int sub = lane & 7;
    constexpr int kRowsPerW = GROUPS_PER_W * SLAB_ROWS;
    const int o_base = static_cast<int>(blockIdx.x) * (4 * kRowsPerW) + warp * kRowsPerW;
    const int sr0 = max(0, min(SLAB_ROWS, n_embd - o_base));
    if (sr0 <= 0) return;

    const int row_bytes = static_cast<int>(d_row);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e1 <= e0) continue;
        const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;

        auto stage_slab = [&](int og, int sr, int stg) -> int {
            const uint8_t* src = wbase + static_cast<size_t>(og) * d_row;
            const int nb_bytes = sr * row_bytes;
            if ((og + sr) < n_embd) {
                return stage_fitq_cg16_fast(src, nb_bytes, lane, sm_w[warp][stg]);
            }
            return stage_fitq_bytes_cg16(src, nb_bytes, lane, sm_w[warp][stg], true, false);
        };

        for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : GRP_NC_MAX)) {
            const int nc = SINGLE_TOK ? 1 : min(GRP_NC_MAX, e1 - ec);
            int lead_cur = stage_slab(o_base, sr0, 0);
            cp_async_commit();

            if (SINGLE_TOK || nc == 1) {
                const FitqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
                int4 hq4_0 = make_int4(0, 0, 0, 0);
                float h_sum0 = 0.0f, h_sc0 = 0.0f;
                if (bi < nb) {
                    hq4_0 = __ldg(reinterpret_cast<const int4*>(hq0[bi].qs) + sub);
                    h_sum0 = __ldg(&hq0[bi].sum_a);
                    h_sc0 = __ldg(&hq0[bi].scale);
                }
                int4 hq4_4 = make_int4(0, 0, 0, 0);
                float h_sum4 = 0.0f, h_sc4 = 0.0f;
                if constexpr (!NB4) {
                    if (nb == 5) {
                        hq4_4 = __ldg(reinterpret_cast<const int4*>(hq0[4].qs) + sub);
                        h_sum4 = __ldg(&hq0[4].sum_a);
                        h_sc4 = __ldg(&hq0[4].scale);
                    }
                }
                const int ent_cell = ent_dst[ec];
#pragma unroll 1
                for (int gi = 0; gi < GROUPS_PER_W; ++gi) {
                    const int og = o_base + gi * SLAB_ROWS;
                    const int sr_cur = max(0, min(SLAB_ROWS, n_embd - og));
                    if (sr_cur <= 0) break;
                    const int cur = gi & 1;
                    const int nxt = cur ^ 1;
                    int lead_nxt = 0;
                    const int og_nxt = og + SLAB_ROWS;
                    const int sr_nxt = (gi + 1 < GROUPS_PER_W) ? max(0, min(SLAB_ROWS, n_embd - og_nxt)) : 0;
                    if (sr_nxt > 0) {
                        lead_nxt = stage_slab(og_nxt, sr_nxt, nxt);
                        cp_async_commit();
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncwarp();

                    float acc_mine = 0.0f;
#pragma unroll 1
                    for (int r = 0; r < SLAB_ROWS; ++r) {
                        if (r < sr_cur) {
                            float sc = 0.0f;
                            int32_t isum = 0;
                            if (bi < nb) {
                                const int boff = lead_cur + r * row_bytes + bi * BB;
                                const int bw = boff >> 2;
                                const bool odd = (boff & 2) != 0;
                                sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
                                uint32_t q[4];
                                decode_4steps_smem<FTYPE>(sm_w[warp][cur], bw, odd, sub, q);
                                isum = dp4a_u8s8(q[0], hq4_0.x, 0);
                                isum = dp4a_u8s8(q[1], hq4_0.y, isum);
                                isum = dp4a_u8s8(q[2], hq4_0.z, isum);
                                isum = dp4a_u8s8(q[3], hq4_0.w, isum);
                            }
                            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                            float v = 0.0f;
                            if (bi < nb && sub == 0) {
                                v = __fmaf_rn(-Tr::kCentre, h_sum0, static_cast<float>(isum)) * (sc * h_sc0);
                            }
                            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                            if (bi == r && sub == 0) acc_mine = v;
                        }
                    }
                    if constexpr (!NB4) {
                        if (nb == 5) {
                            float sc = 0.0f;
                            int32_t isum = 0;
                            if (bi < sr_cur) {
                                const int boff = lead_cur + bi * row_bytes + 4 * BB;
                                const int bw = boff >> 2;
                                const bool odd = (boff & 2) != 0;
                                sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
                                uint32_t q[4];
                                decode_4steps_smem<FTYPE>(sm_w[warp][cur], bw, odd, sub, q);
                                isum = dp4a_u8s8(q[0], hq4_4.x, 0);
                                isum = dp4a_u8s8(q[1], hq4_4.y, isum);
                                isum = dp4a_u8s8(q[2], hq4_4.z, isum);
                                isum = dp4a_u8s8(q[3], hq4_4.w, isum);
                            }
                            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                            if (bi < sr_cur && sub == 0) {
                                acc_mine += __fmaf_rn(-Tr::kCentre, h_sum4, static_cast<float>(isum)) * (sc * h_sc4);
                            }
                        }
                    }
                    if (bi < sr_cur && sub == 0) {
                        dbuf[static_cast<int64_t>(ent_cell) * n_embd + (og + bi)] = acc_mine;
                    }
                    __syncwarp();
                    lead_cur = lead_nxt;
                }
            } else if constexpr (!SINGLE_TOK) {
                int dst_c[GRP_NC_MAX];
                int4 hq4_c[GRP_NC_MAX];
                float h_sum_c[GRP_NC_MAX], h_sc_c[GRP_NC_MAX];
#pragma unroll
                for (int c = 0; c < GRP_NC_MAX; ++c) {
                    dst_c[c] = (c < nc) ? ent_dst[ec + c] : 0;
                    if (c < nc && bi < nb) {
                        const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + bi;
                        hq4_c[c] = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                        h_sum_c[c] = __ldg(&ah->sum_a);
                        h_sc_c[c] = __ldg(&ah->scale);
                    } else {
                        hq4_c[c] = make_int4(0, 0, 0, 0);
                        h_sum_c[c] = 0.0f;
                        h_sc_c[c] = 0.0f;
                    }
                }
#pragma unroll 1
                for (int gi = 0; gi < GROUPS_PER_W; ++gi) {
                    const int og = o_base + gi * SLAB_ROWS;
                    const int sr_cur = max(0, min(SLAB_ROWS, n_embd - og));
                    if (sr_cur <= 0) break;
                    const int cur = gi & 1;
                    const int nxt = cur ^ 1;
                    int lead_nxt = 0;
                    const int og_nxt = og + SLAB_ROWS;
                    const int sr_nxt = (gi + 1 < GROUPS_PER_W) ? max(0, min(SLAB_ROWS, n_embd - og_nxt)) : 0;
                    if (sr_nxt > 0) {
                        lead_nxt = stage_slab(og_nxt, sr_nxt, nxt);
                        cp_async_commit();
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncwarp();

                    float acc_mine[GRP_NC_MAX];
#pragma unroll
                    for (int c = 0; c < GRP_NC_MAX; ++c) acc_mine[c] = 0.0f;

#pragma unroll 1
                    for (int r = 0; r < SLAB_ROWS; ++r) {
                        if (r < sr_cur) {
                            float sc = 0.0f;
                            int32_t idot[GRP_NC_MAX];
#pragma unroll
                            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
                            if (bi < nb) {
                                const int boff = lead_cur + r * row_bytes + bi * BB;
                                const int bw = boff >> 2;
                                const bool odd = (boff & 2) != 0;
                                sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
                                uint32_t q[4];
                                decode_4steps_smem<FTYPE>(sm_w[warp][cur], bw, odd, sub, q);
#pragma unroll
                                for (int c = 0; c < GRP_NC_MAX; ++c) {
                                    if (c < nc) {
                                        int32_t s0 = dp4a_u8s8(q[0], hq4_c[c].x, 0);
                                        s0 = dp4a_u8s8(q[1], hq4_c[c].y, s0);
                                        s0 = dp4a_u8s8(q[2], hq4_c[c].z, s0);
                                        idot[c] = dp4a_u8s8(q[3], hq4_c[c].w, s0);
                                    }
                                }
                            }
#pragma unroll
                            for (int c = 0; c < GRP_NC_MAX; ++c) {
                                if (c < nc) {
                                    int32_t isum = idot[c];
                                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                                    float v = 0.0f;
                                    if (bi < nb && sub == 0) {
                                        v = __fmaf_rn(-Tr::kCentre, h_sum_c[c], static_cast<float>(isum)) * (sc * h_sc_c[c]);
                                    }
                                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                                    if (bi == r && sub == 0) acc_mine[c] = v;
                                }
                            }
                        }
                    }
                    if constexpr (!NB4) {
                        if (nb == 5) {
                            float sc = 0.0f;
                            int32_t idot[GRP_NC_MAX];
#pragma unroll
                            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
                            if (bi < sr_cur) {
                                const int boff = lead_cur + bi * row_bytes + 4 * BB;
                                const int bw = boff >> 2;
                                const bool odd = (boff & 2) != 0;
                                sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
                                uint32_t q[4];
                                decode_4steps_smem<FTYPE>(sm_w[warp][cur], bw, odd, sub, q);
#pragma unroll
                                for (int c = 0; c < GRP_NC_MAX; ++c) {
                                    if (c < nc) {
                                        const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + 4;
                                        const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                                        int32_t s0 = dp4a_u8s8(q[0], hq4.x, 0);
                                        s0 = dp4a_u8s8(q[1], hq4.y, s0);
                                        s0 = dp4a_u8s8(q[2], hq4.z, s0);
                                        idot[c] = dp4a_u8s8(q[3], hq4.w, s0);
                                    }
                                }
                            }
#pragma unroll
                            for (int c = 0; c < GRP_NC_MAX; ++c) {
                                if (c < nc) {
                                    int32_t isum = idot[c];
                                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                                    if (bi < sr_cur && sub == 0) {
                                        const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + 4;
                                        acc_mine[c] += __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
                                    }
                                }
                            }
                        }
                    }
                    if (bi < sr_cur && sub == 0) {
#pragma unroll
                        for (int c = 0; c < GRP_NC_MAX; ++c) {
                            if (c < nc) dbuf[static_cast<int64_t>(dst_c[c]) * n_embd + (og + bi)] = acc_mine[c];
                        }
                    }
                    __syncwarp();
                    lead_cur = lead_nxt;
                }
            }
        }
    }
}

template <bool SINGLE_TOK>
void launch_gu_swiglu_ampere(int ftype, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr,
                             const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                             const FitqAct128* xq, size_t up_off, size_t gu_row, int n_ff, int n_embd,
                             float* hbuf_entries) {
    switch (ftype) {
    case fitq::kFITQ_T2:   fitq_gu_swiglu_ampere_kernel<fitq::kFITQ_T2, SINGLE_TOK><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries); break;
    case fitq::kFITQ_T2P5: fitq_gu_swiglu_ampere_kernel<fitq::kFITQ_T2P5, SINGLE_TOK><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries); break;
    case fitq::kFITQ_T3:   fitq_gu_swiglu_ampere_kernel<fitq::kFITQ_T3, SINGLE_TOK><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries); break;
    case fitq::kFITQ_T3P5: fitq_gu_swiglu_ampere_kernel<fitq::kFITQ_T3P5, SINGLE_TOK><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries); break;
    case fitq::kFITQ_T4:   fitq_gu_swiglu_ampere_kernel<fitq::kFITQ_T4, SINGLE_TOK><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries); break;
    case fitq::kFITQ_T5:   fitq_gu_swiglu_ampere_kernel<fitq::kFITQ_T5, SINGLE_TOK><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries); break;
    default: std::exit(1);
    }
}

template <bool SINGLE_TOK, int GROUPS_PER_W, bool NB4, int SLAB_ROWS>
void launch_down_ampere_v2(int ftype, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr,
                           const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                           const FitqAct128* hq, size_t down_off, size_t d_row, int n_ff, int n_embd,
                           float* dbuf) {
    switch (ftype) {
    case fitq::kFITQ_T2:   fitq_down_ampere_v2_kernel<fitq::kFITQ_T2, SINGLE_TOK, 4, GROUPS_PER_W, NB4, SLAB_ROWS><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf); break;
    case fitq::kFITQ_T2P5: fitq_down_ampere_v2_kernel<fitq::kFITQ_T2P5, SINGLE_TOK, 4, GROUPS_PER_W, NB4, SLAB_ROWS><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf); break;
    case fitq::kFITQ_T3:   fitq_down_ampere_v2_kernel<fitq::kFITQ_T3, SINGLE_TOK, 4, GROUPS_PER_W, NB4, SLAB_ROWS><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf); break;
    case fitq::kFITQ_T3P5: fitq_down_ampere_v2_kernel<fitq::kFITQ_T3P5, SINGLE_TOK, 4, GROUPS_PER_W, NB4, SLAB_ROWS><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf); break;
    case fitq::kFITQ_T4:   fitq_down_ampere_v2_kernel<fitq::kFITQ_T4, SINGLE_TOK, 4, GROUPS_PER_W, NB4, SLAB_ROWS><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf); break;
    case fitq::kFITQ_T5:   fitq_down_ampere_v2_kernel<fitq::kFITQ_T5, SINGLE_TOK, 4, GROUPS_PER_W, NB4, SLAB_ROWS><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf); break;
    default: std::exit(1);
    }
}

// ============================================================================
// 3. General Grouped MoE Fallback (mixed gate/up, clamp/softcap/GELU, n_ff>640)
// ============================================================================

enum class FitqAct { Plain, Clamp, Softcap, Gelu };

template <FitqAct ACT>
__device__ __forceinline__ float fitq_act_apply(float g, float u, float limit, float cg, float cu) {
    if constexpr (ACT == FitqAct::Gelu) {
        return __fmul_rn(0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))), u);
    } else if constexpr (ACT == FitqAct::Softcap) {
        const float gc = cg > 0.0f ? cg * tanhf(g / cg) : g;
        const float uc = cu > 0.0f ? cu * tanhf(u / cu) : u;
        return __fmul_rn(__fmul_rn(gc, 1.0f / (1.0f + __expf(-g))), uc);
    } else if constexpr (ACT == FitqAct::Clamp) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
        return __fmul_rn(silu_fast(g), u);
    } else {
        return __fmul_rn(silu_fast(g), u);
    }
}

template <FitqAct ACT>
__global__ void __launch_bounds__(256)
fitq_swiglu_quant_h_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                           const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                           int n_ff, float limit, float cg, float cu, FitqAct128* __restrict__ hq) {
    const int ng = *n_groups;
    if (ng <= 0) return;
    const int e0 = grp_start[0];
    const int e1 = grp_start[ng];
    const int nb = n_ff >> 7;
    const int lane = threadIdx.x & 31;
    const int wid = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int total = (e1 - e0) * nb;
    if (wid >= total) return;
    const int e = e0 + wid / nb;
    const int b = wid - (e - e0) * nb;
    const int64_t off = static_cast<int64_t>(e) * n_ff + static_cast<int64_t>(b) * 128 + lane * 4;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(up + off));

    const float v0 = fitq_act_apply<ACT>(gv.x, uv.x, limit, cg, cu);
    const float v1 = fitq_act_apply<ACT>(gv.y, uv.y, limit, cg, cu);
    const float v2 = fitq_act_apply<ACT>(gv.z, uv.z, limit, cg, cu);
    const float v3 = fitq_act_apply<ACT>(gv.w, uv.w, limit, cg, cu);
    quant_act128_in_reg(v0, v1, v2, v3, lane, hq + static_cast<int64_t>(e) * nb + b);
}

// MODE=0: combined 2*n_ff (uses ent_tok), MODE=1: gate (uses ent_tok), MODE=2: up (uses ent_tok), MODE=3: down (uses ent_dst, hq[e]).
template <int FTYPE, int MODE>
__global__ void __launch_bounds__(256, 3)
fitq_grouped_mat_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                        const int32_t* __restrict__ n_groups_ptr, const int32_t* __restrict__ ent_idx,
                        const FitqAct128* __restrict__ xq, size_t mat_off0, size_t mat_off1, size_t row_bytes,
                        int n_rows_half, int n_cols, float* __restrict__ out0, float* __restrict__ out1) {
    using Tr = fitq::Traits<FTYPE>;
    constexpr int BB = Tr::kBlockBytes;
    constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;
    constexpr int kNcMax = 4;

    __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

    const int ng = *n_groups_ptr;
    if (ng <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bi = lane >> 3;
    const int sub = lane & 7;
    const int nb = n_cols >> 7;
    const int total_rows = (MODE == 0) ? (2 * n_rows_half) : n_rows_half;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const bool valid = row < total_rows;

    const bool is_up = (MODE == 0) ? (row >= n_rows_half) : (MODE == 2);
    const int loc_row = (MODE == 0 && is_up) ? (row - n_rows_half) : row;
    const size_t base_off = (MODE == 0) ? (is_up ? mat_off1 : mat_off0) : mat_off0;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const int nc = e1 - e0;
        if (nc <= 0) continue;

        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* wrow = valid ? (blob + base_off + static_cast<size_t>(loc_row) * row_bytes) : blob;

        if (nc == 1) {
            const int act_row = (MODE == 3) ? e0 : ent_idx[e0];
            const FitqAct128* xe = xq + static_cast<int64_t>(act_row) * nb;
            float acc = 0.0f;
            for (int b0 = 0; b0 < nb; b0 += 4) {
                const int rem = min(4, nb - b0);
                const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
                __syncwarp();
                float d_val = 0.0f;
                int32_t isum = 0;
                if (bi < rem) {
                    const int boff = lead + bi * BB;
                    const int base_w = boff >> 2;
                    const bool odd = (boff & 2) != 0;
                    d_val = fitq_smem_d(sm_w[warp], base_w, odd);
                    uint32_t q[4];
                    decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
                    const int4 xq4 = __ldg(reinterpret_cast<const int4*>(xe[b0 + bi].qs) + sub);
                    isum = dp4a_u8s8(q[0], xq4.x, isum);
                    isum = dp4a_u8s8(q[1], xq4.y, isum);
                    isum = dp4a_u8s8(q[2], xq4.z, isum);
                    isum = dp4a_u8s8(q[3], xq4.w, isum);
                }
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                float v = 0.0f;
                if (bi < rem && sub == 0) {
                    const float2 ss = __ldg(reinterpret_cast<const float2*>(&xe[b0 + bi].scale));
                    v = __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(isum)) * (d_val * ss.x);
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                acc += v;
            }
            if (valid && lane == 0) {
                if constexpr (MODE == 3) {
                    out0[static_cast<int64_t>(ent_idx[e0]) * n_rows_half + loc_row] = acc;
                } else if constexpr (MODE == 0) {
                    (is_up ? out1 : out0)[static_cast<int64_t>(e0) * n_rows_half + loc_row] = acc;
                } else {
                    out0[static_cast<int64_t>(e0) * n_rows_half + loc_row] = acc;
                }
            }
        } else {
            for (int c0 = 0; c0 < nc; c0 += kNcMax) {
                const int ncc = min(kNcMax, nc - c0);
                int arows[kNcMax];
#pragma unroll
                for (int ci = 0; ci < kNcMax; ++ci) {
                    const int e = e0 + c0 + (ci < ncc ? ci : 0);
                    arows[ci] = (MODE == 3) ? e : ent_idx[e];
                }
                float acc[kNcMax] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int b0 = 0; b0 < nb; b0 += 4) {
                    const int rem = min(4, nb - b0);
                    const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
                    __syncwarp();
                    float d_val = 0.0f;
                    int32_t idot[kNcMax] = {0, 0, 0, 0};
                    if (bi < rem) {
                        const int boff = lead + bi * BB;
                        const int base_w = boff >> 2;
                        const bool odd = (boff & 2) != 0;
                        d_val = fitq_smem_d(sm_w[warp], base_w, odd);
                        uint32_t q[4];
                        decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
                        for (int ci = 0; ci < kNcMax; ++ci) {
                            if (ci < ncc) {
                                const FitqAct128* xe = xq + static_cast<int64_t>(arows[ci]) * nb + (b0 + bi);
                                const int4 xq4 = __ldg(reinterpret_cast<const int4*>(xe->qs) + sub);
                                int32_t s = 0;
                                s = dp4a_u8s8(q[0], xq4.x, s);
                                s = dp4a_u8s8(q[1], xq4.y, s);
                                s = dp4a_u8s8(q[2], xq4.z, s);
                                s = dp4a_u8s8(q[3], xq4.w, s);
                                idot[ci] = s;
                            }
                        }
                    }
#pragma unroll
                    for (int ci = 0; ci < kNcMax; ++ci) {
                        if (ci < ncc) {
                            int32_t s = idot[ci];
                            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                            float v = 0.0f;
                            if (bi < rem && sub == 0) {
                                const FitqAct128* xe = xq + static_cast<int64_t>(arows[ci]) * nb + (b0 + bi);
                                const float2 ss = __ldg(reinterpret_cast<const float2*>(&xe->scale));
                                v = __fmaf_rn(-Tr::kCentre, ss.y, static_cast<float>(s)) * (d_val * ss.x);
                            }
                            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                            acc[ci] += v;
                        }
                    }
                }
                if (valid && lane == 0) {
#pragma unroll
                    for (int ci = 0; ci < kNcMax; ++ci) {
                        if (ci < ncc) {
                            const int e = e0 + c0 + ci;
                            if constexpr (MODE == 3) {
                                out0[static_cast<int64_t>(ent_idx[e]) * n_rows_half + loc_row] = acc[ci];
                            } else if constexpr (MODE == 0) {
                                (is_up ? out1 : out0)[static_cast<int64_t>(e) * n_rows_half + loc_row] = acc[ci];
                            } else {
                                out0[static_cast<int64_t>(e) * n_rows_half + loc_row] = acc[ci];
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int MODE>
void launch_grouped_mat(int ftype, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr,
                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_idx,
                        const FitqAct128* xq, size_t off0, size_t off1, size_t row_bytes, int n_rows_half,
                        int n_cols, float* out0, float* out1) {
    switch (ftype) {
    case fitq::kFITQ_T2:   fitq_grouped_mat_kernel<fitq::kFITQ_T2, MODE><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_idx, xq, off0, off1, row_bytes, n_rows_half, n_cols, out0, out1); break;
    case fitq::kFITQ_T2P5: fitq_grouped_mat_kernel<fitq::kFITQ_T2P5, MODE><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_idx, xq, off0, off1, row_bytes, n_rows_half, n_cols, out0, out1); break;
    case fitq::kFITQ_T3:   fitq_grouped_mat_kernel<fitq::kFITQ_T3, MODE><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_idx, xq, off0, off1, row_bytes, n_rows_half, n_cols, out0, out1); break;
    case fitq::kFITQ_T3P5: fitq_grouped_mat_kernel<fitq::kFITQ_T3P5, MODE><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_idx, xq, off0, off1, row_bytes, n_rows_half, n_cols, out0, out1); break;
    case fitq::kFITQ_T4:   fitq_grouped_mat_kernel<fitq::kFITQ_T4, MODE><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_idx, xq, off0, off1, row_bytes, n_rows_half, n_cols, out0, out1); break;
    case fitq::kFITQ_T5:   fitq_grouped_mat_kernel<fitq::kFITQ_T5, MODE><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_idx, xq, off0, off1, row_bytes, n_rows_half, n_cols, out0, out1); break;
    default:
        basalt::log::error("basalt", "fitq_grouped_mat: unsupported type %d", ftype);
        std::exit(1);
    }
}

// ============================================================================
// 4. Warp-Shuffle Inverse-FWHT128 Dequantization Kernels (FP16 & FP32)
// ============================================================================

template <int FTYPE, typename OutT>
__device__ __forceinline__ void dequant_block_warp(const uint8_t* blk, int lane, uint32_t* sm_raw, uint32_t* sm_u32,
                                                   OutT* dst) {
    using Tr = fitq::Traits<FTYPE>;
    constexpr int BB = Tr::kBlockBytes;
    const int lead = stage_fitq_bytes_warp<false>(blk, BB, lane, sm_raw);
    __syncwarp();
    const int base_w = lead >> 2;
    const bool odd = (lead & 2) != 0;
    const float d = fitq_smem_d(sm_raw, base_w, odd);
    if (lane < Tr::kW128) {
        sm_u32[lane] = fitq_smem_w(sm_raw, base_w, odd, lane);
    }
    __syncwarp();
    const uint32_t q = Tr::decode_step(sm_u32, lane);
    float v0 = (static_cast<float>(q & 0xFFu) - Tr::kCentre) * d;
    float v1 = (static_cast<float>((q >> 8) & 0xFFu) - Tr::kCentre) * d;
    float v2 = (static_cast<float>((q >> 16) & 0xFFu) - Tr::kCentre) * d;
    float v3 = (static_cast<float>((q >> 24) & 0xFFu) - Tr::kCentre) * d;
    fwht128_inv_sign_in_reg(v0, v1, v2, v3, lane);
    if constexpr (sizeof(OutT) == 4) {
        reinterpret_cast<float4*>(dst)[lane] = make_float4(v0, v1, v2, v3);
    } else {
        const __half2 h01 = __floats2half2_rn(v0, v1);
        const __half2 h23 = __floats2half2_rn(v2, v3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h01);
        u.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(dst)[lane] = u;
    }
}

template <int FTYPE, typename OutT>
__global__ void __launch_bounds__(256)
fitq_dequant_flat_kernel(const uint8_t* __restrict__ src, int64_t nblocks, OutT* __restrict__ dst) {
    using Tr = fitq::Traits<FTYPE>;
    constexpr int kRawWords = (Tr::kBlockBytes + 7) / 4;
    __shared__ uint32_t sm_raw[8][kRawWords];
    __shared__ uint32_t sm_u32[8][Tr::kW128];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (b >= nblocks) return;
    dequant_block_warp<FTYPE, OutT>(src + b * Tr::kBlockBytes, lane, sm_raw[warp], sm_u32[warp], dst + b * 128);
}

template <int FTYPE>
__global__ void __launch_bounds__(256)
fitq_dequant_rows_strided_f16_kernel(const uint8_t* __restrict__ src, int64_t n_rows, int64_t nb_row,
                                     int64_t dst_row_stride, int64_t dst_row_off, __half* __restrict__ dst) {
    using Tr = fitq::Traits<FTYPE>;
    constexpr int kRawWords = (Tr::kBlockBytes + 7) / 4;
    __shared__ uint32_t sm_raw[8][kRawWords];
    __shared__ uint32_t sm_u32[8][Tr::kW128];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (b >= n_rows * nb_row) return;
    const int64_t r = b / nb_row;
    const int64_t bi = b - r * nb_row;
    const int64_t dst_row = r * dst_row_stride + dst_row_off;
    dequant_block_warp<FTYPE, __half>(src + b * Tr::kBlockBytes, lane, sm_raw[warp], sm_u32[warp],
                                      dst + dst_row * (nb_row * 128) + bi * 128);
}

// ============================================================================
// 5. Dense FITQ MMVQ Kernel (FP32 input -> rotated INT8 in SMEM -> dp4a)
// ============================================================================

template <int FTYPE, int T>
__global__ void __launch_bounds__(256, 3)
fitq_mmvq_dp4a_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const float* __restrict__ x,
                      float* __restrict__ y, int n_in, int n_out) {
    using Tr = fitq::Traits<FTYPE>;
    constexpr int BB = Tr::kBlockBytes;
    constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

    __shared__ FitqAct128 sm_x[T][4];
    __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bi = lane >> 3;
    const int sub = lane & 7;

    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const bool valid = row < n_out;
    const int nb = n_in >> 7;
    const uint8_t* wrow = valid ? (w + static_cast<size_t>(row) * row_bytes) : w;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int rem = min(4, nb - b0);
        const int n_jobs = T * rem;
        for (int job = warp; job < n_jobs; job += 8) {
            const int tok = job / rem;
            const int bj = job - tok * rem;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                x + static_cast<int64_t>(tok) * n_in + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
            quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, &sm_x[tok][bj]);
        }
        __syncthreads();

        const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
        __syncwarp();

        float d_val = 0.0f;
        int32_t idot[T];
#pragma unroll
        for (int t = 0; t < T; ++t) idot[t] = 0;

        if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            d_val = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bi].qs)[sub];
                int32_t s = 0;
                s = dp4a_u8s8(q[0], xq4.x, s);
                s = dp4a_u8s8(q[1], xq4.y, s);
                s = dp4a_u8s8(q[2], xq4.z, s);
                s = dp4a_u8s8(q[3], xq4.w, s);
                idot[t] = s;
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            int32_t s = idot[t];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
                v = __fmaf_rn(-Tr::kCentre, sm_x[t][bi].sum_a, static_cast<float>(s)) * (d_val * sm_x[t][bi].scale);
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc[t] += v;
        }
        __syncthreads();
    }

    if (valid && lane == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            y[static_cast<int64_t>(t) * n_out + row] = acc[t];
        }
    }
}

template <int FTYPE>
void launch_mmvq_t(const uint8_t* w, size_t rb, const float* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n_out + 7) / 8);
    switch (ncols) {
    case 1: fitq_mmvq_dp4a_kernel<FTYPE, 1><<<blocks, 256, 0, s>>>(w, rb, x, y, n_in, n_out); break;
    case 2: fitq_mmvq_dp4a_kernel<FTYPE, 2><<<blocks, 256, 0, s>>>(w, rb, x, y, n_in, n_out); break;
    case 3: fitq_mmvq_dp4a_kernel<FTYPE, 3><<<blocks, 256, 0, s>>>(w, rb, x, y, n_in, n_out); break;
    case 4: fitq_mmvq_dp4a_kernel<FTYPE, 4><<<blocks, 256, 0, s>>>(w, rb, x, y, n_in, n_out); break;
    case 5: fitq_mmvq_dp4a_kernel<FTYPE, 5><<<blocks, 256, 0, s>>>(w, rb, x, y, n_in, n_out); break;
    case 6: fitq_mmvq_dp4a_kernel<FTYPE, 6><<<blocks, 256, 0, s>>>(w, rb, x, y, n_in, n_out); break;
    case 7: fitq_mmvq_dp4a_kernel<FTYPE, 7><<<blocks, 256, 0, s>>>(w, rb, x, y, n_in, n_out); break;
    case 8: fitq_mmvq_dp4a_kernel<FTYPE, 8><<<blocks, 256, 0, s>>>(w, rb, x, y, n_in, n_out); break;
    default:
        basalt::log::error("basalt", "fitq_mmvq_f32: ncols %d outside 1..8", ncols);
        std::exit(1);
    }
}

}  // namespace

bool fitq_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) noexcept {
    if (up_type < 0) up_type = gu_type;
    return fitq::is_fitq(gu_type) && fitq::is_fitq(up_type) && fitq::is_fitq(d_type) &&
           n_embd > 0 && n_ff > 0 && (n_embd % 128) == 0 && (n_ff % 128) == 0;
}

size_t fitq_expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff) noexcept {
    const size_t c = static_cast<size_t>(cap_entries);
    const size_t xq = al256(c * static_cast<size_t>(n_embd / 128) * sizeof(FitqAct128));
    const size_t fg = al256(c * static_cast<size_t>(n_ff) * sizeof(float));
    const size_t hq = al256(c * static_cast<size_t>(n_ff / 128) * sizeof(FitqAct128));
    return xq + 2 * fg + hq;
}

void fitq_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, float swiglu_limit) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!fitq_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff, L.up_type)) {
        basalt::log::error("basalt", "fitq_expert_grouped: unsupported types %d/%d/%d or shape %lldx%lld",
                           L.gu_type, L.up_type, L.d_type, (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t c = static_cast<size_t>(cap_entries);
    const size_t xq_bytes = al256(c * static_cast<size_t>(L.n_embd / 128) * sizeof(FitqAct128));
    const size_t fg_bytes = al256(c * static_cast<size_t>(L.n_ff) * sizeof(float));

    auto* xq = reinterpret_cast<FitqAct128*>(scratch);
    auto* gate = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + xq_bytes);
    auto* up = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + xq_bytes + fg_bytes);
    auto* hq = reinterpret_cast<FitqAct128*>(reinterpret_cast<uint8_t*>(scratch) + xq_bytes + 2 * fg_bytes);

    const int64_t gy = (grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    const float lim = swiglu_limit > 0.0f ? swiglu_limit : L.swiglu_limit;
    const bool plain_act = !L.gelu && L.gate_softcap <= 0.0f && L.up_softcap <= 0.0f && lim <= 0.0f;

    // 1. Token-deduplicated FWHT128 + INT8 quantize (1 CTA per 128-elem block -> 8x smaller L2 footprint).
    fitq_quant_x_tokens_kernel<<<static_cast<unsigned>(L.n_embd / 128), 256, 0, s>>>(
        grp_start, n_groups, ent_tok, x, static_cast<int>(L.n_embd), static_cast<int>(cap_entries), xq);
    check_cuda("fitq_expert_grouped/quant_x");

    // 2. Pipelined cp.async.cg.16B Gate+Up+SwiGLU (1 row/warp at T=1, 4 rows/warp at T>1) + flat hq quant + multi-token Down v2.
    if (plain_act && L.gu_type == L.up_type && L.n_ff <= 640) {
        const bool single_tok = (cap_entries <= 12);
        if (single_tok) {
            const dim3 ggu(static_cast<unsigned>((L.n_ff + 3) / 4), static_cast<unsigned>(gy));
            launch_gu_swiglu_ampere<true>(L.gu_type, ggu, s, grp_ptr, grp_start, n_groups, ent_tok, xq,
                                          L.up_off, L.gu_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), gate);
        } else {
            const dim3 ggu(static_cast<unsigned>((L.n_ff + 15) / 16), static_cast<unsigned>(gy));
            launch_gu_swiglu_ampere<false>(L.gu_type, ggu, s, grp_ptr, grp_start, n_groups, ent_tok, xq,
                                           L.up_off, L.gu_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), gate);
        }
        check_cuda("fitq_expert_grouped/gu_ampere");

        const int64_t h_warps = cap_entries * (L.n_ff / 128);
        const unsigned h_blocks = static_cast<unsigned>((h_warps + 7) / 8);
        fitq_hbuf_to_hq_kernel<<<h_blocks, 256, 0, s>>>(gate, grp_start, n_groups, static_cast<int>(L.n_ff), hq);
        check_cuda("fitq_expert_grouped/hq");

        // 32 output rows/CTA: 4 warps x (GROUPS_PER_W * SLAB_ROWS = 8) rows/warp.
        const dim3 gd(static_cast<unsigned>((L.n_embd + 31) / 32), static_cast<unsigned>(gy));
        if (L.n_ff == 512) {
            if (single_tok) {
                launch_down_ampere_v2<true, 4, true, 2>(L.d_type, gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq,
                                                        L.down_off, L.d_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), out);
            } else {
                launch_down_ampere_v2<false, 2, true, 4>(L.d_type, gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq,
                                                         L.down_off, L.d_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), out);
            }
        } else {
            if (single_tok) {
                launch_down_ampere_v2<true, 2, false, 4>(L.d_type, gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq,
                                                         L.down_off, L.d_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), out);
            } else {
                launch_down_ampere_v2<false, 2, false, 4>(L.d_type, gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq,
                                                          L.down_off, L.d_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), out);
            }
        }
        check_cuda("fitq_expert_grouped/down_ampere");
        return;
    }

    // General fallback for mixed gate/up types, clamp/softcap/GELU, or n_ff > 640.
    if (L.gu_type == L.up_type) {
        const dim3 ggu(static_cast<unsigned>((2 * L.n_ff + 7) / 8), static_cast<unsigned>(gy));
        launch_grouped_mat<0>(L.gu_type, ggu, s, grp_ptr, grp_start, n_groups, ent_tok, xq,
                              0, L.up_off, L.gu_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), gate, up);
    } else {
        const dim3 gm(static_cast<unsigned>((L.n_ff + 7) / 8), static_cast<unsigned>(gy));
        launch_grouped_mat<1>(L.gu_type, gm, s, grp_ptr, grp_start, n_groups, ent_tok, xq,
                              0, 0, L.gu_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), gate, nullptr);
        launch_grouped_mat<2>(L.up_type, gm, s, grp_ptr, grp_start, n_groups, ent_tok, xq,
                              L.up_off, 0, L.up_row, static_cast<int>(L.n_ff), static_cast<int>(L.n_embd), up, nullptr);
    }
    check_cuda("fitq_expert_grouped/gu");

    const int64_t h_warps = cap_entries * (L.n_ff / 128);
    const unsigned h_blocks = static_cast<unsigned>((h_warps + 7) / 8);
    if (L.gelu) {
        fitq_swiglu_quant_h_kernel<FitqAct::Gelu><<<h_blocks, 256, 0, s>>>(
            gate, up, grp_start, n_groups, static_cast<int>(L.n_ff), 0.0f, 0.0f, 0.0f, hq);
    } else if (L.gate_softcap > 0.0f || L.up_softcap > 0.0f) {
        fitq_swiglu_quant_h_kernel<FitqAct::Softcap><<<h_blocks, 256, 0, s>>>(
            gate, up, grp_start, n_groups, static_cast<int>(L.n_ff), 0.0f, L.gate_softcap, L.up_softcap, hq);
    } else if (lim > 0.0f) {
        fitq_swiglu_quant_h_kernel<FitqAct::Clamp><<<h_blocks, 256, 0, s>>>(
            gate, up, grp_start, n_groups, static_cast<int>(L.n_ff), lim, 0.0f, 0.0f, hq);
    } else {
        fitq_swiglu_quant_h_kernel<FitqAct::Plain><<<h_blocks, 256, 0, s>>>(
            gate, up, grp_start, n_groups, static_cast<int>(L.n_ff), 0.0f, 0.0f, 0.0f, hq);
    }
    check_cuda("fitq_expert_grouped/swiglu");

    const dim3 gd(static_cast<unsigned>((L.n_embd + 7) / 8), static_cast<unsigned>(gy));
    launch_grouped_mat<3>(L.d_type, gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq,
                          L.down_off, 0, L.d_row, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff), out, nullptr);
    check_cuda("fitq_expert_grouped/down");
}

void fitq_dequant_f16(int type, const void* src, int64_t n, uint16_t* dst, void* stream) {
    if (!fitq::is_fitq(type) || n < 0 || (n % 128) != 0) {
        basalt::log::error("basalt", "fitq_dequant_f16: bad type %d or n %lld", type, (long long) n);
        std::exit(1);
    }
    if (n == 0) return;
    const int64_t nb = n / 128;
    const unsigned blocks = static_cast<unsigned>((nb + 7) / 8);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* p = static_cast<const uint8_t*>(src);
    auto* d = reinterpret_cast<__half*>(dst);
    switch (type) {
    case fitq::kFITQ_T2:   fitq_dequant_flat_kernel<fitq::kFITQ_T2, __half><<<blocks, 256, 0, s>>>(p, nb, d); break;
    case fitq::kFITQ_T2P5: fitq_dequant_flat_kernel<fitq::kFITQ_T2P5, __half><<<blocks, 256, 0, s>>>(p, nb, d); break;
    case fitq::kFITQ_T3:   fitq_dequant_flat_kernel<fitq::kFITQ_T3, __half><<<blocks, 256, 0, s>>>(p, nb, d); break;
    case fitq::kFITQ_T3P5: fitq_dequant_flat_kernel<fitq::kFITQ_T3P5, __half><<<blocks, 256, 0, s>>>(p, nb, d); break;
    case fitq::kFITQ_T4:   fitq_dequant_flat_kernel<fitq::kFITQ_T4, __half><<<blocks, 256, 0, s>>>(p, nb, d); break;
    case fitq::kFITQ_T5:   fitq_dequant_flat_kernel<fitq::kFITQ_T5, __half><<<blocks, 256, 0, s>>>(p, nb, d); break;
    default: std::exit(1);
    }
    check_cuda("fitq_dequant_f16");
}

void fitq_dequant_f32(int type, const void* src, int64_t n, float* dst, void* stream) {
    if (!fitq::is_fitq(type) || n < 0 || (n % 128) != 0) {
        basalt::log::error("basalt", "fitq_dequant_f32: bad type %d or n %lld", type, (long long) n);
        std::exit(1);
    }
    if (n == 0) return;
    const int64_t nb = n / 128;
    const unsigned blocks = static_cast<unsigned>((nb + 7) / 8);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* p = static_cast<const uint8_t*>(src);
    switch (type) {
    case fitq::kFITQ_T2:   fitq_dequant_flat_kernel<fitq::kFITQ_T2, float><<<blocks, 256, 0, s>>>(p, nb, dst); break;
    case fitq::kFITQ_T2P5: fitq_dequant_flat_kernel<fitq::kFITQ_T2P5, float><<<blocks, 256, 0, s>>>(p, nb, dst); break;
    case fitq::kFITQ_T3:   fitq_dequant_flat_kernel<fitq::kFITQ_T3, float><<<blocks, 256, 0, s>>>(p, nb, dst); break;
    case fitq::kFITQ_T3P5: fitq_dequant_flat_kernel<fitq::kFITQ_T3P5, float><<<blocks, 256, 0, s>>>(p, nb, dst); break;
    case fitq::kFITQ_T4:   fitq_dequant_flat_kernel<fitq::kFITQ_T4, float><<<blocks, 256, 0, s>>>(p, nb, dst); break;
    case fitq::kFITQ_T5:   fitq_dequant_flat_kernel<fitq::kFITQ_T5, float><<<blocks, 256, 0, s>>>(p, nb, dst); break;
    default: std::exit(1);
    }
    check_cuda("fitq_dequant_f32");
}

void fitq_dequant_gu_f16(int gu_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd,
                         uint16_t* dst, void* stream, int up_type) {
    if (up_type < 0) up_type = gu_type;
    if (!fitq::is_fitq(gu_type) || !fitq::is_fitq(up_type) || n_ff <= 0 || n_embd <= 0 || (n_embd % 128) != 0) {
        basalt::log::error("basalt", "fitq_dequant_gu_f16: bad types %d/%d or shape %lldx%lld",
                           gu_type, up_type, (long long) n_ff, (long long) n_embd);
        std::exit(1);
    }
    const int64_t nb_row = n_embd / 128;
    const unsigned blocks = static_cast<unsigned>((n_ff * nb_row + 7) / 8);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* d = reinterpret_cast<__half*>(dst);
    auto launch_half = [&](int ty, const void* src, int64_t row_off) {
        const auto* p = static_cast<const uint8_t*>(src);
        switch (ty) {
        case fitq::kFITQ_T2:   fitq_dequant_rows_strided_f16_kernel<fitq::kFITQ_T2><<<blocks, 256, 0, s>>>(p, n_ff, nb_row, 2, row_off, d); break;
        case fitq::kFITQ_T2P5: fitq_dequant_rows_strided_f16_kernel<fitq::kFITQ_T2P5><<<blocks, 256, 0, s>>>(p, n_ff, nb_row, 2, row_off, d); break;
        case fitq::kFITQ_T3:   fitq_dequant_rows_strided_f16_kernel<fitq::kFITQ_T3><<<blocks, 256, 0, s>>>(p, n_ff, nb_row, 2, row_off, d); break;
        case fitq::kFITQ_T3P5: fitq_dequant_rows_strided_f16_kernel<fitq::kFITQ_T3P5><<<blocks, 256, 0, s>>>(p, n_ff, nb_row, 2, row_off, d); break;
        case fitq::kFITQ_T4:   fitq_dequant_rows_strided_f16_kernel<fitq::kFITQ_T4><<<blocks, 256, 0, s>>>(p, n_ff, nb_row, 2, row_off, d); break;
        case fitq::kFITQ_T5:   fitq_dequant_rows_strided_f16_kernel<fitq::kFITQ_T5><<<blocks, 256, 0, s>>>(p, n_ff, nb_row, 2, row_off, d); break;
        default: std::exit(1);
        }
    };
    launch_half(gu_type, gate, 0);
    launch_half(up_type, up, 1);
    check_cuda("fitq_dequant_gu_f16");
}

void fitq_mmvq_f32(int type, const void* weights, const float* x, float* y, int n_in, int n_out, int ncols,
                   void* stream) {
    if (!fitq::is_fitq(type) || n_in <= 0 || (n_in % 128) != 0 || n_out <= 0 || ncols < 1 || ncols > 8) {
        basalt::log::error("basalt", "fitq_mmvq_f32: bad args type=%d n_in=%d n_out=%d ncols=%d", type, n_in, n_out, ncols);
        std::exit(1);
    }
    const size_t rb = fitq::row_bytes(type, n_in);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* w = static_cast<const uint8_t*>(weights);
    switch (type) {
    case fitq::kFITQ_T2:   launch_mmvq_t<fitq::kFITQ_T2>(w, rb, x, y, n_in, n_out, ncols, s); break;
    case fitq::kFITQ_T2P5: launch_mmvq_t<fitq::kFITQ_T2P5>(w, rb, x, y, n_in, n_out, ncols, s); break;
    case fitq::kFITQ_T3:   launch_mmvq_t<fitq::kFITQ_T3>(w, rb, x, y, n_in, n_out, ncols, s); break;
    case fitq::kFITQ_T3P5: launch_mmvq_t<fitq::kFITQ_T3P5>(w, rb, x, y, n_in, n_out, ncols, s); break;
    case fitq::kFITQ_T4:   launch_mmvq_t<fitq::kFITQ_T4>(w, rb, x, y, n_in, n_out, ncols, s); break;
    case fitq::kFITQ_T5:   launch_mmvq_t<fitq::kFITQ_T5>(w, rb, x, y, n_in, n_out, ncols, s); break;
    default: std::exit(1);
    }
    check_cuda("fitq_mmvq_f32");
}

}  // namespace basalt::kernels
