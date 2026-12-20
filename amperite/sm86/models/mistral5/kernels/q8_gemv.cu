// sm_86 streaming Q8_0 planes GEMV with fused activation quantization, RMSNorm+quantize, BF16 rounding,
// clamped_relu2 epilogue, and up to 5-segment multi-output dispatch for Mistral 5 Nano decode windows (n = 1..4).
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

__device__ __forceinline__ float bf16r_hw(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint16_t ld_stream_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ float apply_epilogue(float v, Q8Epilogue epi, float clamp) {
    if (epi == Q8Epilogue::Bf16) return bf16r_hw(v);
    if (epi == Q8Epilogue::ClampedRelu2) {
        const float r = bf16r_hw(v);
        if (r <= 0.0f) return 0.0f;
        const float c = clamp * tanhf(r * (1.0f / clamp));
        return bf16r_hw(c * c);
    }
    return v;
}

// Quantize float [n_tokens][n_in] -> aligned int8 [n_tokens][n_in] + float [n_tokens][n_in / 32].
// One warp per 32-element block; 4 warps (128 threads) per block.
__global__ void __launch_bounds__(128)
q8_quantize_sm86_kernel(const float* __restrict__ x, int8_t* __restrict__ x_qs, float* __restrict__ x_d,
                        int n_in, int total_blocks) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const float v = x[(size_t) blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    x_qs[(size_t) blk * 32 + lane] = (int8_t) q;
    if (lane == 0) x_d[blk] = d;
}

// Fused RMSNorm(x, w, eps) -> optional bf16 round -> aligned Q8_1 quantization (one 256-thread block per token).
// Each warp owns a strided set of 32-element blocks so Q8_1 amax reduction stays warp-local with zero shared traffic.
template <bool kRoundBf16, int kMaxPerWarp>
__global__ void __launch_bounds__(256)
rms_norm_q8_sm86_kernel(const float* __restrict__ x, const float* __restrict__ w, int8_t* __restrict__ x_qs,
                        float* __restrict__ x_d, int n_in, float eps) {
    __shared__ float red[8];
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const float* xr = x + (size_t) t * n_in;

    float vals[kMaxPerWarp];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxPerWarp; ++k) {
        const int b = warp + k * 8;
        if (b < nb) {
            const float v = xr[b * 32 + lane];
            vals[k] = v;
            ss = fmaf(v, v, ss);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float scale = rsqrtf(tot / (float) n_in + eps);

    int8_t* qr = x_qs + (size_t) t * n_in;
    float* dr = x_d + (size_t) t * nb;
#pragma unroll
    for (int k = 0; k < kMaxPerWarp; ++k) {
        const int b = warp + k * 8;
        if (b < nb) {
            const int col = b * 32 + lane;
            float v = vals[k] * scale * w[col];
            if constexpr (kRoundBf16) v = bf16r_hw(v);
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d = amax * (1.0f / 127.0f);
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = max(-127, min(127, q));
            qr[col] = (int8_t) q;
            if (lane == 0) dr[b] = d;
        }
    }
}

// Core warp-level Q8_0 row dot product shared by single-output and segmented kernels.
// 1 warp per output row, 2 lanes per 32-element block (lane 2b = bytes 0..15, lane 2b+1 = bytes 16..31).
// Only even lanes load weight/activation scales and execute FP32 FMAs after the 1-shuffle block reduction.
template <int NC, bool kExact3072>
__device__ __forceinline__ void q8_row_dot(const int8_t* __restrict__ codes, const half* __restrict__ scales,
                                           const int8_t* __restrict__ x_qs, const float* __restrict__ x_d,
                                           int row, int n_in, float (&acc)[NC]) {
    const int lane = threadIdx.x & 31;
    const int b = lane >> 1;
    const bool even = (lane & 1) == 0;
    const int nb = kExact3072 ? 96 : (n_in >> 5);
    const int steps = kExact3072 ? 6 : (nb >> 4);
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(codes + (size_t) row * n_in) + lane * 16;
    const half* sr = scales + (size_t) row * nb + b;

#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if constexpr (kExact3072) {
        uint4 wq[3];
        uint16_t ws[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            wq[i] = ld_stream_u4(wr + i * 512);
            if (even) ws[i] = ld_stream_u16(sr + i * 16);
        }
#pragma unroll
        for (int batch = 0; batch < 2; ++batch) {
            uint4 wq_next[3];
            uint16_t ws_next[3];
            if (batch == 0) {
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    wq_next[i] = ld_stream_u4(wr + (i + 3) * 512);
                    if (even) ws_next[i] = ld_stream_u16(sr + (i + 3) * 16);
                }
            }
            const int s_base = batch * 3;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int s = s_base + i;
                const float dw = even ? __half2float(__ushort_as_half(ws[i])) : 0.0f;
                const uint4 wv = wq[i];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_qs + (size_t) c * 3072 + s * 512 + lane * 16));
                    int dot = dp4a_s8(wv.x, xv.x, 0);
                    dot = dp4a_s8(wv.y, xv.y, dot);
                    dot = dp4a_s8(wv.z, xv.z, dot);
                    dot = dp4a_s8(wv.w, xv.w, dot);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    if (even) {
                        const float dx = __ldg(x_d + (size_t) c * 96 + s * 16 + b);
                        acc[c] = fmaf(dw * dx, (float) dot, acc[c]);
                    }
                }
            }
            if (batch == 0) {
#pragma unroll
                for (int i = 0; i < 3; ++i) { wq[i] = wq_next[i]; ws[i] = ws_next[i]; }
            }
        }
    } else {
        constexpr int B = 4;
        for (int s0 = 0; s0 < steps; s0 += B) {
            uint4 wq[B];
            uint16_t ws[B];
#pragma unroll
            for (int i = 0; i < B; ++i) {
                if (s0 + i < steps) {
                    wq[i] = ld_stream_u4(wr + (size_t) (s0 + i) * 512);
                    if (even) ws[i] = ld_stream_u16(sr + (size_t) (s0 + i) * 16);
                }
            }
#pragma unroll
            for (int i = 0; i < B; ++i) {
                const int s = s0 + i;
                if (s >= steps) break;
                const float dw = even ? __half2float(__ushort_as_half(ws[i])) : 0.0f;
                const uint4 wv = wq[i];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_qs + (size_t) c * n_in + (size_t) s * 512 + lane * 16));
                    int dot = dp4a_s8(wv.x, xv.x, 0);
                    dot = dp4a_s8(wv.y, xv.y, dot);
                    dot = dp4a_s8(wv.z, xv.z, dot);
                    dot = dp4a_s8(wv.w, xv.w, dot);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    if (even) {
                        const float dx = __ldg(x_d + (size_t) c * nb + s * 16 + b);
                        acc[c] = fmaf(dw * dx, (float) dot, acc[c]);
                    }
                }
            }
        }
        // Tail step when nb % 16 != 0 (e.g. n_in = 768 -> nb = 24, rem = 8 blocks).
        // Keep __shfl_xor_sync warp-convergent across all 32 lanes.
        const int rem = nb - steps * 16;
        if (rem > 0) {
            const bool active = b < rem;
            const uint4 wv = active ? ld_stream_u4(wr + (size_t) steps * 512) : make_uint4(0, 0, 0, 0);
            const float dw = (active && even) ? __half2float(__ushort_as_half(ld_stream_u16(sr + steps * 16))) : 0.0f;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint4 xv = active ? __ldg(reinterpret_cast<const uint4*>(x_qs + (size_t) c * n_in + (size_t) steps * 512 + lane * 16))
                                        : make_uint4(0, 0, 0, 0);
                int dot = dp4a_s8(wv.x, xv.x, 0);
                dot = dp4a_s8(wv.y, xv.y, dot);
                dot = dp4a_s8(wv.z, xv.z, dot);
                dot = dp4a_s8(wv.w, xv.w, dot);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                if (active && even) {
                    const float dx = __ldg(x_d + (size_t) c * nb + steps * 16 + b);
                    acc[c] = fmaf(dw * dx, (float) dot, acc[c]);
                }
            }
        }
    }
}

template <int NC, int kWarps, Q8Epilogue kEpi, bool kExact3072>
__global__ void __launch_bounds__(kWarps * 32)
q8_gemv_sm86_kernel(const int8_t* __restrict__ codes, const half* __restrict__ scales,
                    const int8_t* __restrict__ x_qs, const float* __restrict__ x_d,
                    float* __restrict__ y, int n_in, int n_out, float clamp) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;
    if (row >= n_out) return;

    float acc[NC];
    q8_row_dot<NC, kExact3072>(codes, scales, x_qs, x_d, row, n_in, acc);

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        if (lane == 0) y[(size_t) c * n_out + row] = apply_epilogue(v, kEpi, clamp);
    }
}

struct SegDesc {
    int n;
    int row0[5];
    int n_out[5];
    int end_blk[5];
    float* y[5];
};

template <int NC, Q8Epilogue kEpi, bool kExact3072>
__global__ void __launch_bounds__(128)
q8_gemv_sm86_seg_kernel(const int8_t* __restrict__ codes, const half* __restrict__ scales,
                        const int8_t* __restrict__ x_qs, const float* __restrict__ x_d,
                        SegDesc sd, int n_in, float clamp) {
    const int bx = blockIdx.x;
    // Select segment fields with compile-time indices so SegDesc stays in cmem[0] with zero local stack frame.
    int prev_end = 0;
    int seg_row0 = sd.row0[0];
    int seg_n_out = sd.n_out[0];
    float* y = sd.y[0];
    if (bx >= sd.end_blk[0]) { prev_end = sd.end_blk[0]; seg_row0 = sd.row0[1]; seg_n_out = sd.n_out[1]; y = sd.y[1]; }
    if (bx >= sd.end_blk[1]) { prev_end = sd.end_blk[1]; seg_row0 = sd.row0[2]; seg_n_out = sd.n_out[2]; y = sd.y[2]; }
    if (bx >= sd.end_blk[2]) { prev_end = sd.end_blk[2]; seg_row0 = sd.row0[3]; seg_n_out = sd.n_out[3]; y = sd.y[3]; }
    if (bx >= sd.end_blk[3]) { prev_end = sd.end_blk[3]; seg_row0 = sd.row0[4]; seg_n_out = sd.n_out[4]; y = sd.y[4]; }

    const int local_row = (bx - prev_end) * 4 + (threadIdx.x >> 5);
    if (local_row >= seg_n_out) return;

    const int row = seg_row0 + local_row;
    const int lane = threadIdx.x & 31;

    float acc[NC];
    q8_row_dot<NC, kExact3072>(codes, scales, x_qs, x_d, row, n_in, acc);

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        if (lane == 0) y[(size_t) c * seg_n_out + local_row] = apply_epilogue(v, kEpi, clamp);
    }
}

template <int NC, Q8Epilogue kEpi>
void dispatch_single(const int8_t* codes, const half* scales, const int8_t* x_qs, const float* x_d, float* y,
                     int n_in, int n_out, float clamp, cudaStream_t s) {
    if (n_out <= 1024) {
        constexpr int kW = 2;
        const int blocks = (n_out + kW - 1) / kW;
        if (n_in == 3072) q8_gemv_sm86_kernel<NC, kW, kEpi, true><<<blocks, kW * 32, 0, s>>>(codes, scales, x_qs, x_d, y, n_in, n_out, clamp);
        else q8_gemv_sm86_kernel<NC, kW, kEpi, false><<<blocks, kW * 32, 0, s>>>(codes, scales, x_qs, x_d, y, n_in, n_out, clamp);
    } else {
        constexpr int kW = 4;
        const int blocks = (n_out + kW - 1) / kW;
        if (n_in == 3072) q8_gemv_sm86_kernel<NC, kW, kEpi, true><<<blocks, kW * 32, 0, s>>>(codes, scales, x_qs, x_d, y, n_in, n_out, clamp);
        else q8_gemv_sm86_kernel<NC, kW, kEpi, false><<<blocks, kW * 32, 0, s>>>(codes, scales, x_qs, x_d, y, n_in, n_out, clamp);
    }
}

template <int NC, Q8Epilogue kEpi>
void dispatch_seg(const int8_t* codes, const half* scales, const int8_t* x_qs, const float* x_d, const SegDesc& sd,
                  int end, int n_in, float clamp, cudaStream_t s) {
    if (n_in == 3072) q8_gemv_sm86_seg_kernel<NC, kEpi, true><<<end, 128, 0, s>>>(codes, scales, x_qs, x_d, sd, n_in, clamp);
    else q8_gemv_sm86_seg_kernel<NC, kEpi, false><<<end, 128, 0, s>>>(codes, scales, x_qs, x_d, sd, n_in, clamp);
}

}  // namespace

size_t q8_act_sm86_bytes(int n_in, int n_tokens) {
    const size_t qs = ((size_t) n_tokens * n_in + 63ull) & ~63ull;
    const size_t ds = (size_t) n_tokens * (n_in / 32) * sizeof(float);
    return qs + ds;
}

void q8_quantize_sm86(const float* x, void* x_act, int n_in, int n_tokens, void* stream) {
    const int total_blocks = n_tokens * (n_in >> 5);
    const size_t qs_off = ((size_t) n_tokens * n_in + 63ull) & ~63ull;
    int8_t* x_qs = static_cast<int8_t*>(x_act);
    float* x_d = reinterpret_cast<float*>(x_qs + qs_off);
    const int grid = (total_blocks + 3) / 4;
    q8_quantize_sm86_kernel<<<grid, 128, 0, as_stream(stream)>>>(x, x_qs, x_d, n_in, total_blocks);
    check_launch("q8_quantize_sm86");
}

void rms_norm_q8_sm86(const float* x, const float* w, void* x_act, int n_in, int n_tokens, float eps, bool round_bf16,
                      void* stream) {
    const size_t qs_off = ((size_t) n_tokens * n_in + 63ull) & ~63ull;
    int8_t* x_qs = static_cast<int8_t*>(x_act);
    float* x_d = reinterpret_cast<float*>(x_qs + qs_off);
    const cudaStream_t s = as_stream(stream);
    if (n_in <= 1024) {
        if (round_bf16) rms_norm_q8_sm86_kernel<true, 4><<<n_tokens, 256, 0, s>>>(x, w, x_qs, x_d, n_in, eps);
        else rms_norm_q8_sm86_kernel<false, 4><<<n_tokens, 256, 0, s>>>(x, w, x_qs, x_d, n_in, eps);
    } else {
        if (round_bf16) rms_norm_q8_sm86_kernel<true, 16><<<n_tokens, 256, 0, s>>>(x, w, x_qs, x_d, n_in, eps);
        else rms_norm_q8_sm86_kernel<false, 16><<<n_tokens, 256, 0, s>>>(x, w, x_qs, x_d, n_in, eps);
    }
    check_launch("rms_norm_q8_sm86");
}

void q8_gemv_sm86(const void* w_planes, const void* x_act, float* y, int n_in, int n_out, int n_tokens,
                  Q8Epilogue epi, float clamp, void* stream) {
    const int8_t* codes = static_cast<const int8_t*>(w_planes);
    const half* scales = reinterpret_cast<const half*>(codes + (size_t) n_out * n_in);
    const size_t qs_off = ((size_t) n_tokens * n_in + 63ull) & ~63ull;
    const int8_t* x_qs = static_cast<const int8_t*>(x_act);
    const float* x_d = reinterpret_cast<const float*>(x_qs + qs_off);
    const cudaStream_t s = as_stream(stream);
    const int nb = n_in >> 5;
    for (int off = 0; off < n_tokens; off += 4) {
        const int nt = n_tokens - off < 4 ? n_tokens - off : 4;
        const int8_t* xq = x_qs + (size_t) off * n_in;
        const float* xd = x_d + (size_t) off * nb;
        float* yp = y + (size_t) off * n_out;
        switch (nt) {
            case 1:
                if (epi == Q8Epilogue::Bf16) dispatch_single<1, Q8Epilogue::Bf16>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                else if (epi == Q8Epilogue::ClampedRelu2) dispatch_single<1, Q8Epilogue::ClampedRelu2>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                else dispatch_single<1, Q8Epilogue::Plain>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                break;
            case 2:
                if (epi == Q8Epilogue::Bf16) dispatch_single<2, Q8Epilogue::Bf16>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                else if (epi == Q8Epilogue::ClampedRelu2) dispatch_single<2, Q8Epilogue::ClampedRelu2>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                else dispatch_single<2, Q8Epilogue::Plain>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                break;
            case 3:
                if (epi == Q8Epilogue::Bf16) dispatch_single<3, Q8Epilogue::Bf16>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                else if (epi == Q8Epilogue::ClampedRelu2) dispatch_single<3, Q8Epilogue::ClampedRelu2>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                else dispatch_single<3, Q8Epilogue::Plain>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                break;
            default:
                if (epi == Q8Epilogue::Bf16) dispatch_single<4, Q8Epilogue::Bf16>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                else if (epi == Q8Epilogue::ClampedRelu2) dispatch_single<4, Q8Epilogue::ClampedRelu2>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                else dispatch_single<4, Q8Epilogue::Plain>(codes, scales, xq, xd, yp, n_in, n_out, clamp, s);
                break;
        }
    }
    check_launch("q8_gemv_sm86");
}

void q8_gemv_sm86_segments(const void* w_planes, int total_rows, const Q8Seg5& seg, const void* x_act,
                           int n_in, int n_tokens, Q8Epilogue epi, float clamp, void* stream) {
    const int8_t* codes = static_cast<const int8_t*>(w_planes);
    const half* scales = reinterpret_cast<const half*>(codes + (size_t) total_rows * n_in);
    const size_t qs_off = ((size_t) n_tokens * n_in + 63ull) & ~63ull;
    const int8_t* x_qs = static_cast<const int8_t*>(x_act);
    const float* x_d = reinterpret_cast<const float*>(x_qs + qs_off);
    const cudaStream_t s = as_stream(stream);

    SegDesc sd{};
    sd.n = seg.n;
    int end = 0;
    for (int i = 0; i < 5; ++i) {
        const int k = i < seg.n ? i : seg.n - 1;
        if (i < seg.n) end += (seg.n_out[i] + 3) / 4;
        sd.end_blk[i] = end;
        sd.row0[i] = seg.row0[k];
        sd.n_out[i] = seg.n_out[k];
        sd.y[i] = seg.y[k];
    }
    const int nb = n_in >> 5;
    for (int off = 0; off < n_tokens; off += 4) {
        const int nt = n_tokens - off < 4 ? n_tokens - off : 4;
        SegDesc sdc = sd;
        if (off > 0) {
            for (int i = 0; i < 5; ++i) sdc.y[i] += (size_t) off * sdc.n_out[i];
        }
        const int8_t* xq = x_qs + (size_t) off * n_in;
        const float* xd = x_d + (size_t) off * nb;
        switch (nt) {
            case 1:
                if (epi == Q8Epilogue::Bf16) dispatch_seg<1, Q8Epilogue::Bf16>(codes, scales, xq, xd, sdc, end, n_in, clamp, s);
                else dispatch_seg<1, Q8Epilogue::Plain>(codes, scales, xq, xd, sdc, end, n_in, clamp, s);
                break;
            case 2:
                if (epi == Q8Epilogue::Bf16) dispatch_seg<2, Q8Epilogue::Bf16>(codes, scales, xq, xd, sdc, end, n_in, clamp, s);
                else dispatch_seg<2, Q8Epilogue::Plain>(codes, scales, xq, xd, sdc, end, n_in, clamp, s);
                break;
            case 3:
                if (epi == Q8Epilogue::Bf16) dispatch_seg<3, Q8Epilogue::Bf16>(codes, scales, xq, xd, sdc, end, n_in, clamp, s);
                else dispatch_seg<3, Q8Epilogue::Plain>(codes, scales, xq, xd, sdc, end, n_in, clamp, s);
                break;
            default:
                if (epi == Q8Epilogue::Bf16) dispatch_seg<4, Q8Epilogue::Bf16>(codes, scales, xq, xd, sdc, end, n_in, clamp, s);
                else dispatch_seg<4, Q8Epilogue::Plain>(codes, scales, xq, xd, sdc, end, n_in, clamp, s);
                break;
        }
    }
    check_launch("q8_gemv_sm86_segments");
}

}  // namespace basalt::models::mistral5
