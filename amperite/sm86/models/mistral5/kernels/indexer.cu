// The DSA indexer: E4M3 quantisation of q and k, the logits over the cached keys, and the exact top-k.
//
// logit(s) = sum_h wq[h] * relu(q8_h . k8_s) * kscale_s, with q8 and k8 the E4M3 codes decoded. The chosen positions come out
// in ascending position order, so the attention that reads them sums in a fixed order.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kDim = 128;
constexpr int kHeads = 4;

__device__ __forceinline__ float block_max128(float v, float* red) {
    v = warp_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = red[0];
    for (int i = 1; i < (int) (blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    return m;
}

__device__ __forceinline__ uint32_t e4m3x2_to_half2_u32(uint16_t pair) {
    // Codes are finite (q/k come from clamped e4m3_encode): move exponent and mantissa into FP16 fields, scale by
    // 2^-8 in the encoding, then multiply by 256 (exact).  The CUDA software conversion is much slower on sm_86.
    const uint32_t w = pair;
    const uint32_t u = (w & 0xFFu) | ((w & 0xFF00u) << 8);
    const uint32_t v = ((u & 0x007F007Fu) << 7) | ((u & 0x00800080u) << 8);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&v), __float2half2_rn(256.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_f16_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(kDim) q_prep_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                       uint8_t* __restrict__ q8, float* __restrict__ wq, int heads,
                                                       float weights_scale) {
    __shared__ float red[8];
    const size_t vec = blockIdx.x;  // token * heads + head
    const float v = q[vec * kDim + threadIdx.x];
    const float amax = block_max128(fabsf(v), red);
    const float scale = ue8m0_scale(amax);
    const float s = fminf(fmaxf(v * (1.0f / scale), -448.0f), 448.0f);
    q8[vec * kDim + threadIdx.x] = e4m3_encode(s);
    if (threadIdx.x == 0) wq[vec] = w[vec] * scale * weights_scale;
    (void) heads;
}

__global__ void __launch_bounds__(kDim)
k_write_kernel(const float* __restrict__ k, const uint16_t* __restrict__ ln_w, const uint16_t* __restrict__ ln_b,
               uint8_t* __restrict__ codes, float* __restrict__ scales, int pos0, float eps) {
    __shared__ float red[8];
    const int t = blockIdx.x, i = threadIdx.x;
    const float x = k[(size_t) t * kDim + i];
    const float mean = block_sum(x, red) / (float) kDim;
    const float dx = x - mean;
    const float var = block_sum(dx * dx, red) / (float) kDim;
    const float rstd = rsqrtf(var + eps);
    const float n = bf16r(dx * rstd * bf16_to_f32(ln_w[i]) + bf16_to_f32(ln_b[i]));
    const float amax = block_max128(fabsf(n), red);
    const float scale = ue8m0_scale(amax);
    const float s = fminf(fmaxf(n * (1.0f / scale), -448.0f), 448.0f);
    codes[(size_t) (pos0 + t) * kDim + i] = e4m3_encode(s);
    if (i == 0) scales[pos0 + t] = scale;
}

// Coalesced FP16 tensor-core logits: kBT tokens (2 tokens = 8 heads per N8 MMA tile) against 64 keys per block,
// decoding each E4M3 key row once across kBT tokens with exact E4M3 -> FP16 conversion.
template <int kBT>
__global__ void __launch_bounds__(128)
logits_mma_kernel(const uint8_t* __restrict__ q8, const float* __restrict__ wq, const uint8_t* __restrict__ codes,
                  const float* __restrict__ scales, int pos0, int n_tokens, float* __restrict__ logits, int ctx_max) {
    constexpr int kBlockKeys = 64;
    constexpr int kKeyStride = 144;  // 128 + 16 pad (16-byte aligned, bank-conflict free)
    constexpr int kNT = (kBT + 1) / 2;
    __shared__ __align__(16) uint32_t qs[kNT * 8][kDim / 2];
    __shared__ __align__(16) uint8_t ks[kBlockKeys][kKeyStride];
    __shared__ float wqs[kBT * kHeads];

    const int t0 = blockIdx.y * kBT;
    const int tn = min(kBT, n_tokens - t0);
    const int n_max = pos0 + t0 + tn;
    const int s0 = blockIdx.x * kBlockKeys;
    if (s0 >= n_max) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;

    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(q8 + (size_t) t0 * kHeads * kDim);
    for (int i = tid; i < tn * kHeads * (kDim / 2); i += 128) {
        qs[i >> 6][i & 63] = e4m3x2_to_half2_u32(q16[i]);
    }
    if (tid < tn * kHeads) wqs[tid] = wq[(size_t) t0 * kHeads + tid];

    // Coalesced 16-byte loads of 64 keys x 128 bytes = 512 uint4s (4 per thread).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 128;
        const int r = idx >> 3;         // 0..63
        const int c16 = idx & 7;        // 0..7 (each 16 bytes)
        const int s = s0 + r;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (s < n_max) v = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) s * kDim) + c16);
        reinterpret_cast<uint4*>(&ks[r][0])[c16] = v;
    }
    __syncthreads();

    float acc[kNT][4] = {};
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int kk = 0; kk < kDim; kk += 16) {
        uint32_t a[4];
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&ks[r0][kk]);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&ks[r1][kk]);
        a[0] = e4m3x2_to_half2_u32(p0[tq]);
        a[1] = e4m3x2_to_half2_u32(p1[tq]);
        a[2] = e4m3x2_to_half2_u32(p0[4 + tq]);
        a[3] = e4m3x2_to_half2_u32(p1[4 + tq]);
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const uint32_t b0 = (kBT == 1 && g >= kHeads) ? 0u : qs[nt * 8 + g][(kk >> 1) + tq];
            const uint32_t b1 = (kBT == 1 && g >= kHeads) ? 0u : qs[nt * 8 + g][(kk >> 1) + 4 + tq];
            mma_f16_m16n8k16(acc[nt], a, b0, b1);
        }
    }

    const int s_a = s0 + r0;
    const int s_b = s0 + r1;
    const float sc_a = s_a < n_max ? scales[s_a] : 0.f;
    const float sc_b = s_b < n_max ? scales[s_b] : 0.f;
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
        const int tl = nt * 2 + (tq >> 1);
        const int base_w = nt * 8 + (tq << 1);
        float v0 = 0.f, v1 = 0.f;
        if (tl < tn) {
            const float w0 = wqs[base_w], w1 = wqs[base_w + 1];
            v0 = fmaf(w0, fmaxf(acc[nt][0], 0.f), w1 * fmaxf(acc[nt][1], 0.f));
            v1 = fmaf(w0, fmaxf(acc[nt][2], 0.f), w1 * fmaxf(acc[nt][3], 0.f));
        }
        v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
        if ((tq & 1) == 0 && tl < tn) {
            const int tok = t0 + tl;
            const int n_tok = pos0 + tok + 1;
            if (s_a < n_tok) logits[(size_t) tok * ctx_max + s_a] = v0 * sc_a;
            if (s_b < n_tok) logits[(size_t) tok * ctx_max + s_b] = v1 * sc_b;
        }
    }
}

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = f32_bits(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive prefix count of `flag` over the block, and the block's total. wsum: 32 ints.
__device__ __forceinline__ int block_scan(bool flag, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const uint32_t m = __ballot_sync(0xffffffffu, flag);
    const int pre = __popc(m & ((1u << lane) - 1u));
    __syncthreads();
    if (lane == 0) wsum[w] = __popc(m);
    __syncthreads();
    int base = 0, tot = 0;
    for (int i = 0; i < nw; ++i) {
        if (i < w) base += wsum[i];
        tot += wsum[i];
    }
    total = tot;
    return base + pre;
}

__global__ void __launch_bounds__(1024)
select_kernel(const float* __restrict__ logits, int ctx_max, int pos0, int topk, int32_t* __restrict__ idx) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_remaining;
    __shared__ int wsum[32];
    __shared__ int s_taken_eq, s_out;
    const int t = blockIdx.x;
    const int n = pos0 + t + 1;
    const float* row = logits + (size_t) t * ctx_max;
    int32_t* out = idx + (size_t) t * topk;
    if (n <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) out[i] = i < n ? i : -1;
        return;
    }
    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_remaining = topk;
        s_taken_eq = 0;
        s_out = 0;
    }
    __syncthreads();
    const int n4 = n >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    auto warp_hist_add = [&](bool match, unsigned bin) {
        const uint32_t active = __ballot_sync(0xffffffffu, match);
        if (!match) return;
        const uint32_t same = __match_any_sync(active, bin);
        if ((threadIdx.x & 31) == (__ffs(same) - 1)) atomicAdd(&hist[bin], (unsigned) __popc(same));
    };
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0) {
            const int stride_lim = ((n4 + blockDim.x - 1) / blockDim.x) * blockDim.x;
            for (int i = threadIdx.x; i < stride_lim; i += blockDim.x) {
                if (i < n4) {
                    const float4 v = row4[i];
                    const uint32_t k0 = order_key(v.x), k1 = order_key(v.y), k2 = order_key(v.z), k3 = order_key(v.w);
                    warp_hist_add((k0 & mask) == prefix, (k0 >> shift) & 255u);
                    warp_hist_add((k1 & mask) == prefix, (k1 >> shift) & 255u);
                    warp_hist_add((k2 & mask) == prefix, (k2 >> shift) & 255u);
                    warp_hist_add((k3 & mask) == prefix, (k3 >> shift) & 255u);
                } else {
                    warp_hist_add(false, 0u);
                    warp_hist_add(false, 0u);
                    warp_hist_add(false, 0u);
                    warp_hist_add(false, 0u);
                }
            }
            for (int i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) {
                const uint32_t k = order_key(row[i]);
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
        } else {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const uint32_t k = order_key(row[i]);
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int rem = s_remaining, bin = 0;
            for (int b = 255; b >= 0; --b) {
                if ((int) hist[b] >= rem) {
                    bin = b;
                    break;
                }
                rem -= (int) hist[b];
            }
            s_remaining = rem;
            s_prefix = prefix | ((unsigned) bin << shift);
            s_mask = mask | (0xFFu << shift);
        }
        __syncthreads();
    }
    const unsigned thr = s_prefix;
    const int eq_want = s_remaining;  // how many of the keys equal to thr are taken (the first by position)
    for (int base = 0; base < n; base += blockDim.x) {
        if (s_out >= topk) break;
        const int i = base + threadIdx.x;
        uint32_t k = 0;
        if (i < n) k = order_key(row[i]);
        const bool gt = i < n && k > thr;
        const bool eq = i < n && k == thr;
        int eq_total;
        const int eq_pre = block_scan(eq, wsum, eq_total);
        const bool take_eq = eq && (s_taken_eq + eq_pre) < eq_want;
        int sel_total;
        const int sel_pre = block_scan(gt || take_eq, wsum, sel_total);
        if (gt || take_eq) out[s_out + sel_pre] = i;
        __syncthreads();
        if (threadIdx.x == 0) {
            s_taken_eq += eq_total;
            s_out += sel_total;
        }
        __syncthreads();
    }
}

void check_dims(const IndexDims& d) {
    if (d.dim != kDim || d.heads != kHeads)
        throw std::runtime_error("mistral5 indexer: the kernels are built for 4 heads of 128");
}

}  // namespace

void index_q_prep(const IndexDims& d, const float* q, const float* w, uint8_t* q8, float* wq, int n_tokens, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    const float ws = (1.0f / sqrtf((float) d.dim)) * (1.0f / sqrtf((float) d.heads));
    q_prep_kernel<<<n_tokens * d.heads, kDim, 0, as_stream(stream)>>>(q, w, q8, wq, d.heads, ws);
    finish("index_q_prep", stream);
}

void index_k_write(const IndexDims& d, const float* k, const uint16_t* ln_w, const uint16_t* ln_b, uint8_t* k_codes,
                   float* k_scale, int pos0, int n_tokens, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    k_write_kernel<<<n_tokens, kDim, 0, as_stream(stream)>>>(k, ln_w, ln_b, k_codes, k_scale, pos0, d.eps);
    finish("index_k_write", stream);
}

void index_topk(const IndexDims& d, const uint8_t* q8, const float* wq, const uint8_t* k_codes, const float* k_scale,
                int pos0, int n_tokens, float* logits, int ctx_max, int32_t* idx, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    const int ctx = pos0 + n_tokens;
    if (ctx_max < ctx) throw std::runtime_error("mistral5 index_topk: ctx_max is below pos0 + n_tokens");
    if (ctx > d.topk) {
        const int gx = (ctx + 63) / 64;
        if (n_tokens >= 8) {
            logits_mma_kernel<8><<<dim3(gx, (n_tokens + 7) / 8), 128, 0, as_stream(stream)>>>(
                q8, wq, k_codes, k_scale, pos0, n_tokens, logits, ctx_max);
        } else if (n_tokens >= 4) {
            logits_mma_kernel<4><<<dim3(gx, (n_tokens + 3) / 4), 128, 0, as_stream(stream)>>>(
                q8, wq, k_codes, k_scale, pos0, n_tokens, logits, ctx_max);
        } else if (n_tokens >= 2) {
            logits_mma_kernel<2><<<dim3(gx, (n_tokens + 1) / 2), 128, 0, as_stream(stream)>>>(
                q8, wq, k_codes, k_scale, pos0, n_tokens, logits, ctx_max);
        } else {
            logits_mma_kernel<1><<<dim3(gx, n_tokens), 128, 0, as_stream(stream)>>>(
                q8, wq, k_codes, k_scale, pos0, n_tokens, logits, ctx_max);
        }
        check_launch("index_topk logits");
    }
    select_kernel<<<n_tokens, 1024, 0, as_stream(stream)>>>(logits, ctx_max, pos0, d.topk, idx);
    finish("index_topk", stream);
}

}  // namespace basalt::models::mistral5
