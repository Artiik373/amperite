// Mistral 5's routed experts: not gated, MXFP4 weights (E2M1, low nibble first, one E8M0 scale per 32), activations bf16
// values in fp32. out = sum over the token's experts of weight * w2(act(w1 x)), 768 -> 4096 -> 768.
//
// The (token, slot) pairs are grouped by expert (experts_plan); a block takes up to kExpertGroupRows pairs of one expert and
// reads the expert's weights once on FP16 tensor cores (mma m16n8k16, exact E2M1->FP16 decode, fp32 accumulate). Each pair
// in a group accumulates independently across K units in fixed order, giving exact window invariance across any token count.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kMaxExperts = 1024;
constexpr int kPlanSmemPairs = 4096;

__device__ __forceinline__ float bf16r_hw(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_f16_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Decode 2 E2M1 nibbles packed in one byte (lo=even, hi=odd) into a half2 holding value / 2^14.
__device__ __forceinline__ uint32_t e2m1_byte_to_half2(uint32_t b) {
    const uint32_t p = (b & 0xFu) | ((b & 0xF0u) << 12);
    return ((p & 0x00070007u) << 9) | ((p & 0x00080008u) << 12);
}

__global__ void __launch_bounds__(512) plan_kernel(const int32_t* __restrict__ ids, int n_pairs, int n_expert,
                                                    ExpertGroup* __restrict__ groups, int32_t* __restrict__ n_groups) {
    __shared__ int cnt[kMaxExperts];
    __shared__ int goff[kMaxExperts];
    __shared__ int16_t s_ids[kPlanSmemPairs];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    const bool cached = n_pairs <= kPlanSmemPairs;
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int e = ids[p];
        if (cached) s_ids[p] = (int16_t) e;
        if ((unsigned) e < (unsigned) n_expert) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int e = 0; e < n_expert; ++e) {
            goff[e] = tot;
            tot += (cnt[e] + kExpertGroupRows - 1) / kExpertGroupRows;
        }
        *n_groups = tot;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const int ce = cnt[e];
        if (ce == 0) continue;
        int k = 0;
        for (int p = 0; p < n_pairs; ++p) {
            const int id = cached ? (int) s_ids[p] : ids[p];
            if (id != e) continue;
            ExpertGroup& g = groups[goff[e] + k / kExpertGroupRows];
            const int slot = k % kExpertGroupRows;
            if (slot == 0) {
                g.expert = e;
                g.n = min(kExpertGroupRows, ce - k);
            }
            g.pair[slot] = p;
            if (++k == ce) break;
        }
    }
}

// Unified FP16 tensor-core MXFP4 grouped kernel: pipelined ring of 4-unit (128-element) K chunks via cp.async.cg.
// kMaxN specializes shared activation staging (2 for decode windows <= 2, 8 for general/prefill) for higher SM occupancy.
template <bool kDown, int kWarps, int kMaxN, int kRing, int kMinBlocks>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks)
grouped_mma_kernel(const uint8_t* const* __restrict__ blobs, const ExpertGroup* __restrict__ groups,
                   const int32_t* __restrict__ n_groups, const float* __restrict__ x, const float* __restrict__ weights,
                   uint16_t* __restrict__ h_ws, float* __restrict__ y_ws, int top_k, int latent, int ffn, float clamp, int g0) {
    constexpr int kRows = kWarps * 16;
    constexpr int kThreads = kWarps * 32;
    constexpr int kUnitsStep = 4;            // 128 K elements per stage (64 bytes of nibbles, 4 bytes of scales per row)
    constexpr int kKStep = kUnitsStep * 32;  // 128
    constexpr int kXStride = kKStep + 8;     // 136 halfs

    const int g_idx = g0 + blockIdx.y;
    if (n_groups != nullptr && g_idx >= *n_groups) return;
    __shared__ ExpertGroup s_grp;
    if (threadIdx.x == 0) s_grp = groups[g_idx];
    __syncthreads();
    const int gn = s_grp.n;
    const uint8_t* blob = blobs[s_grp.expert];
    const int k_in = kDown ? ffn : latent;
    const int r_out = kDown ? latent : ffn;
    const int row0 = blockIdx.x * kRows;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;

    if (blob == nullptr) {
        for (int rl = tid; rl < kRows; rl += kThreads) {
            const int row = row0 + rl;
            if (row >= r_out) continue;
            for (int rr = 0; rr < gn; ++rr) {
                const int p = s_grp.pair[rr];
                if (kDown) y_ws[(size_t) p * latent + row] = 0.f;
                else h_ws[(size_t) p * ffn + row] = 0;
            }
        }
        return;
    }

    const uint8_t* qs1 = blob;
    const uint8_t* sc1 = qs1 + (size_t) ffn * (latent / 2);
    const uint8_t* qs2 = sc1 + (size_t) ffn * (latent / 32);
    const uint8_t* sc2 = qs2 + (size_t) latent * (ffn / 2);
    const uint8_t* qs = kDown ? qs2 : qs1;
    const uint8_t* sc = kDown ? sc2 : sc1;
    const int units = k_in / 32;
    const int n_stages = units / kUnitsStep;

    __shared__ __align__(16) uint8_t s_qs[kRing][kRows][64];
    __shared__ __align__(4) uint32_t s_sc[kRing][kRows];
    __shared__ __align__(16) uint16_t s_x[kRing][kMaxN][kXStride];

    auto issue_stage = [&](int st, int stage_idx) {
        const int u0 = stage_idx * kUnitsStep;
        // Each row has 64 bytes = four 16-byte chunks -> kRows * 4 chunks (2 per thread).
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * kThreads;
            const int r = idx >> 2;
            const int chunk = idx & 3;
            cp_async_cg_16(&s_qs[st][r][chunk * 16], qs + (size_t) (row0 + r) * (k_in / 2) + (size_t) (u0 + chunk) * 16);
        }
        cp_commit();
        // 4 bytes of scale per row in one coalesced 32-bit load.
        if (tid < kRows) {
            s_sc[st][tid] = __ldg(reinterpret_cast<const uint32_t*>(sc + (size_t) (row0 + tid) * units + u0));
        }
        // Load gn x 128 activations as FP16.
        const int c0 = u0 * 32;
        const int total_pairs = gn * (kKStep / 2);
        for (int idx = tid; idx < total_pairs; idx += kThreads) {
            const int rr = idx >> 6;
            const int c2 = idx & 63;
            const int p = s_grp.pair[rr];
            __half2 h2;
            if constexpr (kDown) {
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(h_ws + (size_t) p * ffn + c0 + c2 * 2);
                h2 = __floats2half2_rn(bits_f32(b2 << 16), bits_f32(b2 & 0xFFFF0000u));
            } else {
                const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) (p / top_k) * latent + c0 + c2 * 2);
                const float2 br = __bfloat1622float2(__floats2bfloat162_rn(xv.x, xv.y));
                h2 = __float22half2_rn(br);
            }
            *reinterpret_cast<uint32_t*>(&s_x[st][rr][c2 * 2]) = *reinterpret_cast<const uint32_t*>(&h2);
        }
    };

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    issue_stage(0, 0);
    if constexpr (kRing >= 3) {
        if (n_stages > 1) issue_stage(1, 1);
    }

    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;

    for (int s_idx = 0; s_idx < n_stages; ++s_idx) {
        const int st = s_idx % kRing;
        if constexpr (kRing >= 3) {
            if (s_idx + 2 < n_stages) {
                issue_stage((s_idx + 2) % kRing, s_idx + 2);
                cp_wait<2>();
            } else if (s_idx + 1 < n_stages) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        } else {
            if (s_idx + 1 < n_stages) {
                issue_stage((s_idx + 1) % kRing, s_idx + 1);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const uint32_t sc_word0 = s_sc[st][wr0];
        const uint32_t sc_word1 = s_sc[st][wr1];
#pragma unroll
        for (int uu = 0; uu < kUnitsStep; ++uu) {
            const uint8_t* q0 = &s_qs[st][wr0][uu * 16];
            const uint8_t* q1 = &s_qs[st][wr1][uu * 16];
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int half_k = 0; half_k < 2; ++half_k) {
                const int bo = half_k * 8;
                uint32_t a[4];
                a[0] = e2m1_byte_to_half2(q0[bo + tq]);
                a[1] = e2m1_byte_to_half2(q1[bo + tq]);
                a[2] = e2m1_byte_to_half2(q0[bo + 4 + tq]);
                a[3] = e2m1_byte_to_half2(q1[bo + 4 + tq]);
                uint32_t b0 = 0u, b1 = 0u;
                if (g < gn) {
                    const int xoff = uu * 32 + half_k * 16;
                    b0 = *reinterpret_cast<const uint32_t*>(&s_x[st][g][xoff + 2 * tq]);
                    b1 = *reinterpret_cast<const uint32_t*>(&s_x[st][g][xoff + 8 + 2 * tq]);
                }
                mma_f16_m16n8k16(d, a, b0, b1);
            }
            const float sv0 = e8m0_decode((uint8_t) ((sc_word0 >> (8 * uu)) & 0xFFu)) * 16384.f;
            const float sv1 = e8m0_decode((uint8_t) ((sc_word1 >> (8 * uu)) & 0xFFu)) * 16384.f;
            if ((uu & 1) == 0) {
                acc0[0] = fmaf(sv0, d[0], acc0[0]);
                acc0[1] = fmaf(sv0, d[1], acc0[1]);
                acc0[2] = fmaf(sv1, d[2], acc0[2]);
                acc0[3] = fmaf(sv1, d[3], acc0[3]);
            } else {
                acc1[0] = fmaf(sv0, d[0], acc1[0]);
                acc1[1] = fmaf(sv0, d[1], acc1[1]);
                acc1[2] = fmaf(sv1, d[2], acc1[2]);
                acc1[3] = fmaf(sv1, d[3], acc1[3]);
            }
        }
        __syncthreads();
    }
    const float acc[4] = {acc0[0] + acc1[0], acc0[1] + acc1[1], acc0[2] + acc1[2], acc0[3] + acc1[3]};

    // Epilogue: rows (row0 + wr0, row0 + wr1), group entries (2*tq, 2*tq + 1).
    const float inv_clamp = 1.0f / clamp;
    auto store_val = [&](int row, int rr, float v) {
        if (rr >= gn) return;
        const int p = s_grp.pair[rr];
        if constexpr (kDown) {
            y_ws[(size_t) p * latent + row] = bf16r_hw(v * weights[p]);
        } else {
            const float rb = bf16r_hw(v);
            uint16_t bits = 0;
            if (rb > 0.0f) {
                const float c = bf16r_hw(clamp * tanhf(rb * inv_clamp));
                const __nv_bfloat16 b = __float2bfloat16_rn(c * c);
                bits = *reinterpret_cast<const uint16_t*>(&b);
            }
            h_ws[(size_t) p * ffn + row] = bits;
        }
    };
    store_val(row0 + wr0, 2 * tq, acc[0]);
    store_val(row0 + wr0, 2 * tq + 1, acc[1]);
    store_val(row0 + wr1, 2 * tq, acc[2]);
    store_val(row0 + wr1, 2 * tq + 1, acc[3]);
}

__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ y_ws, float* __restrict__ out, int top_k,
                                                       int latent) {
    const int t = blockIdx.x;
    const int l4 = latent >> 2;
    float4* out4 = reinterpret_cast<float4*>(out + (size_t) t * latent);
    for (int i = threadIdx.x; i < l4; i += blockDim.x) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < top_k; ++j) {
            const float4 v = reinterpret_cast<const float4*>(y_ws + ((size_t) t * top_k + j) * latent)[i];
            s.x += v.x;
            s.y += v.y;
            s.z += v.z;
            s.w += v.w;
        }
        const float2 a = __bfloat1622float2(__floats2bfloat162_rn(s.x, s.y));
        const float2 b = __bfloat1622float2(__floats2bfloat162_rn(s.z, s.w));
        out4[i] = make_float4(a.x, a.y, b.x, b.y);
    }
}

__global__ void __launch_bounds__(256)
combine_hybrid_kernel(const float* __restrict__ y_ws, const uint8_t* __restrict__ gpu_mask,
                      const float* __restrict__ cpu_add, float* __restrict__ out, int top_k, int latent) {
    __shared__ uint8_t s_mask[16];
    const int t = blockIdx.x;
    if (gpu_mask && threadIdx.x < top_k) s_mask[threadIdx.x] = gpu_mask[(size_t) t * top_k + threadIdx.x];
    __syncthreads();
    const int l4 = latent >> 2;
    float4* out4 = reinterpret_cast<float4*>(out + (size_t) t * latent);
    const float4* c4 = cpu_add ? reinterpret_cast<const float4*>(cpu_add + (size_t) t * latent) : nullptr;
    for (int i = threadIdx.x; i < l4; i += blockDim.x) {
        float4 s = c4 ? c4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < top_k; ++j) {
            if (gpu_mask && s_mask[j] == 0) continue;
            const size_t pair = (size_t) t * top_k + j;
            const float4 v = reinterpret_cast<const float4*>(y_ws + pair * latent)[i];
            s.x += v.x;
            s.y += v.y;
            s.z += v.z;
            s.w += v.w;
        }
        const float2 a = __bfloat1622float2(__floats2bfloat162_rn(s.x, s.y));
        const float2 b = __bfloat1622float2(__floats2bfloat162_rn(s.z, s.w));
        out4[i] = make_float4(a.x, a.y, b.x, b.y);
    }
}

void check_dims(const ExpertDims& d) {
    if (d.latent % 256 != 0 || d.ffn % 256 != 0 || d.n_expert > kMaxExperts || d.latent > 4096 || d.ffn > 4096)
        throw std::runtime_error("mistral5 experts: widths must be multiples of 256 up to 4096 and at most 1024 experts");
}

}  // namespace

void experts_plan(const ExpertDims& d, const int32_t* ids, int n_tokens, ExpertGroup* groups, int32_t* n_groups, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    plan_kernel<<<1, 512, 0, as_stream(stream)>>>(ids, n_tokens * d.top_k, d.n_expert, groups, n_groups);
    finish("experts_plan", stream);
}

void experts_groups(const ExpertDims& d, const uint8_t* const* blobs, const ExpertGroup* groups, const int32_t* n_groups,
                    const float* x, const float* weights, int n_tokens, uint16_t* h_ws, float* y_ws, int first, int end,
                    void* stream) {
    check_dims(d);
    if (n_tokens <= 0 || first >= end) return;
    constexpr int kMaxGridY = 65535;
    const bool narrow = (n_tokens <= 2);
    for (int g0 = first; g0 < end; g0 += kMaxGridY) {
        const int ng = std::min(kMaxGridY, end - g0);
        if (narrow) {
            grouped_mma_kernel<false, 4, 2, 2, 6><<<dim3(d.ffn / 64, ng), 128, 0, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0);
        } else {
            grouped_mma_kernel<false, 4, kExpertGroupRows, 3, 4><<<dim3(d.ffn / 64, ng), 128, 0, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0);
        }
        check_launch("experts up");
    }
    for (int g0 = first; g0 < end; g0 += kMaxGridY) {
        const int ng = std::min(kMaxGridY, end - g0);
        if (narrow) {
            grouped_mma_kernel<true, 2, 2, 2, 6><<<dim3(d.latent / 32, ng), 64, 0, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0);
        } else {
            grouped_mma_kernel<true, 2, kExpertGroupRows, 3, 4><<<dim3(d.latent / 32, ng), 64, 0, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0);
        }
        check_launch("experts down");
    }
    finish("experts_groups", stream);
}

void experts_combine(const ExpertDims& d, const float* y_ws, float* out, int n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    combine_kernel<<<n_tokens, 256, 0, as_stream(stream)>>>(y_ws, out, d.top_k, d.latent);
    finish("experts_combine", stream);
}

void experts_combine_hybrid(const ExpertDims& d, const float* y_ws, const uint8_t* gpu_mask, const float* cpu_add,
                            float* out, int n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    combine_hybrid_kernel<<<n_tokens, 256, 0, as_stream(stream)>>>(y_ws, gpu_mask, cpu_add, out, d.top_k, d.latent);
    finish("experts_combine_hybrid", stream);
}

void experts_forward(const ExpertDims& d, const uint8_t* const* blobs, const ExpertGroup* groups, const int32_t* n_groups,
                     const float* x, const float* weights, int n_tokens, uint16_t* h_ws, float* y_ws, float* out,
                     void* stream) {
    experts_groups(d, blobs, groups, n_groups, x, weights, n_tokens, h_ws, y_ws, 0, n_tokens * d.top_k, stream);
    experts_combine(d, y_ws, out, n_tokens, stream);
}

}  // namespace basalt::models::mistral5
