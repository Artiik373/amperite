// Mistral 5's routed experts: not gated, MXFP4 weights (E2M1, low nibble first, one E8M0 scale per 32), activations bf16
// values in fp32. out = sum over the token's experts of weight * w2(act(w1 x)), 768 -> 4096 -> 768.
//
// The (token, slot) pairs are grouped by expert (experts_plan); a block takes up to kExpertGroupRows pairs of one expert and
// reads the expert's weights once for all of them. Rounding points: the w1 product to bf16, the clamped value to bf16, the
// square to bf16, the weighted w2 product of each pair to bf16, the slot sum to bf16.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_fp16.h>

#include <algorithm>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kRowsPerBlock = 32;
constexpr int kMaxExperts = 1024;

__global__ void __launch_bounds__(512) plan_kernel(const int32_t* __restrict__ ids, int n_pairs, int n_expert,
                                                    ExpertGroup* __restrict__ groups, int32_t* __restrict__ n_groups) {
    __shared__ int cnt[kMaxExperts];
    __shared__ int goff[kMaxExperts];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        int c = 0;
        for (int p = 0; p < n_pairs; ++p) c += ids[p] == e;
        cnt[e] = c;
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
        int k = 0;
        for (int p = 0; p < n_pairs; ++p) {
            if (ids[p] != e) continue;
            ExpertGroup& g = groups[goff[e] + k / kExpertGroupRows];
            const int slot = k % kExpertGroupRows;
            if (slot == 0) {
                g.expert = e;
                g.n = min(kExpertGroupRows, cnt[e] - k);
            }
            g.pair[slot] = p;
            ++k;
        }
    }
}

template <bool kDown>
__global__ void __launch_bounds__(256)
grouped_kernel(const uint8_t* const* __restrict__ blobs, const ExpertGroup* __restrict__ groups,
               const int32_t* __restrict__ n_groups, const float* __restrict__ x, const float* __restrict__ weights,
               uint16_t* __restrict__ h_ws, float* __restrict__ y_ws, int top_k, int latent, int ffn, float clamp, int g0) {
    extern __shared__ uint16_t xs[];  // [kExpertGroupRows][k_in] bf16
    const int g = g0 + blockIdx.y;
    if (g >= *n_groups) return;
    const ExpertGroup grp = groups[g];
    const uint8_t* blob = blobs[grp.expert];
    const int k_in = kDown ? ffn : latent;
    const int r_out = kDown ? latent : ffn;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (blob == nullptr) {  // an absent expert contributes nothing
        for (int rl = threadIdx.x; rl < kRowsPerBlock; rl += blockDim.x) {
            const int row = blockIdx.x * kRowsPerBlock + rl;
            if (row >= r_out) continue;
            for (int rr = 0; rr < grp.n; ++rr) {
                const int p = grp.pair[rr];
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

    // A lane owns one 32-weight unit (16 bytes and its scale) per step. All of the warp's rows are requested before any is used.
    const int units = k_in / 32;
    constexpr int kRowsPerWarp = kRowsPerBlock / 8;
    constexpr int kSteps = 4;   // units <= 128
    uint4 wq[kRowsPerWarp][kSteps];
    uint8_t ws[kRowsPerWarp][kSteps];
    const int row0 = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp;
#pragma unroll
    for (int rl = 0; rl < kRowsPerWarp; ++rl) {
        const uint4* q4 = reinterpret_cast<const uint4*>(qs + (size_t) (row0 + rl) * (k_in / 2));
        const uint8_t* s = sc + (size_t) (row0 + rl) * units;
#pragma unroll
        for (int j = 0; j < kSteps; ++j) {
            const int u = lane + 32 * j;
            if (u < units) {
                wq[rl][j] = __ldg(q4 + u);
                ws[rl][j] = __ldg(s + u);
            }
        }
    }
    // x is staged with the four 8-element words of every 32-element unit rotated by half the unit index, so the lanes that
    // read word i of consecutive units meet different banks
    for (int i = threadIdx.x; i < grp.n * k_in; i += blockDim.x) {
        const int rr = i / k_in, c = i % k_in, p = grp.pair[rr];
        const int unit = c >> 5, slot = (((c >> 3) & 3) + (unit >> 1)) & 3;
        xs[rr * k_in + unit * 32 + slot * 8 + (c & 7)] =
            kDown ? h_ws[(size_t) p * ffn + c] : (uint16_t) (f32_bits(bf16r(x[(size_t) (p / top_k) * latent + c])) >> 16);
    }
    __syncthreads();

#pragma unroll
    for (int rl = 0; rl < kRowsPerWarp; ++rl) {
        float acc[kExpertGroupRows];
#pragma unroll
        for (int rr = 0; rr < kExpertGroupRows; ++rr) acc[rr] = 0.f;
#pragma unroll
        for (int j = 0; j < kSteps; ++j) {
            const int u = lane + 32 * j;
            if (u >= units) continue;
            // E2M1 as a half: the three magnitude bits placed at bits 9..11 read as the value / 2^14, which the scale takes back
            const float sv = e8m0_decode(ws[rl][j]) * 16384.f;
            const uint32_t w[4] = {wq[rl][j].x, wq[rl][j].y, wq[rl][j].z, wq[rl][j].w};
            const int swz = (u >> 1) & 3;
#pragma unroll
            for (int rr = 0; rr < kExpertGroupRows; ++rr) {
                if (rr >= grp.n) break;
                float p = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xs + (size_t) rr * k_in + u * 32 + ((i + swz) & 3) * 8);
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const uint32_t t = w[i] >> (4 * jj);
                        const uint32_t hh = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hh));
                        const uint32_t xa = xw[jj >> 1], xb = xw[2 + (jj >> 1)];
                        p = fmaf(f.x, (jj & 1) ? bits_f32(xa & 0xFFFF0000u) : bits_f32(xa << 16), p);
                        p = fmaf(f.y, (jj & 1) ? bits_f32(xb & 0xFFFF0000u) : bits_f32(xb << 16), p);
                    }
                }
                acc[rr] = fmaf(sv, p, acc[rr]);
            }
        }
        const int row = row0 + rl;
#pragma unroll
        for (int rr = 0; rr < kExpertGroupRows; ++rr) {
            if (rr >= grp.n) break;
            const float v = warp_sum(acc[rr]);
            if (lane == 0) {
                const int p = grp.pair[rr];
                if (kDown) {
                    y_ws[(size_t) p * latent + row] = bf16r(v * weights[p]);
                } else {
                    float c = bf16r(clamp * tanhf(bf16r(v) / clamp));
                    c = fmaxf(c, 0.0f);
                    h_ws[(size_t) p * ffn + row] = (uint16_t) (f32_bits(bf16r(c * c)) >> 16);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ y_ws, float* __restrict__ out, int top_k,
                                                       int latent) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < latent; i += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < top_k; ++j) s += y_ws[((size_t) t * top_k + j) * latent + i];
        out[(size_t) t * latent + i] = bf16r(s);
    }
}

void check_dims(const ExpertDims& d) {
    if (d.latent % 256 != 0 || d.ffn % 256 != 0 || d.latent % kRowsPerBlock != 0 || d.ffn % kRowsPerBlock != 0 ||
        d.n_expert > kMaxExperts || d.latent > 4096 || d.ffn > 4096)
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
    // One expert appears once a token, so a group holds at most n_tokens pairs: size the staging for that.
    const size_t rows = (size_t) std::min(kExpertGroupRows, n_tokens);
    const size_t smem_up = rows * d.latent * sizeof(uint16_t);
    const size_t smem_down = rows * d.ffn * sizeof(uint16_t);
    cudaFuncSetAttribute(grouped_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_down);
    constexpr int kMaxGridY = 65535;
    for (int g0 = first; g0 < end; g0 += kMaxGridY) {
        const int ng = std::min(kMaxGridY, end - g0);
        grouped_kernel<false><<<dim3(d.ffn / kRowsPerBlock, ng), 256, smem_up, as_stream(stream)>>>(
            blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0);
        check_launch("experts up");
    }
    for (int g0 = first; g0 < end; g0 += kMaxGridY) {
        const int ng = std::min(kMaxGridY, end - g0);
        grouped_kernel<true><<<dim3(d.latent / kRowsPerBlock, ng), 256, smem_down, as_stream(stream)>>>(
            blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0);
        check_launch("experts down");
    }
    finish("experts_groups", stream);
}

void experts_combine(const ExpertDims& d, const float* y_ws, float* out, int n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    combine_kernel<<<n_tokens, 256, 0, as_stream(stream)>>>(y_ws, out, d.top_k, d.latent);
    finish("experts_combine", stream);
}

void experts_forward(const ExpertDims& d, const uint8_t* const* blobs, const ExpertGroup* groups, const int32_t* n_groups,
                     const float* x, const float* weights, int n_tokens, uint16_t* h_ws, float* y_ws, float* out,
                     void* stream) {
    experts_groups(d, blobs, groups, n_groups, x, weights, n_tokens, h_ws, y_ws, 0, n_tokens * d.top_k, stream);
    experts_combine(d, y_ws, out, n_tokens, stream);
}

}  // namespace basalt::models::mistral5
