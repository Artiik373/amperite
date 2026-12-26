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
// kMaxN specializes shared activation staging (2 for decode windows <= 2, 8 for general/prefill, 32 for wide groups);
// a block runs ceil(kMaxN / 8) column tiles of 8 pairs on the same weight fragments, each tile with the same operations
// in the same order as a lone 8-pair group.
// h is kept as fp16 (the bf16 value the reference rounds to, then fp16 as the product reads it) and read with cp.async;
// with kX16 so is the input, already fp16 (half_of_bf16r), else the fp32 input is rounded as it is staged.
__device__ __forceinline__ float tanh_approx_f32(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <bool kDown, int kWarps, int kMaxN, int kRing, int kMinBlocks, typename Group = ExpertGroup, bool kX16 = false,
          bool kY16 = false>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks)
grouped_mma_kernel(const uint8_t* const* __restrict__ blobs, const Group* __restrict__ groups,
                   const int32_t* __restrict__ n_groups, const void* __restrict__ xv, const float* __restrict__ weights,
                   uint16_t* __restrict__ h_ws, float* __restrict__ y_ws, int top_k, int latent, int ffn, float clamp, int g0,
                   int h_base) {
    constexpr int kRows = kWarps * 16;
    constexpr int kThreads = kWarps * 32;
    constexpr int kUnitsStep = 4;            // 128 K elements per stage (64 bytes of nibbles, 4 bytes of scales per row)
    constexpr int kKStep = kUnitsStep * 32;  // 128
    constexpr int kQsStride = 80;            // 64 bytes + 16 pad (16B aligned, bank-conflict free across 8 rows)
    constexpr int kXStride = kKStep + 8;     // 136 halfs
    constexpr int kNT = (kMaxN + 7) / 8;     // column tiles
    constexpr int kGroupRows = (int) (sizeof(Group::pair) / sizeof(int32_t));

    const int g_idx = g0 + blockIdx.y;
    if (n_groups != nullptr && g_idx >= *n_groups) return;
    // h row of group entry rr: the pair's own, or (h_base >= 0) the entry's place among the launch's groups
    auto h_row = [&](int rr, int p) { return h_base >= 0 ? (g_idx - h_base) * kGroupRows + rr : p; };
    __shared__ Group s_grp;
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
                if (kDown) {
                    if constexpr (kY16)
                        reinterpret_cast<uint16_t*>(y_ws)[(size_t) p * latent + row] =
                            __bfloat16_as_ushort(__float2bfloat16_rn(0.f));
                    else
                        y_ws[(size_t) p * latent + row] = 0.f;
                } else {
                    h_ws[(size_t) h_row(rr, p) * ffn + row] = 0;
                }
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

    __shared__ __align__(16) uint8_t s_qs[kRing][kRows][kQsStride];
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
        // gn x 128 fp16 activations: 16-byte copies where they are fp16 already
        const int c0 = u0 * 32;
        if constexpr (kDown || kX16) {
            for (int idx = tid; idx < gn * (kKStep / 8); idx += kThreads) {
                const int rr = idx >> 4, c8 = idx & 15;
                const int p = s_grp.pair[rr];
                const uint16_t* src = kDown ? h_ws + (size_t) h_row(rr, p) * ffn
                                            : static_cast<const uint16_t*>(xv) + (size_t) (p / top_k) * latent;
                cp_async_cg_16(&s_x[st][rr][c8 * 8], src + c0 + c8 * 8);
            }
        }
        cp_commit();
        // 4 bytes of scale per row in one coalesced 32-bit load.
        if (tid < kRows) {
            s_sc[st][tid] = __ldg(reinterpret_cast<const uint32_t*>(sc + (size_t) (row0 + tid) * units + u0));
        }
        if constexpr (!kDown && !kX16) {
            const float* x = static_cast<const float*>(xv);
            for (int idx = tid; idx < gn * (kKStep / 2); idx += kThreads) {
                const int rr = idx >> 6;
                const int c2 = idx & 63;
                const int p = s_grp.pair[rr];
                const float2 v = *reinterpret_cast<const float2*>(x + (size_t) (p / top_k) * latent + c0 + c2 * 2);
                const float2 br = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
                const __half2 h2 = __float22half2_rn(br);
                *reinterpret_cast<uint32_t*>(&s_x[st][rr][c2 * 2]) = *reinterpret_cast<const uint32_t*>(&h2);
            }
        }
    };

    float acc0[kNT][4] = {};
    float acc1[kNT][4] = {};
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
            float d[kNT][4] = {};
#pragma unroll
            for (int half_k = 0; half_k < 2; ++half_k) {
                const int bo = half_k * 8;
                uint32_t a[4];
                a[0] = e2m1_byte_to_half2(q0[bo + tq]);
                a[1] = e2m1_byte_to_half2(q1[bo + tq]);
                a[2] = e2m1_byte_to_half2(q0[bo + 4 + tq]);
                a[3] = e2m1_byte_to_half2(q1[bo + 4 + tq]);
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    if (t * 8 >= gn) break;
                    uint32_t b0 = 0u, b1 = 0u;
                    const int col = t * 8 + g;
                    if (col < gn) {
                        const int xoff = uu * 32 + half_k * 16;
                        b0 = *reinterpret_cast<const uint32_t*>(&s_x[st][col][xoff + 2 * tq]);
                        b1 = *reinterpret_cast<const uint32_t*>(&s_x[st][col][xoff + 8 + 2 * tq]);
                    }
                    mma_f16_m16n8k16(d[t], a, b0, b1);
                }
            }
            const float sv0 = e8m0_decode((uint8_t) ((sc_word0 >> (8 * uu)) & 0xFFu)) * 16384.f;
            const float sv1 = e8m0_decode((uint8_t) ((sc_word1 >> (8 * uu)) & 0xFFu)) * 16384.f;
#pragma unroll
            for (int t = 0; t < kNT; ++t) {
                float* acc = (uu & 1) == 0 ? acc0[t] : acc1[t];
                acc[0] = fmaf(sv0, d[t][0], acc[0]);
                acc[1] = fmaf(sv0, d[t][1], acc[1]);
                acc[2] = fmaf(sv1, d[t][2], acc[2]);
                acc[3] = fmaf(sv1, d[t][3], acc[3]);
            }
        }
        __syncthreads();
    }

    // Epilogue: rows (row0 + wr0, row0 + wr1), group entries (2*tq, 2*tq + 1).
    const float inv_clamp = 1.0f / clamp;
    auto relu2_bits = [&](float v) -> uint16_t {
        const float rb = bf16r_hw(v);
        if (rb <= 0.0f) return 0;
        const float c = bf16r_hw(clamp * tanh_approx_f32(rb * inv_clamp));
        return __half_as_ushort(__float2half_rn(bf16r_hw(c * c)));
    };
    if constexpr (!kDown && kMaxN == kExpertGroupRowsW) {
        // Reuse s_x memory to transpose the 32x64 output tile for coalesced 16-byte global stores along ffn.
        if (h_base >= 0) {
            constexpr int kEpiStride = kRows + 8;
            uint16_t* s_epi = &s_x[0][0][0];
            auto put_epi = [&](int rl, int rr, float v) {
                if (rr < gn) s_epi[rr * kEpiStride + rl] = relu2_bits(v);
            };
#pragma unroll
            for (int t = 0; t < kNT; ++t) {
                put_epi(wr0, t * 8 + 2 * tq, acc0[t][0] + acc1[t][0]);
                put_epi(wr0, t * 8 + 2 * tq + 1, acc0[t][1] + acc1[t][1]);
                put_epi(wr1, t * 8 + 2 * tq, acc0[t][2] + acc1[t][2]);
                put_epi(wr1, t * 8 + 2 * tq + 1, acc0[t][3] + acc1[t][3]);
            }
            __syncthreads();
            const int h_row0 = (g_idx - h_base) * kGroupRows;
            constexpr int kVecsPerRow = kRows / 8;  // 8 uint4 stores per 64 halfs
            for (int idx = tid; idx < gn * kVecsPerRow; idx += kThreads) {
                const int rr = idx / kVecsPerRow;
                const int c8 = (idx % kVecsPerRow) * 8;
                const uint4 vec = *reinterpret_cast<const uint4*>(&s_epi[rr * kEpiStride + c8]);
                *reinterpret_cast<uint4*>(h_ws + (size_t) (h_row0 + rr) * ffn + row0 + c8) = vec;
            }
            return;
        }
    }
    auto store_val = [&](int row, int rr, float v) {
        if (rr >= gn) return;
        const int p = s_grp.pair[rr];
        if constexpr (kDown) {
            const float rv = bf16r_hw(v * weights[p]);
            if constexpr (kY16)
                reinterpret_cast<uint16_t*>(y_ws)[(size_t) p * latent + row] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(rv));
            else
                y_ws[(size_t) p * latent + row] = rv;
        } else {
            h_ws[(size_t) h_row(rr, p) * ffn + row] = relu2_bits(v);
        }
    };
#pragma unroll
    for (int t = 0; t < kNT; ++t) {
        store_val(row0 + wr0, t * 8 + 2 * tq, acc0[t][0] + acc1[t][0]);
        store_val(row0 + wr0, t * 8 + 2 * tq + 1, acc0[t][1] + acc1[t][1]);
        store_val(row0 + wr1, t * 8 + 2 * tq, acc0[t][2] + acc1[t][2]);
        store_val(row0 + wr1, t * 8 + 2 * tq + 1, acc0[t][3] + acc1[t][3]);
    }
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint8_t ld_stream_u8(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (uint8_t) v;
}

// Shared-memory stride in half2s per 32-element MXFP4 unit (odd so all 32 lanes hit distinct banks).
constexpr int kUnitH2Stride = 17;

__device__ __forceinline__ uint16_t relu2_bits_dev(float v, float clamp, float inv_clamp) {
    const float rb = bf16r_hw(v);
    if (rb <= 0.0f) return 0;
    const float c = bf16r_hw(clamp * tanh_approx_f32(rb * inv_clamp));
    return __half_as_ushort(__float2half_rn(bf16r_hw(c * c)));
}

// Inline FP32-accumulating dot product for up to 2 pairs (narrow decode windows T <= 2).
__device__ __forceinline__ void dot_e2m1_u4_pair(uint4 qw, const __half2* __restrict__ x0,
                                                 const __half2* __restrict__ x1, bool two, float sv,
                                                 float& acc0, float& acc1) {
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};
    const float svs = sv * 16384.f;
    float a = 0.0f, b = 0.0f;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t w = words[wi];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t hbits = e2m1_byte_to_half2((w >> (bi * 8)) & 0xFFu);
            const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&hbits));
            const int idx = wi * 4 + bi;
            const float2 xf0 = __half22float2(x0[idx]);
            a = fmaf(wf.x, xf0.x, fmaf(wf.y, xf0.y, a));
            if (two) {
                const float2 xf1 = __half22float2(x1[idx]);
                b = fmaf(wf.x, xf1.x, fmaf(wf.y, xf1.y, b));
            }
        }
    }
    acc0 = fmaf(svs, a, acc0);
    if (two) acc1 = fmaf(svs, b, acc1);
}

// Low-register streaming MXFP4 GEMV for narrow decode windows (T <= 2): no weight smem, no inner barriers,
// zero g_off loop overhead, 2-deep global streaming prefetch.
template <bool kDown, int kWarps, int kLanesPerRow, int kSteps, int kMinBlocks>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks)
mx4_gemv_narrow_kernel(const uint8_t* const* __restrict__ blobs, const ExpertGroup* __restrict__ groups,
                       const int32_t* __restrict__ n_groups, const float* __restrict__ x,
                       const float* __restrict__ weights, uint16_t* __restrict__ h_ws, float* __restrict__ y_ws,
                       int top_k, int latent, int ffn, float clamp, int g0, int h_base) {
    constexpr int kThreads = kWarps * 32;
    constexpr int kRowsPerWarp = 32 / kLanesPerRow;
    constexpr int kRows = kWarps * kRowsPerWarp;

    extern __shared__ __align__(16) __half2 s_x[];  // [2][units * kUnitH2Stride]

    const int g_idx = g0 + blockIdx.y;
    if (n_groups != nullptr && g_idx >= *n_groups) return;
    __shared__ ExpertGroup s_grp;
    if (threadIdx.x == 0) s_grp = groups[g_idx];
    __syncthreads();

    const int gn = s_grp.n;
    const uint8_t* blob = blobs[s_grp.expert];
    const int k_in = kDown ? ffn : latent;
    const int r_out = kDown ? latent : ffn;
    const int units = k_in >> 5;
    const int x_tok_stride = units * kUnitH2Stride;
    const int row0 = blockIdx.x * kRows;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row_in_warp = lane / kLanesPerRow;
    const int sub_lane = lane & (kLanesPerRow - 1);
    const int row = row0 + warp * kRowsPerWarp + row_in_warp;

    auto h_row = [&](int rr, int p) { return h_base >= 0 ? (g_idx - h_base) * kExpertGroupRows + rr : p; };

    if (blob == nullptr) {
        if (row < r_out && sub_lane == 0) {
            for (int rr = 0; rr < gn; ++rr) {
                const int p = s_grp.pair[rr];
                if constexpr (kDown) y_ws[(size_t) p * latent + row] = 0.f;
                else h_ws[(size_t) h_row(rr, p) * ffn + row] = 0;
            }
        }
        return;
    }

    const uint8_t* qs1 = blob;
    const uint8_t* sc1 = qs1 + (size_t) ffn * (latent / 2);
    const uint8_t* qs2 = sc1 + (size_t) ffn * (latent / 32);
    const uint8_t* sc2 = qs2 + (size_t) latent * (ffn / 2);
    const uint8_t* qs = (kDown ? qs2 : qs1) + (size_t) row * (k_in / 2);
    const uint8_t* sc = (kDown ? sc2 : sc1) + (size_t) row * units;
    const float inv_clamp = 1.0f / clamp;

    if constexpr (kDown) {
        const int vecs = k_in >> 3;
        for (int idx = tid; idx < gn * vecs; idx += kThreads) {
            const int ri = idx / vecs, v = idx - ri * vecs;
            const int u = v >> 2, c = v & 3, p = s_grp.pair[ri];
            const uint4 val = __ldg(reinterpret_cast<const uint4*>(h_ws + (size_t) h_row(ri, p) * ffn) + v);
            __half2* dst = s_x + ri * x_tok_stride + u * kUnitH2Stride + c * 4;
            dst[0] = *reinterpret_cast<const __half2*>(&val.x);
            dst[1] = *reinterpret_cast<const __half2*>(&val.y);
            dst[2] = *reinterpret_cast<const __half2*>(&val.z);
            dst[3] = *reinterpret_cast<const __half2*>(&val.w);
        }
    } else {
        const int pairs = k_in >> 1;
        for (int idx = tid; idx < gn * pairs; idx += kThreads) {
            const int ri = idx / pairs, c2 = idx - ri * pairs;
            const int u = c2 >> 4, c = c2 & 15, p = s_grp.pair[ri];
            const float2 v = __ldg(reinterpret_cast<const float2*>(x + (size_t) (p / top_k) * latent) + c2);
            const float2 br = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
            s_x[ri * x_tok_stride + u * kUnitH2Stride + c] = __float22half2_rn(br);
        }
    }
    __syncthreads();
    if (row >= r_out) return;
    const bool two = (gn > 1);
    uint4 qw_cur = ld_stream_u4(qs + sub_lane * 16);
    uint8_t sb_cur = ld_stream_u8(sc + sub_lane);
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
        uint4 qw_nxt;
        uint8_t sb_nxt;
        if (s + 1 < kSteps) {
            const int un = sub_lane + (s + 1) * kLanesPerRow;
            qw_nxt = ld_stream_u4(qs + un * 16);
            sb_nxt = ld_stream_u8(sc + un);
        }
        const int u = sub_lane + s * kLanesPerRow;
        const __half2* x0 = s_x + u * kUnitH2Stride;
        dot_e2m1_u4_pair(qw_cur, x0, x0 + x_tok_stride, two, e8m0_decode(sb_cur), acc0, acc1);
        qw_cur = qw_nxt;
        sb_cur = sb_nxt;
    }
#pragma unroll
    for (int off = kLanesPerRow >> 1; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        if (two) acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
    }
    if (sub_lane == 0) {
        const int p0 = s_grp.pair[0];
        if constexpr (kDown) y_ws[(size_t) p0 * latent + row] = bf16r_hw(acc0 * weights[p0]);
        else h_ws[(size_t) h_row(0, p0) * ffn + row] = relu2_bits_dev(acc0, clamp, inv_clamp);
        if (two) {
            const int p1 = s_grp.pair[1];
            if constexpr (kDown) y_ws[(size_t) p1 * latent + row] = bf16r_hw(acc1 * weights[p1]);
            else h_ws[(size_t) h_row(1, p1) * ffn + row] = relu2_bits_dev(acc1, clamp, inv_clamp);
        }
    }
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

__global__ void __launch_bounds__(256) combine_bf16_kernel(const uint16_t* __restrict__ y16, float* __restrict__ out,
                                                           int top_k, int latent) {
    const int t = blockIdx.x;
    const int l4 = latent >> 2;
    float4* out4 = reinterpret_cast<float4*>(out + (size_t) t * latent);
    for (int i = threadIdx.x; i < l4; i += blockDim.x) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < top_k; ++j) {
            const uint2 vv = *reinterpret_cast<const uint2*>(y16 + ((size_t) t * top_k + j) * latent + i * 4);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
            s.x += a.x;
            s.y += a.y;
            s.z += b.x;
            s.w += b.y;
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

__global__ void __launch_bounds__(256)
combine_hybrid_bf16_kernel(const uint16_t* __restrict__ y16, const uint8_t* __restrict__ gpu_mask,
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
            const uint2 vv = *reinterpret_cast<const uint2*>(y16 + pair * latent + i * 4);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
            s.x += a.x;
            s.y += a.y;
            s.z += b.x;
            s.w += b.y;
        }
        const float2 a = __bfloat1622float2(__floats2bfloat162_rn(s.x, s.y));
        const float2 b = __bfloat1622float2(__floats2bfloat162_rn(s.z, s.w));
        out4[i] = make_float4(a.x, a.y, b.x, b.y);
    }
}

__global__ void __launch_bounds__(256)
combine_hybrid_bf16_map_kernel(const uint16_t* __restrict__ y16, const uint8_t* __restrict__ gpu_mask,
                               const float* __restrict__ cpu_compact, const int32_t* __restrict__ cpu_row,
                               float* __restrict__ out, int top_k, int latent) {
    __shared__ uint8_t s_mask[16];
    __shared__ int s_cpu;
    const int t = blockIdx.x;
    if (gpu_mask && threadIdx.x < top_k) s_mask[threadIdx.x] = gpu_mask[(size_t) t * top_k + threadIdx.x];
    if (threadIdx.x == 0) s_cpu = cpu_row ? cpu_row[t] : -1;
    __syncthreads();
    const int ci = s_cpu;
    const int l4 = latent >> 2;
    float4* out4 = reinterpret_cast<float4*>(out + (size_t) t * latent);
    const float4* c4 = (ci >= 0 && cpu_compact) ? reinterpret_cast<const float4*>(cpu_compact + (size_t) ci * latent) : nullptr;
    for (int i = threadIdx.x; i < l4; i += blockDim.x) {
        float4 s = c4 ? c4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < top_k; ++j) {
            if (gpu_mask && s_mask[j] == 0) continue;
            const size_t pair = (size_t) t * top_k + j;
            const uint2 vv = *reinterpret_cast<const uint2*>(y16 + pair * latent + i * 4);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
            s.x += a.x;
            s.y += a.y;
            s.z += b.x;
            s.w += b.y;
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
                    void* stream, bool h_by_group) {
    check_dims(d);
    if (n_tokens <= 0 || first >= end) return;
    constexpr int kMaxGridY = 65535;
    const bool narrow = (n_tokens <= 2);
    const bool gemv_ok = narrow && d.latent == 768 && d.ffn == 4096;
    const int h_base = h_by_group ? first : -1;
    for (int g0 = first; g0 < end; g0 += kMaxGridY) {
        const int ng = std::min(kMaxGridY, end - g0);
        if (gemv_ok) {
            const size_t smem_x = (size_t) 2 * (d.latent / 32) * kUnitH2Stride * sizeof(__half2);
            mx4_gemv_narrow_kernel<false, 8, 8, 3, 4><<<dim3(d.ffn / 32, ng), 256, smem_x, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0, h_base);
        } else if (narrow) {
            grouped_mma_kernel<false, 4, 2, 2, 6><<<dim3(d.ffn / 64, ng), 128, 0, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0, h_base);
        } else {
            grouped_mma_kernel<false, 4, kExpertGroupRows, 2, 4><<<dim3(d.ffn / 64, ng), 128, 0, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0, h_base);
        }
        check_launch("experts up");
    }
    for (int g0 = first; g0 < end; g0 += kMaxGridY) {
        const int ng = std::min(kMaxGridY, end - g0);
        if (gemv_ok) {
            const size_t smem_x = (size_t) 2 * (d.ffn / 32) * kUnitH2Stride * sizeof(__half2);
            mx4_gemv_narrow_kernel<true, 8, 32, 4, 4><<<dim3(d.latent / 8, ng), 256, smem_x, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0, h_base);
        } else if (narrow) {
            grouped_mma_kernel<true, 2, 2, 2, 6><<<dim3(d.latent / 32, ng), 64, 0, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0, h_base);
        } else {
            grouped_mma_kernel<true, 4, kExpertGroupRows, 2, 4><<<dim3(d.latent / 64, ng), 128, 0, as_stream(stream)>>>(
                blobs, groups, n_groups, x, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0, h_base);
        }
        check_launch("experts down");
    }
    finish("experts_groups", stream);
}

__global__ void half_of_bf16r_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = __half_as_ushort(__float2half_rn(bf16r_hw(x[i])));
}

void half_of_bf16r(const float* x, uint16_t* out, int64_t n, void* stream) {
    if (n <= 0) return;
    half_of_bf16r_kernel<<<(unsigned) std::min<int64_t>((n + 255) / 256, 4096), 256, 0, as_stream(stream)>>>(x, out, n);
    finish("half_of_bf16r", stream);
}

void experts_groups_wide(const ExpertDims& d, const uint8_t* const* blobs, const ExpertGroupW* groups, const uint16_t* x16,
                         const float* weights, uint16_t* h_ws, float* y_ws, int first, int end, void* stream) {
    check_dims(d);
    constexpr int kMaxGridY = 65535;
    for (int g0 = first; g0 < end; g0 += kMaxGridY) {
        const int ng = std::min(kMaxGridY, end - g0);
        grouped_mma_kernel<false, 8, kExpertGroupRowsW, 2, 2, ExpertGroupW, true, true><<<dim3(d.ffn / 128, ng), 256, 0, as_stream(stream)>>>(
            blobs, groups, nullptr, x16, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0, first);
        check_launch("experts wide up");
    }
    for (int g0 = first; g0 < end; g0 += kMaxGridY) {
        const int ng = std::min(kMaxGridY, end - g0);
        grouped_mma_kernel<true, 4, kExpertGroupRowsW, 2, 3, ExpertGroupW, true, true><<<dim3(d.latent / 64, ng), 128, 0, as_stream(stream)>>>(
            blobs, groups, nullptr, x16, weights, h_ws, y_ws, d.top_k, d.latent, d.ffn, d.clamp, g0, first);
        check_launch("experts wide down");
    }
    finish("experts_groups_wide", stream);
}

__global__ void __launch_bounds__(256) weight_bf16_kernel(float* __restrict__ y_ws, const float* __restrict__ weights,
                                                           const uint8_t* __restrict__ gpu_mask, int latent, int n_pairs) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    if (gpu_mask && gpu_mask[p] == 0) return;
    const float w = weights[p];
    float* row = y_ws + (size_t) p * latent;
    for (int i = threadIdx.x; i < latent; i += blockDim.x) row[i] = bf16r_hw(row[i] * w);
}

void experts_weight_bf16(const ExpertDims& d, float* y_ws, const float* weights, const uint8_t* gpu_mask, int n_pairs,
                         void* stream) {
    if (n_pairs <= 0) return;
    weight_bf16_kernel<<<n_pairs, 256, 0, as_stream(stream)>>>(y_ws, weights, gpu_mask, d.latent, n_pairs);
    finish("experts_weight_bf16", stream);
}

__global__ void __launch_bounds__(256)
weight_bf16_scatter_kernel(const float* __restrict__ y_ws, const float* __restrict__ weights,
                           const int32_t* __restrict__ pairs, uint16_t* __restrict__ y16, int latent, int n_entries) {
    const int e = blockIdx.x;
    if (e >= n_entries) return;
    const int p = pairs[e];
    const float w = weights[(size_t) p];
    const float* src = y_ws + (size_t) e * latent;
    uint16_t* dst = y16 + (size_t) p * latent;
    for (int i = threadIdx.x; i < latent; i += blockDim.x)
        dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i] * w));
}

void experts_weight_bf16_scatter(const ExpertDims& d, const float* y_ws, const float* weights, const int32_t* pairs,
                                 uint16_t* y16, int n_entries, void* stream) {
    if (n_entries <= 0) return;
    weight_bf16_scatter_kernel<<<n_entries, 256, 0, as_stream(stream)>>>(y_ws, weights, pairs, y16, d.latent, n_entries);
    finish("experts_weight_bf16_scatter", stream);
}

void experts_combine(const ExpertDims& d, const float* y_ws, float* out, int n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    combine_kernel<<<n_tokens, 256, 0, as_stream(stream)>>>(y_ws, out, d.top_k, d.latent);
    finish("experts_combine", stream);
}

void experts_combine_bf16(const ExpertDims& d, const uint16_t* y16, float* out, int n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    combine_bf16_kernel<<<n_tokens, 256, 0, as_stream(stream)>>>(y16, out, d.top_k, d.latent);
    finish("experts_combine_bf16", stream);
}

void experts_combine_hybrid_bf16(const ExpertDims& d, const uint16_t* y16, const uint8_t* gpu_mask, const float* cpu_add,
                                 float* out, int n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    combine_hybrid_bf16_kernel<<<n_tokens, 256, 0, as_stream(stream)>>>(y16, gpu_mask, cpu_add, out, d.top_k, d.latent);
    finish("experts_combine_hybrid_bf16", stream);
}

void experts_combine_hybrid_bf16_map(const ExpertDims& d, const uint16_t* y16, const uint8_t* gpu_mask,
                                     const float* cpu_compact, const int32_t* cpu_row, float* out, int n_tokens,
                                     void* stream) {
    if (n_tokens <= 0) return;
    combine_hybrid_bf16_map_kernel<<<n_tokens, 256, 0, as_stream(stream)>>>(y16, gpu_mask, cpu_compact, cpu_row, out,
                                                                         d.top_k, d.latent);
    finish("experts_combine_hybrid_bf16_map", stream);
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
