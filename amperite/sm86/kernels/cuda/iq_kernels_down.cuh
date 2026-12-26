// src/kernels/cuda/iq_kernels_down.cuh - the SwiGLU entries kernel and the native down kernels of iq_kernels.cu
// (single entry, the entries a group at a time, and the eight-lane sub-warp rows).
#pragma once

#include "iq_kernels_multi.cuh"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>

namespace basalt::kernels {
namespace {

__global__ void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + __expf(-g))) * up[i];
}

template<int TD>
__global__ void __launch_bounds__(256) native_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (down_k(TD, L.n_ff) / Fmt<TD>::qk), hb = (int) (down_k(TD, L.n_ff) / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // as native_gu_kernel
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] float sc = 1.0f;
        if constexpr (TD == 40) sc = nvfp4_tail((const void*) grp_ptr[g], L)[2];
        for (int e = e0; e < e1; ++e) {
            float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if constexpr (TD == 40) s *= sc;
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    }
}

// native_down_kernel with the entries taken GRP_NC at a time.  DEP: launched as a programmatic dependent - the
// block's first group's weight rows are prefetched into L2 before the wait (and, for IQ4_NL, loaded into registers).
template<int TD, bool DEP = false, int KC = 0>
__global__ void __launch_bounds__(256) native_down_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups,
                                                                const int32_t* __restrict__ ent_dst,
                                                                const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    constexpr bool PRE = DEP && TD == 20;
    // PRE: this thread's weight words for the block's first group are loaded before the wait (the weights do not
    // depend on the previous kernel), so the first entry batch starts with them in registers
    typename Split<TD>::W pre[5];
    bool pre_ok = false;
    if constexpr (DEP && PRE && TD == 20) {
        if (L.n_ff == 640) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3), t = threadIdx.x & 7;
            if (r < L.n_embd) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[blockIdx.y] + L.down_off + (size_t) r * L.d_row;
                using F = Fmt<TD>;
                constexpr int ks[5] = { 0, 32, 16, 8, 24 };
#pragma unroll
                for (int i = 0; i < 5; ++i) {
                    const int k = t + ks[i];
                    pre[i] = Split<TD>::load(wr, k / F::ipb, F::step * (k % F::ipb));
                }
                pre_ok = true;
            }
        }
    }
    if constexpr (DEP) {
        const int rows = L.n_ff == 640 ? (kDown40<TD> ? 32 : TD == 42 ? 16 : 8)
                                       : (L.n_ff == 768 && TD == 40 ? 16 : 8);
        const int r0 = blockIdx.x * rows, nr = min(rows, (int) L.n_embd - r0);
        const uint8_t* p = (const uint8_t*) grp_ptr[blockIdx.y] + L.down_off + (size_t) r0 * L.d_row;
        for (int o = threadIdx.x * 128; o < nr * (int) L.d_row; o += 256 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
        pdl_wait();
        pdl_launch_dependents();   // the tail wait may start polling the tiers once every block is past its wait
    }
    __shared__ uint32_t s_hq_buf[GRP_NC * 24 * 9];
    const int nb = (int) (down_k(TD, L.n_ff) / Fmt<TD>::qk), hb = (int) (down_k(TD, L.n_ff) / 32);
    if constexpr (kDown40<TD>) {   // K = 40 calls per row either way: 8 lanes a row
        if (hb == 20) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const bool use_pre = PRE && pre_ok && g == blockIdx.y && e == e0;
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    __syncthreads();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    __syncthreads();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, 1, true, true>(wr, s_hq, off1, 1, t, s1, pre);
                                else row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            } else row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            tail_scale<TD>(s1, sc);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, 2, true, true>(wr, s_hq, off2, 2, t, s2, pre);
                                else row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            } else row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            tail_scale<TD>(s2, sc);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                        } else {
                            int off[GRP_NC];
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                            float s[GRP_NC];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, GRP_NC, false, true>(wr, s_hq, off, n, t, s, pre);
                                else row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                            } else row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                            tail_scale<TD>(s, sc);
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                        }
                    }
                }
            }
            return;
        }
        if constexpr (TD == 40) {
            if (hb == 24) {
                const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
                const int t = threadIdx.x & 15;
                const bool valid_r = (r < L.n_embd);
                const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
                const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
                for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                    const int e0 = grp_start[g], e1 = grp_start[g + 1];
                    const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
                    for (int e = e0; e < e1; e += GRP_NC) {
                        const int n = min(GRP_NC, e1 - e);
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 24);
                        const int words = n * (24 * 9);
                        __syncthreads();
                        for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                        __syncthreads();
                        if (valid_r) {
                            if (n == 1) {
                                const int off1[1] = { 0 };
                                float s1[1];
                                row_dot_48_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                                tail_scale<TD>(s1, sc);
                                if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                            } else if (n == 2) {
                                const int off2[2] = { 0, 24 };
                                float s2[2];
                                row_dot_48_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                                tail_scale<TD>(s2, sc);
                                if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                            } else {
                                int off[GRP_NC];
#pragma unroll
                                for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 24;
                                float s[GRP_NC];
                                row_dot_48_sub16<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                                tail_scale<TD>(s, sc);
#pragma unroll
                                for (int c = 0; c < GRP_NC; ++c)
                                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                            }
                        }
                    }
                }
                return;
            }
        }
    } else if constexpr (TD == 42) {
        if (hb == 20) {
            const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
            const int t = threadIdx.x & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    __syncthreads();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    __syncthreads();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                        } else {
                            int off[GRP_NC];
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                            float s[GRP_NC];
                            row_dot_20_sub16<TD, GRP_NC>(wr, s_hq, off, n, t, s);
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                        }
                    }
                }
            }
            return;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
        if (hb == 20) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                const int words = n * (20 * 9);
                __syncthreads();
                for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                __syncthreads();
                if (valid_r) {
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_multi<TD, 1, true>(wr, s_hq, off1, 1, nb, lane, s1);
                        tail_scale<TD>(s1, sc);
                        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                    } else if (n == 2) {
                        const int off2[2] = { 0, 20 };
                        float s2[2];
                        row_dot_multi<TD, 2, true>(wr, s_hq, off2, 2, nb, lane, s2);
                        tail_scale<TD>(s2, sc);
                        if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane];
                    } else {
                        int off[GRP_NC];
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                        float s[GRP_NC];
                        row_dot_multi<TD, GRP_NC>(wr, s_hq, off, n, nb, lane, s);
                        tail_scale<TD>(s, sc);
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c)
                            if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                    }
                }
            }
        } else if (valid_r) {
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                if (n == 1) {
                    const int off1[1] = { e * hb };
                    float s1[1];
                    row_dot_multi<TD, 1, true, false, KC>(wr, hq, off1, 1, nb, lane, s1);
                    tail_scale<TD>(s1, sc);
                    if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                } else if (n == 2) {
                    const int off2[2] = { e * hb, (e + 1) * hb };
                    float s2[2];
                    row_dot_multi<TD, 2, true, false, KC>(wr, hq, off2, 2, nb, lane, s2);
                    tail_scale<TD>(s2, sc);
                    if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane];
                } else {
                    int off[GRP_NC];
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                    float s[GRP_NC];
                    row_dot_multi<TD, GRP_NC, false, false, KC>(wr, hq, off, n, nb, lane, s);
                    tail_scale<TD>(s, sc);
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                }
            }
        }
    }
}

// 8-lane sub-warp row dot for any K = nb * ipb calls: lane t of the eight stands for the warp lanes t, t + 8, t + 16
// and t + 24 of row_dot_multi, each one's calls lane-strided by 32 and summed in the same order, then warp_sum's tree:
// the xor-16 and xor-8 steps inside the lane, the last three across the eight.  The same bits as row_dot_multi with
// every lane busy (a K of 72, n_ff 2304, leaves 24 of 32 lanes idle in row_dot_multi's third pass).
// KC > 0: K == KC at compile time (unrolled, as row_dot_multi's KC).
template<int TY, int NC, bool EXACT_N = false, int KC = 0>
__device__ __forceinline__ void row_dot_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                             int K, int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    float a[4][NC];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < NC; ++c) a[i][c] = 0.0f;
        const auto call = [&](int k) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) a[i][c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        };
        if constexpr (KC > 0) {
#pragma unroll
            for (int k = t + 8 * i; k < KC; k += 32) call(k);
        } else {
            for (int k = t + 8 * i; k < K; k += 32) call(k);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(a[0][c], a[2][c]), __fadd_rn(a[1][c], a[3][c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// Staged q8_1 blocks for the IQ sub-warp kernels: a block is stored as [8 activation words][d float][3 pad words]
// (48 bytes, 16-byte aligned) so a column's activation is two 128-bit shared loads and a float scale.
constexpr int kStageBlockBytes = 48;
__device__ __forceinline__ void stage_q81_row(const block_q8_1* __restrict__ src, uint8_t* __restrict__ dst,
                                              int nblocks) {
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    const int nwords = nblocks * 9;
    for (int i = threadIdx.x; i < nwords; i += (int) blockDim.x) {
        const uint32_t v = s[i];
        const int blk = i / 9, w = i - blk * 9;
        uint8_t* d = dst + (size_t) blk * kStageBlockBytes;
        if (w == 0)
            *reinterpret_cast<float*>(d + 32) = __half2float(__ushort_as_half((unsigned short) (v & 0xFFFFu)));
        else
            reinterpret_cast<uint32_t*>(d)[w - 1] = v;
    }
}
template<typename S>
__device__ __forceinline__ float apply_staged(const typename S::W& w, const uint8_t* p) {
    return S::apply_u8(w, load_act8(p));
}

// The row dot of row_dot_sub8 with the row's activations staged (XB blocks per entry, 48 bytes each) in shared
// memory by the block.  The same calls, weight decode, activation values and sum order, so the same bits.
template<int TY, int NC, bool EXACT_N = false, int KC = 0, int XB = 24, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_sub8_staged(const uint8_t* row, const uint8_t* sx, int n, int t,
                                                    float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    float a[4][NC];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < NC; ++c) a[i][c] = 0.0f;
        const auto call = [&](int k) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n)
                    a[i][c] += apply_staged<S>(w, sx + ((size_t) c * XB + k) * kStageBlockBytes);
        };
        if constexpr (KC > 0) {
#pragma unroll
            for (int k = t + 8 * i; k < KC; k += 32) call(k);
        } else {
            static_assert(KC > 0, "the staged row dot takes a call count");
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(a[0][c], a[2][c]), __fadd_rn(a[1][c], a[3][c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// Down row over K == 128 calls in four tiles of 32 staged blocks (six entries at most, 32 * 48 bytes each): the tile
// loop keeps the accumulators' addition order row_dot_sub8's while the shared buffer stays small enough for occupancy.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_sub8_staged_tile(const uint8_t* row, const block_q8_1* hq, int e, int hb,
                                                         uint8_t* sx, int n, int t, float (&s)[NC],
                                                         const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    constexpr int kTileBlocks = 32, kBufBytes = NC * kTileBlocks * kStageBlockBytes;
    const int tid = threadIdx.x;
    const int b0 = tid / 9, w0 = tid - b0 * 9;
    const int i1 = tid + 256;
    const int b1 = i1 / 9, w1 = i1 - b1 * 9;
    const uint32_t* hq32 = reinterpret_cast<const uint32_t*>(hq);
    float a[4][NC];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) a[i][c] = 0.0f;
#pragma unroll 1
    for (int m = 0; m < 4; ++m) {
        uint8_t* sb = sx + (m & 1) * kBufBytes;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const uint32_t* src = hq32 + ((size_t) (e + c) * hb + (size_t) m * kTileBlocks) * 9;
                const uint32_t v0 = src[tid];
                uint8_t* d0 = sb + ((size_t) c * kTileBlocks + b0) * kStageBlockBytes;
                if (w0 == 0)
                    *reinterpret_cast<float*>(d0 + 32) =
                        __half2float(__ushort_as_half((unsigned short) (v0 & 0xFFFFu)));
                else
                    reinterpret_cast<uint32_t*>(d0)[w0 - 1] = v0;
                if (tid < 32) {
                    const uint32_t v1 = src[i1];
                    uint8_t* d1 = sb + ((size_t) c * kTileBlocks + b1) * kStageBlockBytes;
                    if (w1 == 0)
                        *reinterpret_cast<float*>(d1 + 32) =
                            __half2float(__ushort_as_half((unsigned short) (v1 & 0xFFFFu)));
                    else
                        reinterpret_cast<uint32_t*>(d1)[w1 - 1] = v1;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = m * kTileBlocks + t + 8 * i;
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n)
                    a[i][c] += apply_staged<S>(w, sb + ((size_t) c * kTileBlocks + t + 8 * i) * kStageBlockBytes);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(a[0][c], a[2][c]), __fadd_rn(a[1][c], a[3][c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// native_down_multi_kernel's generic path with four rows a warp (32 a block) through row_dot_sub8, for a down row of
// kDownSub8Calls calls (n_ff 2304 of 256-value blocks) or of KC calls: the same bits.  DEP: launched as a programmatic
// dependent, the block's first group's rows are prefetched into L2 before the wait.  KC > 0: the row is KC calls,
// unrolled (NVFP4: 72 at n_ff 1152, 32 at n_ff 512; Q8_0 / MXFP8: 144 at n_ff 1152; IQ: 128 at n_ff 4096, staged).
constexpr int kDownSub8Calls = 72;
constexpr int kDownSub8Rows = 32;
template<int TD, bool DEP = false, int KC = TD == 40 ? kDownSub8Calls : (TD == 8 || TD == 46) ? 144 : 0,
         bool WIDE = false>
__global__ void __launch_bounds__(256) native_down_sub8_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                               float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    if constexpr (DEP) {
        const int r0 = blockIdx.x * kDownSub8Rows, nr = min(kDownSub8Rows, (int) L.n_embd - r0);
        const uint8_t* p = (const uint8_t*) grp_ptr[blockIdx.y] + L.down_off + (size_t) r0 * L.d_row;
        for (int o = threadIdx.x * 128; o < nr * (int) L.d_row; o += 256 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
        pdl_wait();
        pdl_launch_dependents();
    }
    const int r_raw = blockIdx.x * kDownSub8Rows + (threadIdx.x >> 3), t = threadIdx.x & 7;
    if constexpr (kDownSub8Iq<TD> && KC == 128) {
        constexpr int NC = WIDE ? 8 : GRP_NC;
        __shared__ alignas(16) uint8_t s_x[2 * NC * 32 * kStageBlockBytes];
        constexpr bool kStageGrid = kStageIqGrid<TD>;
        __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TD, kStageGrid>::value];
        const uint32_t* s_grid = stage_iq_grid<TD, kStageGrid>(s_grid_buf, (int) threadIdx.x, 256);
        const bool row_ok = r_raw < L.n_embd;
        const int r = row_ok ? r_raw : 0;
        const int hb = (int) (down_k(TD, L.n_ff) / 32);
        const size_t w_off = L.down_off + (size_t) r * L.d_row;
        for (int g = blockIdx.y; g < ng; g += gridDim.y) {
            const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
            for (int e = e0; e < e1; e += NC) {
                const int n = min(NC, e1 - e);
                auto run = [&]<int N>() {
                    float s[N];
                    row_dot_sub8_staged_tile<TD, N, true, kStageGrid>(wr, hq, e, hb, s_x, N, t, s, s_grid);
                    tail_scale<TD>(s, sc);
#pragma unroll
                    for (int c = 0; c < N; ++c)
                        if (t == c && row_ok) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                };
                switch (n) {
                    case 1: run.template operator()<1>(); break;
                    case 2: run.template operator()<2>(); break;
                    case 3: run.template operator()<3>(); break;
                    case 4: run.template operator()<4>(); break;
                    case 5: run.template operator()<5>(); break;
                    case 6: run.template operator()<6>(); break;
                    case 7: if constexpr (WIDE) run.template operator()<7>(); else run.template operator()<6>(); break;
                    default: if constexpr (WIDE) run.template operator()<8>(); else run.template operator()<6>(); break;
                }
            }
        }
        return;
    }
    const int r = r_raw;
    if (r >= L.n_embd) return;   // whole 8-lane groups leave together: the shuffles stay within the group
    const int K = (int) (down_k(TD, L.n_ff) / Fmt<TD>::qk) * Fmt<TD>::ipb, hb = (int) (down_k(TD, L.n_ff) / 32);
    constexpr int kSub8Kc = KC;
    const size_t w_off = L.down_off + (size_t) r * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = { e * hb };
                float s1[1];
                row_dot_sub8<TD, 1, true, kSub8Kc>(wr, hq, off1, 1, K, t, s1);
                tail_scale<TD>(s1, sc);
                if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { e * hb, (e + 1) * hb };
                float s2[2];
                row_dot_sub8<TD, 2, true, kSub8Kc>(wr, hq, off2, 2, K, t, s2);
                tail_scale<TD>(s2, sc);
                if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[GRP_NC];
                row_dot_sub8<TD, GRP_NC, false, kSub8Kc>(wr, hq, off, n, K, t, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
            }
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
