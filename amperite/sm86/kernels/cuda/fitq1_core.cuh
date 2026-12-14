// amperite/sm86/kernels/cuda/fitq1_core.cuh
// The pieces the FITQ 1.0 dense and expert kernels share: the activation preparation and a 128-row block of u8 weight x
// s8 activation on the int8 tensor cores (mma.m16n8k32) with the output rotation in shared memory.  A packed tile is
// decoded in the registers that feed the product: the lane holding columns 4q..4q+3 of rows g and g + 8 decodes exactly
// those steps.  A warp loads its weight pieces ahead (cp.async).
#pragma once

#include "basalt/kernels/fitq1_gpu.hpp"

#include <cuda_fp16.h>

namespace basalt::kernels::fitq1 {

constexpr int kRows = 128;                    // output rows of a block
constexpr int kBlockT = 8 * 32;               // threads of a block: a warp a 16-row group
constexpr int kPrepT = 256;                   // threads of a preparation
constexpr int kMaxIn = 4096;

__device__ __forceinline__ bool negated(const uint32_t* signs, int i) { return (signs[i >> 5] >> (i & 31)) & 1u; }

/// x -> R_in x as int8 in a[n], in a block of kPrepT threads: get(i) reads input i, v is shared [n], peak and total
/// shared words.  On return thread 0 holds the row's scale (amax / 127) and sum.
template <class Get>
__device__ __forceinline__ void prep_row(Get get, const uint32_t* in_signs, int n, int rot_in, float norm, int8_t* a,
                                         float* v, unsigned int* peak, int* total, float* scale, int32_t* sum) {
    for (int i = threadIdx.x; i < n; i += kPrepT) {
        float f = get(i);
        if (rot_in > 1 && negated(in_signs, i)) f = -f;
        v[i] = f;
    }
    if (threadIdx.x == 0) {
        *peak = __float_as_uint(1e-8f);
        *total = 0;
    }
    __syncthreads();
    for (int h = 1; h < rot_in; h *= 2) {
        for (int b = threadIdx.x; b < n / 2; b += kPrepT) {
            const int i = ((b & ~(h - 1)) << 1) | (b & (h - 1));
            const float p = v[i], q = v[i + h];
            v[i] = p + q;
            v[i + h] = p - q;
        }
        __syncthreads();
    }
    unsigned int mine = 0;
    for (int i = threadIdx.x; i < n; i += kPrepT) {
        if (rot_in > 1) v[i] *= norm;
        mine = max(mine, __float_as_uint(fabsf(v[i])));   // non-negative floats order as their bits
    }
    atomicMax(peak, mine);
    __syncthreads();
    const float amax = __uint_as_float(*peak), inv = 127.f / amax;
    int s = 0;
    for (int i = threadIdx.x; i < n; i += kPrepT) {
        const int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
        a[i] = static_cast<int8_t>(q);
        s += q;
    }
    atomicAdd(total, s);
    __syncthreads();
    if (threadIdx.x == 0) {
        *scale = amax / 127.f;
        *sum = *total;
    }
}

__device__ __forceinline__ void mma_u8s8(int32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Pieces in flight a warp: the wait is the loads' latency.  A piece is the weights of 32 columns and the activations'
// rows of them.  The shared memory of a block holds the sums beside them.
template <int NT>
constexpr int kStages = NT == 1 ? 6 : 2;

__device__ __forceinline__ void cp_async16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(shared))),
                 "l"(__cvta_generic_to_global(const_cast<void*>(global))));
}
// Through L1: for data every warp of a block reads.
__device__ __forceinline__ void cp_async16_l1(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(shared))),
                 "l"(__cvta_generic_to_global(const_cast<void*>(global))));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

/// s.out holds the sums, then the values.  piece: a warp's 16 rows of one 32-column piece, the two tile streams or 32
/// bytes a row, loaded kStages ahead.
template <int NT>
struct BlockSmem {
    float out[kRows][8 * NT];
    __align__(16) uint32_t piece[kStages<NT>][8][128];
    __align__(16) uint32_t act[kStages<NT>][8][64 * NT];   // [8 NT tokens][32 columns]
};

/// Rows [r0, r0 + 128) of W~ times 8 NT activations (a, rows `cols` apart; columns past T repeat the last token), as
/// int32 sums in s.out.  A block of kBlockT threads.
template <int CODE, int NT>
__device__ __forceinline__ void block_sums(const void* data, int rows, int cols, int r0, const int8_t* a, int T,
                                           BlockSmem<NT>& s) {
    constexpr int words = 2 * kCode[CODE].ks;   // 0 for kPlain8
    int32_t* sums = reinterpret_cast<int32_t*>(&s.out[0][0]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int row = r0 + 16 * warp;
    if (row < rows) {
        int32_t acc[NT][4] = {};
        const int kt = cols / kTile, pieces = cols / 32;
        // the one-tile block of plain bytes spends nothing on a decode: it reads the activations from L1 as it uses them
        constexpr bool kAheadAct = NT > 1 || CODE != kPlain8;
        auto load = [&](int k) {
            if (k < pieces) {
                uint32_t* to = s.piece[k % kStages<NT>][warp];
                    for (int i = lane; kAheadAct && i < 16 * NT; i += 32)   // token i / 2, one half of its 32 columns
                        cp_async16_l1(s.act[k % kStages<NT>][warp] + 4 * i,
                                   a + static_cast<int64_t>(min(i >> 1, T - 1)) * cols + 32 * k + 16 * (i & 1));
                if constexpr (CODE == kPlain8) {
                    cp_async16(to + 4 * lane, static_cast<const uint8_t*>(data) +
                                                  static_cast<int64_t>(row + (lane >> 1)) * cols + 32 * k + 16 * (lane & 1));
                } else {
                    if (4 * lane < 2 * words)   // 2 words a tile pair: at most 24 lanes
                        cp_async16(to + 4 * lane, static_cast<const uint32_t*>(data) +
                                                      (static_cast<int64_t>(row / kTile) * kt + 2 * k) * words + 4 * lane);
                }
            }
            cp_commit();
        };
        constexpr int depth = kStages<NT>;
        for (int k = 0; k < depth - 1; ++k) load(k);
        for (int k = 0; k < pieces; ++k) {
            cp_wait<depth - 2>();
            __syncwarp();
            load(k + depth - 1);
            const uint32_t* piece = s.piece[k % depth][warp];
            uint32_t av[4];
            if constexpr (CODE == kPlain8) {
                av[0] = piece[8 * g + q];
                av[1] = piece[8 * (g + 8) + q];
                av[2] = piece[8 * g + 4 + q];
                av[3] = piece[8 * (g + 8) + 4 + q];
            } else {
                av[0] = step_values<CODE>(piece, 4 * g + q);
                av[1] = step_values<CODE>(piece, 4 * (g + 8) + q);
                av[2] = step_values<CODE>(piece + words, 4 * g + q);
                av[3] = step_values<CODE>(piece + words, 4 * (g + 8) + q);
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const uint32_t* src;
                if constexpr (kAheadAct)
                    src = s.act[k % depth][warp] + 8 * (8 * n + g) + q;
                else
                    src = reinterpret_cast<const uint32_t*>(a + static_cast<int64_t>(min(g, T - 1)) * cols + 32 * k) + q;
                mma_u8s8(acc[n], av[0], av[1], av[2], av[3], src[0], src[4]);
            }
        }
        cp_wait<0>();
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                sums[(row - r0 + g + 8 * (e >> 1)) * 8 * NT + 8 * n + 2 * q + (e & 1)] = acc[n][e];
    }
    __syncthreads();
}

/// The sums in s.out to the block's output values: the column term, the scales and the output rotation.
/// scale and sum: the T activations' of this block.
template <int NT>
__device__ __forceinline__ void block_values(BlockSmem<NT>& s, int rows, int r0, const uint16_t* s_row,
                                             const uint32_t* out_signs, int rot_out, float unit, int c256,
                                             const float* scale, const int32_t* sum, int T, float norm) {
    const int n = min(kRows, rows - r0);
    for (int b = threadIdx.x; b < n * 8 * NT; b += kBlockT) {
        const int col = b % (8 * NT), i = b / (8 * NT);
        if (col >= T) continue;
        const int32_t acc = reinterpret_cast<const int32_t*>(&s.out[0][0])[b];
        const float sr = __half2float(reinterpret_cast<const __half*>(s_row)[r0 + i]);
        const int64_t v = 256 * static_cast<int64_t>(acc) - static_cast<int64_t>(c256) * sum[col];
        s.out[i][col] = static_cast<float>(v) * (scale[col] * unit * sr * (1.f / 256.f));
    }
    __syncthreads();
    for (int h = 1; h < rot_out; h *= 2) {
        for (int b = threadIdx.x; b < n / 2 * 8 * NT; b += kBlockT) {
            const int col = b % (8 * NT), p = b / (8 * NT), i = ((p & ~(h - 1)) << 1) | (p & (h - 1));
            const float u = s.out[i][col], w = s.out[i + h][col];
            s.out[i][col] = u + w;
            s.out[i + h][col] = u - w;
        }
        __syncthreads();
    }
    if (rot_out > 1)
        for (int b = threadIdx.x; b < n * 8 * NT; b += kBlockT) {
            const int col = b % (8 * NT), i = b / (8 * NT);
            const float f = s.out[i][col] * norm;
            s.out[i][col] = negated(out_signs, r0 + i) ? -f : f;
        }
    __syncthreads();
}

}  // namespace basalt::kernels::fitq1
