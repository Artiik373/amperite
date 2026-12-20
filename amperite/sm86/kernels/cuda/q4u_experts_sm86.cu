// amperite/sm86/kernels/cuda/q4u_experts_sm86.cu - Q4_U routed experts on sm_86: grouped decode, direct prompt rows
// and dequant helpers.  The MMA kernels quantize the activation rows to 12-bit 3-plane nibble planes and run
// mma.sync.aligned.m16n8k64.row.col.s32.s4.{s4|u4}.s32; decode groups up to eight entries per expert task, the prompt
// path batches up to 64 experts' FP16 rows.
#include "basalt/kernels/q4u_experts.hpp"

#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

namespace basalt::kernels::q4u {
namespace {

constexpr int kPlanes = 3;

// Must match U4Act<3> in q4u_sm86.cu: 256 values of 8 columns as 3 nibble planes in the mma.m16n8k64 B layout.
struct alignas(16) U4ActDevice {
    int4 q[kPlanes][2][32];
    float4 s[4];
};
static_assert(sizeof(U4ActDevice) == kEntryActBytes, "U4Act layout changed");

__device__ __forceinline__ int u4_offset(int lane) {
    return (lane / 8) * 64 + ((lane / 4) % 2) * 16 + (lane % 4) * 4;
}

__device__ __forceinline__ int4 u4_load(const int4* p) {
    int4 v;
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

template <bool b_signed>
__device__ __forceinline__ void u4_mma(int (&c)[4], const int4& a, int b0, int b1) {
    if constexpr (b_signed) {
        asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
}

// Each nonempty group g gets ceil(entries / 8) sets of up to eight columns; set s belongs to group set_group[s] and
// starts at ent set_start[g] + (s - starts[g]) * 8.
__global__ void prep_sets_kernel(const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                 int32_t* __restrict__ total_sets, int32_t* __restrict__ starts,
                                 int32_t* __restrict__ set_group, int cap_groups, int cap_entries) {
    if (threadIdx.x != 0) return;
    int ng = *n_groups;
    if (ng < 0) ng = 0;
    if (ng > cap_groups) ng = cap_groups;
    int total = 0;
    for (int g = 0; g < ng; ++g) {
        starts[g] = total;
        int c = grp_start[g + 1] - grp_start[g];
        if (c < 0) c = 0;
        int chunks = (c + 7) >> 3;
        if (total + chunks > cap_entries) chunks = cap_entries - total;
        for (int q = 0; q < chunks; ++q) set_group[total + q] = g;
        total += chunks;
    }
    starts[ng] = total;
    *total_sets = total;
}

// Quantize each set's eight columns (one warp per column) into the U4Act planes.  ENTRY_ROW: the source row is
// src + ent_tok[entry] * K (a token's float row of the layer input); otherwise it is entry e's own row of h.
template <bool ENTRY_ROW>
__global__ void __launch_bounds__(256) quantize_entries_kernel(
        const float* __restrict__ src, const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ starts, const int32_t* __restrict__ set_group,
        const int32_t* __restrict__ total_sets, const int32_t* __restrict__ ent_tok,
        U4ActDevice* __restrict__ act, int nu, int64_t K) {
    const int s = blockIdx.y;
    if (s >= *total_sets) return;
    const int u = blockIdx.x;
    const int lane = threadIdx.x;
    const int c = threadIdx.y;
    const int g = set_group[s];
    const int e0 = grp_start[g] + (s - starts[g]) * 8;
    const int e1 = grp_start[g + 1];
    const int e = e0 + c;
    const float* row = nullptr;
    if (c < 8 && e < e1) {
        const int64_t r = ENTRY_ROW ? (int64_t) ent_tok[e] : (int64_t) e;
        row = src + r * K;
    }
    const int j = lane / 8, word = (lane / 4) % 2, t = lane % 4;
    float v[8] = {};
    if (row != nullptr) {
        const float* p = row + (int64_t) u * 256 + u4_offset(lane);
        const float4 a = *reinterpret_cast<const float4*>(p);
        const float4 b = *reinterpret_cast<const float4*>(p + 32);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    constexpr float qmax = (float) ((1 << (4 * kPlanes - 1)) - 1);
    const float sc = amax / qmax;
    const float is = amax > 0.0f ? qmax / amax : 0.0f;
    int q[8];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = __float2int_rn(v[i] * is);
        sum += q[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);

    uint32_t even[4], odd[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (uint32_t) q[i], hi = (uint32_t) q[i + 4];
        even[i] = (lo & 0x0F0Fu) | ((hi & 0x0F0Fu) << 4);
        odd[i] = ((lo >> 4) & 0x0F0Fu) | (hi & 0xF0F0u);
    }
    U4ActDevice& y = act[(int64_t) s * nu + u];
    const int n = c;
#pragma unroll
    for (int p = 0; p < kPlanes; ++p) {
        const uint32_t* w = (p & 1) ? odd : even;
        reinterpret_cast<uint32_t*>(&y.q[p][j / 2][n * 4 + t])[2 * (j & 1) + word] =
            __byte_perm(w[0] | (w[1] << 16), w[2] | (w[3] << 16), (p / 2) ? 0x7531u : 0x6420u);
    }
    if (lane == 0) {
        float* s01 = reinterpret_cast<float*>(&y.s[n / 2]) + (n & 1);
        s01[0] = sc;
        s01[2] = sc * (float) sum;
    }
}

// One 16-row weight tile against the 8 columns of activation block u, added to acc[4].
__device__ __forceinline__ void mma_tile(const uint8_t* __restrict__ mw, int tiles, int nu, int tile, int u, int lane,
                                         int gidx, const int4 (&b)[kPlanes][2], const float4& ss, float (&acc)[4]) {
    const int4* xq = reinterpret_cast<const int4*>(mw) + (int64_t) (tile * nu + u) * 128;
    int4 x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = u4_load(xq + j * 32 + lane);
    const int64_t size = (int64_t) tiles * nu * 16;
    const uint32_t* xdb = reinterpret_cast<const uint32_t*>(mw + size * 128);
    const uint8_t* xmb = mw + size * 132;
    const int base = (tile * nu + u) * 16 + gidx;
    int q[4] = {0, 0, 0, 0};
#pragma unroll
    for (int p = kPlanes - 1; p >= 0; --p) {
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] <<= 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int4& bj = b[p][j / 2];
            const int b0 = (j & 1) ? bj.z : bj.x;
            const int b1 = (j & 1) ? bj.w : bj.y;
            if (p == kPlanes - 1) u4_mma<true>(q, x[j], b0, b1);
            else u4_mma<false>(q, x[j], b0, b1);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const half2 dm = *reinterpret_cast<const half2*>(xdb + base + 8 * r);
        const float d = __low2float(dm);
        const float mf = fmaf(8.0f, d, -__high2float(dm) * (float) xmb[base + 8 * r]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = 2 * r + i;
            acc[k] += d * ((i ? ss.y : ss.x) * (float) q[k]) + mf * (i ? ss.w : ss.z);
        }
    }
}

template <int NR, int NW, bool SWIGLU>
__global__ void __launch_bounds__(NW * 32) grouped_mma_kernel(
        const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ starts, const int32_t* __restrict__ set_group,
        const int32_t* __restrict__ total_sets, const int32_t* __restrict__ ent_dst,
        const U4ActDevice* __restrict__ act_sets, int nu, int rows, int64_t up_off, int tile_blocks,
        float* __restrict__ h, float* __restrict__ out) {
    extern __shared__ float sh[];
    constexpr int SNT = SWIGLU ? 2 * NR : NR;
    const int lane = threadIdx.x;
    const int iw = threadIdx.y;
    const int gidx = lane >> 2, t = lane & 3;
    const int tiles = rows / 16;
    const int nsets = *total_sets;
    const int tasks = nsets * tile_blocks;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        const int s = task / tile_blocks;
        const int tb = task - s * tile_blocks;
        const int g = set_group[s];
        const int e0 = grp_start[g] + (s - starts[g]) * 8;
        const int e1 = grp_start[g + 1];
        const uint8_t* blob = (const uint8_t*) grp_ptr[g] + (SWIGLU ? 0 : up_off);
        const U4ActDevice* act = act_sets + (int64_t) s * nu;
        const int tile0 = tb * NR;
        float sum[SNT][4];
#pragma unroll
        for (int k = 0; k < SNT; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[k][i] = 0.0f;
        for (int u = iw; u < nu; u += NW) {
            const U4ActDevice& y = act[u];
            int4 b[kPlanes][2];
#pragma unroll
            for (int p = 0; p < kPlanes; ++p) {
                b[p][0] = y.q[p][0][lane];
                b[p][1] = y.q[p][1][lane];
            }
            const float4 ss = y.s[t];
#pragma unroll
            for (int kk = 0; kk < NR; ++kk) {
                int tile = tile0 + kk;
                if (tile >= tiles) tile = tiles - 1;
                mma_tile(blob, tiles, nu, tile, u, lane, gidx, b, ss, sum[kk]);
                if constexpr (SWIGLU)
                    mma_tile(blob + up_off, tiles, nu, tile, u, lane, gidx, b, ss, sum[NR + kk]);
            }
        }
        if constexpr (NW > 1) {
            if (iw > 0) {
#pragma unroll
                for (int k = 0; k < SNT; ++k)
#pragma unroll
                    for (int i = 0; i < 4; ++i) sh[(((iw - 1) * SNT + k) * 4 + i) * 32 + lane] = sum[k][i];
            }
            __syncthreads();
            if (iw == 0) {
#pragma unroll
                for (int w = 1; w < NW; ++w)
#pragma unroll
                    for (int k = 0; k < SNT; ++k)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            sum[k][i] += sh[(((w - 1) * SNT + k) * 4 + i) * 32 + lane];
            }
            __syncthreads();
        }
        if (iw != 0) continue;
#pragma unroll
        for (int kk = 0; kk < NR; ++kk) {
            const int tile = tile0 + kk;
            if (tile >= tiles) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = 2 * t + (i & 1);
                const int e = e0 + col;
                if (e >= e1) continue;
                const int row = tile * 16 + gidx + 8 * (i / 2);
                if constexpr (SWIGLU) {
                    const float gv = sum[kk][i], uv = sum[NR + kk][i];
                    const float f = gv / (1.0f + expf(-gv)) * uv;
                    h[(int64_t) e * rows + row] = f;
                } else {
                    const int dst = ent_dst[e];
                    if (dst >= 0) out[(int64_t) dst * rows + row] = sum[kk][i];
                }
            }
        }
    }
}

// Prompt path: a batch of up to 64 experts on contiguous FP16 rows, no device tables (one kernel parameter struct).
struct PromptBatch {
    const uint8_t* blob[kExpertRowsBatch];
    int32_t row_off[kExpertRowsBatch + 1];
    int32_t rows[kExpertRowsBatch];
    int32_t sets_start[kExpertRowsBatch + 1];
    int32_t count;
    int32_t total_sets;
};

__device__ __forceinline__ int prompt_set_group(const PromptBatch& b, int s) {
    int g = 0;
    while (g + 1 < b.count && s >= b.sets_start[g + 1]) ++g;
    return g;
}

template <bool SRC_FP16>
__global__ void __launch_bounds__(256) prompt_quantize_entries_kernel(
        const __grid_constant__ PromptBatch b, const uint16_t* __restrict__ x_f16, const float* __restrict__ h,
        U4ActDevice* __restrict__ act, int nu, int64_t K) {
    const int s = blockIdx.y;
    if (s >= b.total_sets) return;
    const int u = blockIdx.x;
    const int lane = threadIdx.x;
    const int c = threadIdx.y;
    const int g = prompt_set_group(b, s);
    const int e0 = b.row_off[g] + (s - b.sets_start[g]) * 8;
    const int e1 = b.row_off[g] + b.rows[g];
    const int e = e0 + c;
    float v[8] = {};
    if (c < 8 && e < e1) {
        const int64_t off = (int64_t) e * K + (int64_t) u * 256 + u4_offset(lane);
        if constexpr (SRC_FP16) {
            const __half* p = reinterpret_cast<const __half*>(x_f16) + off;
            const uint2 lo = *reinterpret_cast<const uint2*>(p);
            const uint2 hi = *reinterpret_cast<const uint2*>(p + 32);
            const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&lo.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&lo.y));
            const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&hi.x));
            const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&hi.y));
            v[0] = a0.x; v[1] = a0.y; v[2] = a1.x; v[3] = a1.y;
            v[4] = a2.x; v[5] = a2.y; v[6] = a3.x; v[7] = a3.y;
        } else {
            const float* p = h + off;
            const float4 a = *reinterpret_cast<const float4*>(p);
            const float4 z = *reinterpret_cast<const float4*>(p + 32);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
            v[4] = z.x; v[5] = z.y; v[6] = z.z; v[7] = z.w;
        }
    }
    const int j = lane / 8, word = (lane / 4) % 2, t = lane % 4;
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    constexpr float qmax = (float) ((1 << (4 * kPlanes - 1)) - 1);
    const float sc = amax / qmax;
    const float is = amax > 0.0f ? qmax / amax : 0.0f;
    int q[8];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = __float2int_rn(v[i] * is);
        sum += q[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    uint32_t even[4], odd[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (uint32_t) q[i], hi = (uint32_t) q[i + 4];
        even[i] = (lo & 0x0F0Fu) | ((hi & 0x0F0Fu) << 4);
        odd[i] = ((lo >> 4) & 0x0F0Fu) | (hi & 0xF0F0u);
    }
    U4ActDevice& y = act[(int64_t) s * nu + u];
    const int n = c;
#pragma unroll
    for (int p = 0; p < kPlanes; ++p) {
        const uint32_t* w = (p & 1) ? odd : even;
        reinterpret_cast<uint32_t*>(&y.q[p][j / 2][n * 4 + t])[2 * (j & 1) + word] =
            __byte_perm(w[0] | (w[1] << 16), w[2] | (w[3] << 16), (p / 2) ? 0x7531u : 0x6420u);
    }
    if (lane == 0) {
        float* s01 = reinterpret_cast<float*>(&y.s[n / 2]) + (n & 1);
        s01[0] = sc;
        s01[2] = sc * (float) sum;
    }
}

template <int NR, int NW, bool SWIGLU>
__global__ void __launch_bounds__(NW * 32) prompt_mma_kernel(
        const __grid_constant__ PromptBatch b, const U4ActDevice* __restrict__ act_sets, int nu, int rows, int64_t up_off,
        int tile_blocks, float* __restrict__ h, float* __restrict__ out) {
    extern __shared__ float sh[];
    constexpr int SNT = SWIGLU ? 2 * NR : NR;
    const int lane = threadIdx.x;
    const int iw = threadIdx.y;
    const int gidx = lane >> 2, t = lane & 3;
    const int tiles = rows / 16;
    const int tasks = b.total_sets * tile_blocks;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        const int s = task / tile_blocks;
        const int tb = task - s * tile_blocks;
        const int g = prompt_set_group(b, s);
        const int e0 = b.row_off[g] + (s - b.sets_start[g]) * 8;
        const int e1 = b.row_off[g] + b.rows[g];
        const uint8_t* blob = b.blob[g] + (SWIGLU ? 0 : up_off);
        const U4ActDevice* act = act_sets + (int64_t) s * nu;
        const int tile0 = tb * NR;
        float sum[SNT][4];
#pragma unroll
        for (int k = 0; k < SNT; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[k][i] = 0.0f;
        for (int u = iw; u < nu; u += NW) {
            const U4ActDevice& y = act[u];
            int4 bp[kPlanes][2];
#pragma unroll
            for (int p = 0; p < kPlanes; ++p) {
                bp[p][0] = y.q[p][0][lane];
                bp[p][1] = y.q[p][1][lane];
            }
            const float4 ss = y.s[t];
#pragma unroll
            for (int kk = 0; kk < NR; ++kk) {
                int tile = tile0 + kk;
                if (tile >= tiles) tile = tiles - 1;
                mma_tile(blob, tiles, nu, tile, u, lane, gidx, bp, ss, sum[kk]);
                if constexpr (SWIGLU)
                    mma_tile(blob + up_off, tiles, nu, tile, u, lane, gidx, bp, ss, sum[NR + kk]);
            }
        }
        if constexpr (NW > 1) {
            if (iw > 0) {
#pragma unroll
                for (int k = 0; k < SNT; ++k)
#pragma unroll
                    for (int i = 0; i < 4; ++i) sh[(((iw - 1) * SNT + k) * 4 + i) * 32 + lane] = sum[k][i];
            }
            __syncthreads();
            if (iw == 0) {
#pragma unroll
                for (int w = 1; w < NW; ++w)
#pragma unroll
                    for (int k = 0; k < SNT; ++k)
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            sum[k][i] += sh[(((w - 1) * SNT + k) * 4 + i) * 32 + lane];
            }
            __syncthreads();
        }
        if (iw != 0) continue;
#pragma unroll
        for (int kk = 0; kk < NR; ++kk) {
            const int tile = tile0 + kk;
            if (tile >= tiles) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = 2 * t + (i & 1);
                const int e = e0 + col;
                if (e >= e1) continue;
                const int row = tile * 16 + gidx + 8 * (i / 2);
                if constexpr (SWIGLU) {
                    const float gv = sum[kk][i], uv = sum[NR + kk][i];
                    h[(int64_t) e * rows + row] = gv / (1.0f + expf(-gv)) * uv;
                } else {
                    out[(int64_t) e * rows + row] = sum[kk][i];
                }
            }
        }
    }
}

void* prompt_scratch(cudaStream_t st, size_t need) {
    struct Buf { void* p = nullptr; size_t cap = 0; };
    static std::mutex mu;
    static std::map<std::pair<int, cudaStream_t>, Buf> pool;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    Buf& b = pool[{dev, st}];
    if (b.cap < need) {
        if (b.p) cudaFree(b.p);
        if (cudaMalloc(&b.p, need) != cudaSuccess) {
            b.p = nullptr;
            b.cap = 0;
            cudaGetLastError();
            return nullptr;
        }
        b.cap = need;
    }
    return b.p;
}

__device__ __forceinline__ float q4u_row_value(const uint8_t* __restrict__ w, int rows, int nu, int row, int u, int idx) {
    const int tiles = rows / 16;
    const int ig = row / 16, r = row & 15;
    const int r_hi = r >> 3, r_lo = r & 7;
    const int64_t size = (int64_t) tiles * nu * 16;
    const uint32_t* xq = reinterpret_cast<const uint32_t*>(w);
    const uint32_t* xd = reinterpret_cast<const uint32_t*>(w + size * 128);
    const uint8_t* xm = w + size * 132;
    const half2 dm = *reinterpret_cast<const half2*>(xd + (ig * nu + u) * 16 + r);
    const float d = __low2float(dm);
    const float min_v = __high2float(dm) * (float) xm[(ig * nu + u) * 16 + r];
    const int j = idx >> 6;
    const int off = idx & 63;
    const int hi_nib = off >> 5;
    const int rem = off & 31;
    const int word = rem >> 4;
    const int t = (rem & 15) >> 2;
    const int b = rem & 3;
    const uint32_t word32 =
        xq[((ig * nu + u) * 128 + j * 32 + r_lo * 4 + t) * 4 + word * 2 + r_hi] ^ 0x88888888u;
    const int q = (int) ((word32 >> (b * 8 + hi_nib * 4)) & 0xFu);
    return d * (float) q - min_v;
}

__global__ void __launch_bounds__(256) dequant_rows_f16_kernel(const uint8_t* __restrict__ w, int rows, int nu,
                                                               uint16_t* __restrict__ dst, int dst_stride,
                                                               int dst_off) {
    const int row = blockIdx.x, u = blockIdx.y, idx = threadIdx.x;
    const float v = q4u_row_value(w, rows, nu, row, u, idx);
    const __half h = __float2half_rn(v);
    dst[(int64_t) (dst_off + dst_stride * row) * (nu * 256) + u * 256 + idx] = __half_as_ushort(h);
}

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q4u experts: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int sm_count() {
    static int sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 82;
    }
    if (sms[dev] == 0) {
        if (cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            cudaGetLastError();
            sms[dev] = 82;
        }
    }
    return sms[dev];
}

}  // namespace

bool grouped_experts(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                     int64_t cap_entries, const float* x, void* scratch, float* out, void* stream) {
    if (!expert_fits(n_embd, n_ff) || cap_groups <= 0 || cap_entries <= 0 || scratch == nullptr || grp_ptr == nullptr ||
        grp_start == nullptr || n_groups == nullptr || ent_dst == nullptr || ent_tok == nullptr || x == nullptr ||
        out == nullptr)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    const int nu_gu = (int) (n_embd / 256), nu_dn = (int) (n_ff / 256);
    const int rows_gu = (int) n_ff, rows_dn = (int) n_embd;
    const ExpertScratch lay = expert_scratch_layout(cap_entries, cap_entries, n_embd, n_ff);
    uint8_t* sbase = (uint8_t*) scratch;
    int32_t* total_sets = reinterpret_cast<int32_t*>(sbase + lay.total_sets);
    int32_t* starts = reinterpret_cast<int32_t*>(sbase + lay.sets_start);
    int32_t* set_group = reinterpret_cast<int32_t*>(sbase + lay.set_group);
    float* h = reinterpret_cast<float*>(sbase + lay.h);
    U4ActDevice* act_gu = reinterpret_cast<U4ActDevice*>(sbase + lay.act_gu);
    U4ActDevice* act_dn = reinterpret_cast<U4ActDevice*>(sbase + lay.act_dn);
    const int sms = sm_count();

    prep_sets_kernel<<<1, 1, 0, st>>>(grp_start, n_groups, total_sets, starts, set_group, (int) cap_groups,
                                      (int) cap_entries);
    ck_launch("prep");

    quantize_entries_kernel<true><<<dim3((unsigned) nu_gu, (unsigned) cap_entries), dim3(32, 8), 0, st>>>(
        x, grp_start, starts, set_group, total_sets, ent_tok, act_gu, nu_gu, n_embd);
    ck_launch("quantize gu");
    constexpr int kGuNR = 1, kGuNW = 8;
    const int gu_tb = ((rows_gu / 16) + kGuNR - 1) / kGuNR;
    const int64_t gu_bound = cap_entries * (int64_t) gu_tb;
    const int gu_grid = (int) std::min<int64_t>(gu_bound, std::max(1, sms * 8));
    const size_t gu_smem = (kGuNW - 1) * (2 * kGuNR) * 4 * 32 * sizeof(float);
    grouped_mma_kernel<kGuNR, kGuNW, true><<<dim3((unsigned) gu_grid), dim3(32, kGuNW), gu_smem, st>>>(
        grp_ptr, grp_start, starts, set_group, total_sets, ent_dst, act_gu, nu_gu, rows_gu,
        expert_gu_bytes(n_embd, n_ff), gu_tb, h, out);
    ck_launch("mma gu");

    quantize_entries_kernel<false><<<dim3((unsigned) nu_dn, (unsigned) cap_entries), dim3(32, 8), 0, st>>>(
        h, grp_start, starts, set_group, total_sets, ent_tok, act_dn, nu_dn, n_ff);
    ck_launch("quantize down");
    constexpr int kDnNR = 1, kDnNW = 2;
    const int dn_tb = ((rows_dn / 16) + kDnNR - 1) / kDnNR;
    const int64_t dn_bound = cap_entries * (int64_t) dn_tb;
    const int dn_grid = (int) std::min<int64_t>(dn_bound, std::max(1, sms * 12));
    const size_t dn_smem = (kDnNW - 1) * kDnNR * 4 * 32 * sizeof(float);
    grouped_mma_kernel<kDnNR, kDnNW, false><<<dim3((unsigned) dn_grid), dim3(32, kDnNW), dn_smem, st>>>(
        grp_ptr, grp_start, starts, set_group, total_sets, ent_dst, act_dn, nu_dn, rows_dn,
        2 * expert_gu_bytes(n_embd, n_ff), dn_tb, h, out);
    ck_launch("mma down");
    return true;
}

bool expert_rows(const void* const* blobs, const int* rows, int count, int64_t n_embd, int64_t n_ff,
                 const uint16_t* x_f16, float* out, void* stream) {
    if (count <= 0 || count > kExpertRowsBatch || !expert_fits(n_embd, n_ff) || x_f16 == nullptr || out == nullptr)
        return false;
    PromptBatch b{};
    int64_t total_rows = 0;
    int total_sets = 0;
    b.count = 0;
    for (int i = 0; i < count; ++i) {
        if (rows[i] <= 0) continue;
        if (blobs[i] == nullptr) return false;
        const int g = b.count++;
        b.blob[g] = (const uint8_t*) blobs[i];
        b.rows[g] = rows[i];
        b.row_off[g] = (int32_t) total_rows;
        b.sets_start[g] = total_sets;
        total_rows += rows[i];
        total_sets += (rows[i] + 7) / 8;
    }
    if (b.count == 0 || total_rows > INT32_MAX) return false;
    b.row_off[b.count] = (int32_t) total_rows;
    b.sets_start[b.count] = total_sets;
    b.total_sets = total_sets;
    const int nu_gu = (int) (n_embd / 256), nu_dn = (int) (n_ff / 256);
    const int rows_gu = (int) n_ff, rows_dn = (int) n_embd;
    const ExpertScratch lay = expert_scratch_layout(total_rows, total_sets, n_embd, n_ff);
    cudaStream_t st = (cudaStream_t) stream;
    uint8_t* sbase = (uint8_t*) prompt_scratch(st, lay.bytes);
    if (sbase == nullptr) {
        basalt::log::error("basalt", "q4u expert_rows: out of device memory for scratch");
        return false;
    }
    float* h = reinterpret_cast<float*>(sbase + lay.h);
    U4ActDevice* act_gu = reinterpret_cast<U4ActDevice*>(sbase + lay.act_gu);
    U4ActDevice* act_dn = reinterpret_cast<U4ActDevice*>(sbase + lay.act_dn);
    const int sms = sm_count();

    prompt_quantize_entries_kernel<true><<<dim3((unsigned) nu_gu, (unsigned) total_sets), dim3(32, 8), 0, st>>>(
        b, x_f16, nullptr, act_gu, nu_gu, n_embd);
    ck_launch("prompt quantize gu");
    constexpr int kGuNR = 1, kGuNW = 8;
    const int gu_tb = ((rows_gu / 16) + kGuNR - 1) / kGuNR;
    const int gu_grid = (int) std::min<int64_t>((int64_t) total_sets * gu_tb, std::max(1, sms * 8));
    const size_t gu_smem = (kGuNW - 1) * (2 * kGuNR) * 4 * 32 * sizeof(float);
    prompt_mma_kernel<kGuNR, kGuNW, true><<<dim3((unsigned) gu_grid), dim3(32, kGuNW), gu_smem, st>>>(
        b, act_gu, nu_gu, rows_gu, expert_gu_bytes(n_embd, n_ff), gu_tb, h, out);
    ck_launch("prompt mma gu");

    prompt_quantize_entries_kernel<false><<<dim3((unsigned) nu_dn, (unsigned) total_sets), dim3(32, 8), 0, st>>>(
        b, nullptr, h, act_dn, nu_dn, n_ff);
    ck_launch("prompt quantize down");
    constexpr int kDnNR = 1, kDnNW = 2;
    const int dn_tb = ((rows_dn / 16) + kDnNR - 1) / kDnNR;
    const int dn_grid = (int) std::min<int64_t>((int64_t) total_sets * dn_tb, std::max(1, sms * 12));
    const size_t dn_smem = (kDnNW - 1) * kDnNR * 4 * 32 * sizeof(float);
    prompt_mma_kernel<kDnNR, kDnNW, false><<<dim3((unsigned) dn_grid), dim3(32, kDnNW), dn_smem, st>>>(
        b, act_dn, nu_dn, rows_dn, 2 * expert_gu_bytes(n_embd, n_ff), dn_tb, h, out);
    ck_launch("prompt mma down");
    return true;
}

void dequant_f16(const uint8_t* w, int64_t rows, int64_t K, uint16_t* dst, void* stream) {
    if (!w || !dst || rows <= 0 || K <= 0 || rows % 16 || K % 256) return;
    const int nu = (int) (K / 256);
    dequant_rows_f16_kernel<<<dim3((unsigned) rows, (unsigned) nu), 256, 0, (cudaStream_t) stream>>>(
        w, (int) rows, nu, dst, 1, 0);
    ck_launch("dequant_f16");
}

void dequant_gu_f16(const uint8_t* gate, const uint8_t* up, int64_t rows, int64_t K, uint16_t* dst, void* stream) {
    if (!gate || !up || !dst || rows <= 0 || K <= 0 || rows % 16 || K % 256) return;
    const int nu = (int) (K / 256);
    dequant_rows_f16_kernel<<<dim3((unsigned) rows, (unsigned) nu), 256, 0, (cudaStream_t) stream>>>(
        gate, (int) rows, nu, dst, 2, 0);
    ck_launch("dequant_gu_f16 gate");
    dequant_rows_f16_kernel<<<dim3((unsigned) rows, (unsigned) nu), 256, 0, (cudaStream_t) stream>>>(
        up, (int) rows, nu, dst, 2, 1);
    ck_launch("dequant_gu_f16 up");
}

}  // namespace basalt::kernels::q4u
