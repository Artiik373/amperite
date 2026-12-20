// One-KV-head attention over an index list, no rope: the 16 query heads of a token share each gathered key and value row.
//
// The index list is cut into fixed ranges (a function of topk only, so a token's result does not depend on how many tokens
// run with it). Each block (8 warps, 256 threads) handles one token and one range over all 16 query heads: Q*K^T and P*V
// both run on BF16 tensor cores (mma m16n8k16, fp32 accumulate) with online softmax in fp32.
//
// The int8 caches go through the same kernel: K and V codes widen to bf16 (exact) as the tile is staged using __vabs4 and
// a bf16 subtract; Q*K^T runs per 64-channel group with ksc applied after each group, and P*V gives each warp one 64-channel
// group (2 warps/group, 32 cols/warp) so vsc multiplies P once in registers before the MMA.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kDim = 256;
constexpr int kHeads = 16;
constexpr int kTile = 32;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;      // 256
constexpr int kStride = kDim + 8;          // 264 uint16 = 528 bytes (16B aligned, bank-conflict free)
constexpr int kSplits = 16;

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_u32(p)));
}

// Exact branchless int8x4 -> bf16x4: |x| in [0, 128] is exact in bf16 via (128 + |x|) - 128, then restore sign bit.
__device__ __forceinline__ uint2 i8x4_to_bf16x4(uint32_t w) {
    const uint32_t s = w & 0x80808080u;
    const uint32_t m = __vabs4(w);
    const uint32_t lo_m = 0x43004300u | (m & 0xFFu) | (((m >> 8) & 0xFFu) << 16);
    const uint32_t hi_m = 0x43004300u | ((m >> 16) & 0xFFu) | (((m >> 24) & 0xFFu) << 16);
    const __nv_bfloat162 b128 = __floats2bfloat162_rn(128.f, 128.f);
    const __nv_bfloat162 lo_v = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&lo_m), b128);
    const __nv_bfloat162 hi_v = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&hi_m), b128);
    const uint32_t lo_s = ((s & 0x80u) << 8) | ((s & 0x8000u) << 16);
    const uint32_t hi_s = ((s & 0x800000u) >> 8) | (s & 0x80000000u);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&lo_v) ^ lo_s,
                      *reinterpret_cast<const uint32_t*>(&hi_v) ^ hi_s);
}

__device__ __forceinline__ float bf16r_hw(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

constexpr size_t smem_bytes() {
    return (size_t) (kHeads * kStride + 2 * kTile * kStride) * sizeof(uint16_t) +
           (size_t) kHeads * (kTile + 4) * sizeof(float);
}

int splits_for(int topk) {
    const int tiles = (topk + kTile - 1) / kTile;
    return tiles < kSplits ? (tiles < 1 ? 1 : tiles) : kSplits;
}

struct KvSrc {
    const void* k;
    const void* v;
    const uint16_t* ks;   ///< int8 only: fp16 scales [pos][kDim / kKvGroup]
    const uint16_t* vs;
};

constexpr int kGroups = kDim / kKvGroup;   // 4

template <bool I8>
__global__ void __launch_bounds__(kThreads, 2)
partial_kernel(const float* __restrict__ q, KvSrc kv, const int32_t* __restrict__ idx, int topk, float scale, int splits,
               int chunk, float* __restrict__ out, float* __restrict__ pm, float* __restrict__ pl,
               float* __restrict__ pacc) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* ks = qs + kHeads * kStride;
    uint16_t* vs = ks + kTile * kStride;
    float* sc = reinterpret_cast<float*>(vs + kTile * kStride);
    __shared__ int rows[kTile];
    __shared__ float sm_m[kHeads], sm_l[kHeads];
    __shared__ float vsc[kTile][kGroups];
    __shared__ float ksc[kTile][kGroups];
    __shared__ float s_alpha[kHeads];

    const int t = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;
    const int32_t* ir = idx + (size_t) t * topk;
    const int begin = sp * chunk, end = min(topk, begin + chunk);

    // Stage Q [16][256] scaled into BF16 (scale 1/16 is an exact power of two).
    for (int i = tid; i < kHeads * (kDim / 4); i += kThreads) {
        const int h = i >> 6, c4 = i & 63;
        const float4 qv = reinterpret_cast<const float4*>(q + ((size_t) t * kHeads + h) * kDim)[c4];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(qv.x * scale, qv.y * scale);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(qv.z * scale, qv.w * scale);
        *reinterpret_cast<uint2*>(qs + h * kStride + c4 * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
    if (tid < kHeads) {
        sm_m[tid] = -INFINITY;
        sm_l[tid] = 0.f;
    }
    __syncthreads();

    // Each warp owns 32 output columns (4 N8 tiles), all 16 heads, and one int8 scale group (gr = warp >> 1).
    const int gr = warp >> 1;
    const int d_warp = warp * 32;
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;

    for (int base = begin; base < end; base += kTile) {
        if (tid < kTile) rows[tid] = base + tid < end ? ir[base + tid] : -1;
        __syncthreads();
        if (rows[0] < 0) break;

        if constexpr (I8) {
            // 16 codes per uint4: 32 rows x 16 uint4 per cache (2 per thread each). Both K and V widen to bf16 exactly.
            const int8_t* kq = static_cast<const int8_t*>(kv.k);
            const int8_t* vq = static_cast<const int8_t*>(kv.v);
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int i = tid + iter * kThreads;
                const int r = i >> 4, c16 = i & 15;
                const int row_id = rows[r];
                uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
                if (row_id >= 0) {
                    kw = __ldg(reinterpret_cast<const uint4*>(kq + (size_t) row_id * kDim) + c16);
                    vw = __ldg(reinterpret_cast<const uint4*>(vq + (size_t) row_id * kDim) + c16);
                    if ((c16 & 3) == 0) {
                        ksc[r][c16 >> 2] = __half2float(__ushort_as_half(__ldg(kv.ks + (size_t) row_id * kGroups + (c16 >> 2))));
                        vsc[r][c16 >> 2] = __half2float(__ushort_as_half(__ldg(kv.vs + (size_t) row_id * kGroups + (c16 >> 2))));
                    }
                } else if ((c16 & 3) == 0) {
                    ksc[r][c16 >> 2] = 0.f;
                    vsc[r][c16 >> 2] = 0.f;
                }
                const uint2 k0 = i8x4_to_bf16x4(kw.x), k1 = i8x4_to_bf16x4(kw.y);
                const uint2 k2 = i8x4_to_bf16x4(kw.z), k3 = i8x4_to_bf16x4(kw.w);
                uint4* kd = reinterpret_cast<uint4*>(ks + r * kStride + c16 * 16);
                kd[0] = make_uint4(k0.x, k0.y, k1.x, k1.y);
                kd[1] = make_uint4(k2.x, k2.y, k3.x, k3.y);
                const uint2 v0 = i8x4_to_bf16x4(vw.x), v1 = i8x4_to_bf16x4(vw.y);
                const uint2 v2 = i8x4_to_bf16x4(vw.z), v3 = i8x4_to_bf16x4(vw.w);
                uint4* vd = reinterpret_cast<uint4*>(vs + r * kStride + c16 * 16);
                vd[0] = make_uint4(v0.x, v0.y, v1.x, v1.y);
                vd[1] = make_uint4(v2.x, v2.y, v3.x, v3.y);
            }
        } else {
            // Coalesced 16-byte loads of K and V tiles: 32 rows x 32 uint4 = 1024 uint4s (4 per thread).
            const uint16_t* kc = static_cast<const uint16_t*>(kv.k);
            const uint16_t* vc = static_cast<const uint16_t*>(kv.v);
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int i = tid + iter * kThreads;
                const int r = i >> 5, c8 = i & 31;
                const int row_id = rows[r];
                uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
                if (row_id >= 0) {
                    kw = __ldg(reinterpret_cast<const uint4*>(kc + (size_t) row_id * kDim) + c8);
                    vw = __ldg(reinterpret_cast<const uint4*>(vc + (size_t) row_id * kDim) + c8);
                }
                *reinterpret_cast<uint4*>(ks + r * kStride + c8 * 8) = kw;
                *reinterpret_cast<uint4*>(vs + r * kStride + c8 * 8) = vw;
            }
        }
        __syncthreads();

        // Phase 1: S = Q * K^T (16 heads x 32 keys) on BF16 tensor cores; warps 0..3 handle 8 keys each.
        if (warp < 4) {
            float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
            const int k_warp = warp * 8;
            if constexpr (I8) {
                // per group: Q times the codes, then the key's scale (columns 2 tq, 2 tq + 1 are keys)
#pragma unroll
                for (int gr = 0; gr < kGroups; ++gr) {
                    float gacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int kk = gr * kKvGroup; kk < (gr + 1) * kKvGroup; kk += 16) {
                        uint32_t a[4], b0, b1;
                        ldmatrix_x4(a, qs + (lane & 15) * kStride + kk + ((lane >> 4) & 1) * 8);
                        ldmatrix_x2(b0, b1, ks + (k_warp + (lane & 7)) * kStride + kk + ((lane >> 3) & 1) * 8);
                        mma_bf16(gacc, a, b0, b1);
                    }
                    const float s0 = ksc[k_warp + 2 * tq][gr], s1 = ksc[k_warp + 2 * tq + 1][gr];
                    s_acc[0] = fmaf(gacc[0], s0, s_acc[0]);
                    s_acc[1] = fmaf(gacc[1], s1, s_acc[1]);
                    s_acc[2] = fmaf(gacc[2], s0, s_acc[2]);
                    s_acc[3] = fmaf(gacc[3], s1, s_acc[3]);
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < kDim; kk += 16) {
                    uint32_t a[4], b0, b1;
                    ldmatrix_x4(a, qs + (lane & 15) * kStride + kk + ((lane >> 4) & 1) * 8);
                    ldmatrix_x2(b0, b1, ks + (k_warp + (lane & 7)) * kStride + kk + ((lane >> 3) & 1) * 8);
                    mma_bf16(s_acc, a, b0, b1);
                }
            }
            sc[g * (kTile + 4) + k_warp + 2 * tq] = s_acc[0];
            sc[g * (kTile + 4) + k_warp + 2 * tq + 1] = s_acc[1];
            sc[(g + 8) * (kTile + 4) + k_warp + 2 * tq] = s_acc[2];
            sc[(g + 8) * (kTile + 4) + k_warp + 2 * tq + 1] = s_acc[3];
        }
        __syncthreads();

        // Phase 2: online softmax (each warp owns 2 heads and writes P back to sc).
        const bool valid = rows[lane] >= 0;
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = warp * 2 + hi;
            const float s = valid ? sc[h * (kTile + 4) + lane] : -INFINITY;
            const float m_old = sm_m[h];
            const float m_new = fmaxf(m_old, warp_max(s));
            const float alpha = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
            const float p = valid ? expf(s - m_new) : 0.f;
            const float l_tile = warp_sum(p);
            sc[h * (kTile + 4) + lane] = p;
            if (lane == 0) {
                sm_m[h] = m_new;
                sm_l[h] = fmaf(sm_l[h], alpha, l_tile);
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        // Phase 3: P * V on BF16 tensor cores (each warp owns 32 cols = 4 N8 tiles, one scale group gr = warp >> 1).
        const float a0 = s_alpha[g], a1 = s_alpha[g + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] *= a0;
            acc[nt][1] *= a0;
            acc[nt][2] *= a1;
            acc[nt][3] *= a1;
        }
#pragma unroll
        for (int kk = 0; kk < kTile; kk += 16) {
            const int k0 = kk + 2 * tq, k1 = k0 + 8;
            float s0 = 1.f, s1 = 1.f, s2 = 1.f, s3 = 1.f;
            if constexpr (I8) {
                s0 = vsc[k0][gr];
                s1 = vsc[k0 + 1][gr];
                s2 = vsc[k1][gr];
                s3 = vsc[k1 + 1][gr];
            }
            const float* pr0 = sc + g * (kTile + 4);
            const float* pr1 = sc + (g + 8) * (kTile + 4);
            const float r00 = pr0[k0] * s0, r01 = pr0[k0 + 1] * s1;
            const float r10 = pr1[k0] * s0, r11 = pr1[k0 + 1] * s1;
            const float r20 = pr0[k1] * s2, r21 = pr0[k1 + 1] * s3;
            const float r30 = pr1[k1] * s2, r31 = pr1[k1 + 1] * s3;
            // Double-BF16 split of P*vsc gives ~16-bit mantissa precision on BF16 tensor cores.
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(r00, r01);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(r10, r11);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(r20, r21);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(r30, r31);
            const float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
            const float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
            const __nv_bfloat162 l0 = __floats2bfloat162_rn(r00 - f0.x, r01 - f0.y);
            const __nv_bfloat162 l1 = __floats2bfloat162_rn(r10 - f1.x, r11 - f1.y);
            const __nv_bfloat162 l2 = __floats2bfloat162_rn(r20 - f2.x, r21 - f2.y);
            const __nv_bfloat162 l3 = __floats2bfloat162_rn(r30 - f3.x, r31 - f3.y);
            uint32_t pa[4], pl[4];
            pa[0] = *reinterpret_cast<const uint32_t*>(&p0);
            pa[1] = *reinterpret_cast<const uint32_t*>(&p1);
            pa[2] = *reinterpret_cast<const uint32_t*>(&p2);
            pa[3] = *reinterpret_cast<const uint32_t*>(&p3);
            pl[0] = *reinterpret_cast<const uint32_t*>(&l0);
            pl[1] = *reinterpret_cast<const uint32_t*>(&l1);
            pl[2] = *reinterpret_cast<const uint32_t*>(&l2);
            pl[3] = *reinterpret_cast<const uint32_t*>(&l3);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, vs + (kk + (lane & 15)) * kStride + d_warp + nt * 8);
                mma_bf16(acc[nt], pa, vb0, vb1);
                mma_bf16(acc[nt], pl, vb0, vb1);
            }
        }
        __syncthreads();
    }

    if (splits == 1) {
        const float inv0 = sm_l[g] > 0.f ? 1.0f / sm_l[g] : 0.f;
        const float inv1 = sm_l[g + 8] > 0.f ? 1.0f / sm_l[g + 8] : 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = d_warp + nt * 8 + 2 * tq;
            out[((size_t) t * kHeads + g) * kDim + c] = bf16r_hw(acc[nt][0] * inv0);
            out[((size_t) t * kHeads + g) * kDim + c + 1] = bf16r_hw(acc[nt][1] * inv0);
            out[((size_t) t * kHeads + g + 8) * kDim + c] = bf16r_hw(acc[nt][2] * inv1);
            out[((size_t) t * kHeads + g + 8) * kDim + c + 1] = bf16r_hw(acc[nt][3] * inv1);
        }
        return;
    }

    if (tid < kHeads) {
        const size_t slot = ((size_t) t * splits + sp) * kHeads + tid;
        pm[slot] = sm_m[tid];
        pl[slot] = sm_l[tid];
    }
    const size_t s0 = ((size_t) t * splits + sp) * kHeads + g;
    const size_t s1 = ((size_t) t * splits + sp) * kHeads + g + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c = d_warp + nt * 8 + 2 * tq;
        *reinterpret_cast<float2*>(pacc + s0 * kDim + c) = make_float2(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<float2*>(pacc + s1 * kDim + c) = make_float2(acc[nt][2], acc[nt][3]);
    }
}

__global__ void __launch_bounds__(512) merge_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                                    const float* __restrict__ pacc, int splits,
                                                    float* __restrict__ out) {
    constexpr int kLaneDims = kDim / 32;  // 8
    const int t = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float big = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) big = fmaxf(big, pm[((size_t) t * splits + sp) * kHeads + h]);
    float l = 0.f, acc[kLaneDims];
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) acc[i] = 0.f;
    if (big > -INFINITY) {
        for (int sp = 0; sp < splits; ++sp) {
            const size_t slot = ((size_t) t * splits + sp) * kHeads + h;
            const float w = expf(pm[slot] - big);
            l = fmaf(pl[slot], w, l);
            const float4* ap4 = reinterpret_cast<const float4*>(pacc + slot * kDim + lane * kLaneDims);
            const float4 a0 = ap4[0], a1 = ap4[1];
            acc[0] = fmaf(a0.x, w, acc[0]);
            acc[1] = fmaf(a0.y, w, acc[1]);
            acc[2] = fmaf(a0.z, w, acc[2]);
            acc[3] = fmaf(a0.w, w, acc[3]);
            acc[4] = fmaf(a1.x, w, acc[4]);
            acc[5] = fmaf(a1.y, w, acc[5]);
            acc[6] = fmaf(a1.z, w, acc[6]);
            acc[7] = fmaf(a1.w, w, acc[7]);
        }
    }
    float* op = out + ((size_t) t * kHeads + h) * kDim + lane * kLaneDims;
    const float inv = l > 0.f ? 1.0f / l : 0.f;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) op[i] = bf16r_hw(acc[i] * inv);
}

}  // namespace

size_t sparse_mqa_ws_floats(int topk, int n_tokens) {
    const int splits = splits_for(topk);
    if (splits == 1) return 0;
    return (size_t) n_tokens * splits * kHeads * (kDim + 2);
}

namespace {

template <bool I8>
void run(const AttnDims& d, const float* q, const KvSrc& kv, const int32_t* idx, int topk, float* out, int n_tokens,
         float* ws, void* stream) {
    if (d.heads != kHeads || d.dim != kDim)
        throw std::runtime_error("mistral5 sparse_mqa: the kernel is built for 16 heads of 256");
    if (n_tokens <= 0) return;
    const int splits = splits_for(topk);
    if (splits > 1 && ws == nullptr) throw std::runtime_error("mistral5 sparse_mqa: workspace missing");
    const int tiles = (topk + kTile - 1) / kTile;
    const int chunk = ((tiles + splits - 1) / splits) * kTile;
    const size_t slots = (size_t) n_tokens * splits * kHeads;
    float* pm = ws;
    float* pl = ws ? ws + slots : nullptr;
    float* pacc = ws ? ws + 2 * slots : nullptr;
    cudaFuncSetAttribute(partial_kernel<I8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes());
    partial_kernel<I8><<<dim3(n_tokens, splits), kThreads, smem_bytes(), as_stream(stream)>>>(
        q, kv, idx, topk, d.scale, splits, chunk, out, pm, pl, pacc);
    check_launch("sparse_mqa partial");
    if (splits > 1) {
        merge_kernel<<<n_tokens, kHeads * 32, 0, as_stream(stream)>>>(pm, pl, pacc, splits, out);
        check_launch("sparse_mqa merge");
    }
    finish("sparse_mqa", stream);
}

}  // namespace

void sparse_mqa(const AttnDims& d, const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* idx, int topk,
                float* out, int n_tokens, float* ws, void* stream) {
    run<false>(d, q, KvSrc{kc, vc, nullptr, nullptr}, idx, topk, out, n_tokens, ws, stream);
}

void sparse_mqa_int8(const AttnDims& d, const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq,
                     const uint16_t* vs, const int32_t* idx, int topk, float* out, int n_tokens, float* ws, void* stream) {
    run<true>(d, q, KvSrc{kq, vq, ks, vs}, idx, topk, out, n_tokens, ws, stream);
}

}  // namespace basalt::models::mistral5
