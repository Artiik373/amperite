// One-KV-head attention over an index list, no rope: the 16 query heads of a token share each gathered key and value row.
//
// The index list is cut into fixed ranges (a function of topk only, so a token's result does not depend on how many tokens
// run with it). Each block (4 warps, 128 threads) handles one token and one range over all 16 query heads: Q*K^T on BF16
// tensor cores (mma m16n8k16), online softmax in fp32, and P*V in full fp32 for reference-grade accuracy.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kDim = 256;
constexpr int kHeads = 16;
constexpr int kTile = 32;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;      // 256
constexpr int kStride = kDim + 8;          // 264 uint16 = 528 bytes (16B aligned, bank-conflict free)
constexpr int kSplits = 32;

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

__global__ void __launch_bounds__(kThreads, 2)
partial_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
               const int32_t* __restrict__ idx, int topk, float scale, int splits, int chunk, float* __restrict__ out,
               float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* ks = qs + kHeads * kStride;
    uint16_t* vs = ks + kTile * kStride;
    float* sc = reinterpret_cast<float*>(vs + kTile * kStride);
    __shared__ int rows[kTile];
    __shared__ float sm_m[kHeads], sm_l[kHeads];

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

    // Each warp owns 2 heads (hi = 0..1), each lane owns 8 output dimensions (lane * 8 .. lane * 8 + 7).
    float acc[2][8];
#pragma unroll
    for (int hi = 0; hi < 2; ++hi)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[hi][i] = 0.f;

    for (int base = begin; base < end; base += kTile) {
        if (tid < kTile) rows[tid] = base + tid < end ? ir[base + tid] : -1;
        __syncthreads();
        if (rows[0] < 0) break;

        // Coalesced 16-byte loads of K and V tiles: 32 rows x 32 uint4 = 1024 uint4s (4 per thread).
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int i = tid + iter * kThreads;
            const int r = i >> 5, c8 = i & 31;
            const int row_id = rows[r];
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (row_id >= 0) {
                kv = __ldg(reinterpret_cast<const uint4*>(kc + (size_t) row_id * kDim) + c8);
                vv = __ldg(reinterpret_cast<const uint4*>(vc + (size_t) row_id * kDim) + c8);
            }
            *reinterpret_cast<uint4*>(ks + r * kStride + c8 * 8) = kv;
            *reinterpret_cast<uint4*>(vs + r * kStride + c8 * 8) = vv;
        }
        __syncthreads();

        // Phase 1: S = Q * K^T (16 heads x 32 keys) on BF16 tensor cores; warps 0..3 handle 8 keys each.
        if (warp < 4) {
            float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
            const int k_warp = warp * 8;
#pragma unroll
            for (int kk = 0; kk < kDim; kk += 16) {
                uint32_t a[4], b0, b1;
                ldmatrix_x4(a, qs + (lane & 15) * kStride + kk + ((lane >> 4) & 1) * 8);
                ldmatrix_x2(b0, b1, ks + (k_warp + (lane & 7)) * kStride + kk + ((lane >> 3) & 1) * 8);
                mma_bf16(s_acc, a, b0, b1);
            }
            sc[g * (kTile + 4) + k_warp + 2 * tq] = s_acc[0];
            sc[g * (kTile + 4) + k_warp + 2 * tq + 1] = s_acc[1];
            sc[(g + 8) * (kTile + 4) + k_warp + 2 * tq] = s_acc[2];
            sc[(g + 8) * (kTile + 4) + k_warp + 2 * tq + 1] = s_acc[3];
        }
        __syncthreads();

        // Phase 2 & 3: online softmax + full fp32 P*V for this warp's 2 heads.
        const bool valid = rows[lane] >= 0;
        float p_reg[2];
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = warp * 2 + hi;
            const float s = valid ? sc[h * (kTile + 4) + lane] : -INFINITY;
            const float m_old = sm_m[h];
            const float m_new = fmaxf(m_old, warp_max(s));
            const float alpha = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
            const float p = valid ? expf(s - m_new) : 0.f;
            p_reg[hi] = p;
            const float l_tile = warp_sum(p);
            if (lane == 0) {
                sm_m[h] = m_new;
                sm_l[h] = fmaf(sm_l[h], alpha, l_tile);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[hi][i] *= alpha;
        }
        for (int j = 0; j < kTile; ++j) {
            if (rows[j] < 0) break;
            const uint4 vw = *reinterpret_cast<const uint4*>(vs + j * kStride + lane * 8);
            const float v0 = bits_f32(vw.x << 16), v1 = bits_f32(vw.x & 0xFFFF0000u);
            const float v2 = bits_f32(vw.y << 16), v3 = bits_f32(vw.y & 0xFFFF0000u);
            const float v4 = bits_f32(vw.z << 16), v5 = bits_f32(vw.z & 0xFFFF0000u);
            const float v6 = bits_f32(vw.w << 16), v7 = bits_f32(vw.w & 0xFFFF0000u);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const float pj = __shfl_sync(0xffffffffu, p_reg[hi], j);
                acc[hi][0] = fmaf(pj, v0, acc[hi][0]);
                acc[hi][1] = fmaf(pj, v1, acc[hi][1]);
                acc[hi][2] = fmaf(pj, v2, acc[hi][2]);
                acc[hi][3] = fmaf(pj, v3, acc[hi][3]);
                acc[hi][4] = fmaf(pj, v4, acc[hi][4]);
                acc[hi][5] = fmaf(pj, v5, acc[hi][5]);
                acc[hi][6] = fmaf(pj, v6, acc[hi][6]);
                acc[hi][7] = fmaf(pj, v7, acc[hi][7]);
            }
        }
        __syncthreads();
    }

    if (splits == 1) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = warp * 2 + hi;
            const float inv = sm_l[h] > 0.f ? 1.0f / sm_l[h] : 0.f;
            float* op = out + ((size_t) t * kHeads + h) * kDim + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) op[i] = bf16r_hw(acc[hi][i] * inv);
        }
        return;
    }

    if (tid < kHeads) {
        const size_t slot = ((size_t) t * splits + sp) * kHeads + tid;
        pm[slot] = sm_m[tid];
        pl[slot] = sm_l[tid];
    }
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        const int h = warp * 2 + hi;
        const size_t slot = ((size_t) t * splits + sp) * kHeads + h;
        float4* ap4 = reinterpret_cast<float4*>(pacc + slot * kDim + lane * 8);
        ap4[0] = make_float4(acc[hi][0], acc[hi][1], acc[hi][2], acc[hi][3]);
        ap4[1] = make_float4(acc[hi][4], acc[hi][5], acc[hi][6], acc[hi][7]);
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

void sparse_mqa(const AttnDims& d, const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* idx, int topk,
                float* out, int n_tokens, float* ws, void* stream) {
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
    cudaFuncSetAttribute(partial_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes());
    partial_kernel<<<dim3(n_tokens, splits), kThreads, smem_bytes(), as_stream(stream)>>>(
        q, kc, vc, idx, topk, d.scale, splits, chunk, out, pm, pl, pacc);
    check_launch("sparse_mqa partial");
    if (splits > 1) {
        merge_kernel<<<n_tokens, kHeads * 32, 0, as_stream(stream)>>>(pm, pl, pacc, splits, out);
        check_launch("sparse_mqa merge");
    }
    finish("sparse_mqa", stream);
}

}  // namespace basalt::models::mistral5
