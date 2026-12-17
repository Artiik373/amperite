// One-KV-head attention over an index list, no rope: the 16 query heads of a token share each gathered key and value row.
//
// The index list is cut into kSplits fixed ranges (a function of topk only, so a token's result does not depend on how many
// tokens run with it). A block takes one token and one range; a warp takes one head. Per tile of 32 rows each lane owns one key
// for the scores (no per-key reduction), then the warp reduces once for the tile max and sum and adds the 32 value rows with
// the lane owning 8 dimensions. A second kernel merges the ranges.
#include "basalt/models/mistral5/kernels.hpp"

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kDim = 256;
constexpr int kHeads = 16;
constexpr int kTile = 32;
constexpr int kLaneDims = kDim / 32;       // 8
constexpr int kKStride = kDim / 2 + 1;     // words a key row takes in smem: odd, so lane-per-row reads do not conflict
constexpr int kThreads = kHeads * 32;
constexpr int kSplits = 16;

constexpr size_t smem_bytes() {
    return (size_t) kHeads * kDim * sizeof(float) + (size_t) kTile * kKStride * 4 + (size_t) kTile * kDim * 2;
}

int splits_for(int topk) {
    const int tiles = (topk + kTile - 1) / kTile;
    return tiles < kSplits ? (tiles < 1 ? 1 : tiles) : kSplits;
}

__global__ void __launch_bounds__(kThreads)
partial_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
               const int32_t* __restrict__ idx, int topk, float scale, int splits, int chunk, float* __restrict__ out,
               float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* qs = reinterpret_cast<float*>(smem_raw);
    uint32_t* ks = reinterpret_cast<uint32_t*>(qs + kHeads * kDim);
    uint4* vs = reinterpret_cast<uint4*>(ks + kTile * kKStride);
    __shared__ int rows[kTile];
    const int t = blockIdx.x, sp = blockIdx.y, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int32_t* ir = idx + (size_t) t * topk;
    const int begin = sp * chunk, end = min(topk, begin + chunk);

    for (int i = threadIdx.x; i < kHeads * kDim; i += kThreads) qs[i] = q[(size_t) t * kHeads * kDim + i] * scale;

    float acc[kLaneDims];
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) acc[i] = 0.f;
    float m = -INFINITY, l = 0.f;

    for (int base = begin; base < end; base += kTile) {
        if (threadIdx.x < kTile) rows[threadIdx.x] = base + (int) threadIdx.x < end ? ir[base + threadIdx.x] : -1;
        __syncthreads();
        if (rows[0] < 0) break;  // entries are valid then -1: the whole block leaves here
        for (int i = threadIdx.x; i < kTile * (kDim / 2); i += kThreads) {
            const int r = i / (kDim / 2), c = i % (kDim / 2);
            ks[r * kKStride + c] = rows[r] >= 0 ? reinterpret_cast<const uint32_t*>(kc + (size_t) rows[r] * kDim)[c] : 0u;
        }
        for (int i = threadIdx.x; i < kTile * (kDim / 8); i += kThreads) {
            const int r = i / (kDim / 8), c = i % (kDim / 8);
            vs[i] = rows[r] >= 0 ? reinterpret_cast<const uint4*>(vc + (size_t) rows[r] * kDim)[c] : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const bool valid = rows[lane] >= 0;
        const float2* qh = reinterpret_cast<const float2*>(qs + h * kDim);
        const uint32_t* kr = ks + lane * kKStride;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll 8
        for (int w = 0; w < kDim / 2; ++w) {
            const uint32_t kw = kr[w];
            const float2 qv = qh[w];
            s0 = fmaf(qv.x, bits_f32(kw << 16), s0);
            s1 = fmaf(qv.y, bits_f32(kw & 0xFFFF0000u), s1);
        }
        const float s = valid ? s0 + s1 : -INFINITY;
        const float m_new = fmaxf(m, warp_max(s));
        const float alpha = expf(m - m_new);
        const float p = valid ? expf(s - m_new) : 0.f;
        l = fmaf(l, alpha, warp_sum(p));
#pragma unroll
        for (int i = 0; i < kLaneDims; ++i) acc[i] *= alpha;
        m = m_new;
        for (int j = 0; j < kTile; ++j) {
            if (rows[j] < 0) break;  // uniform: the same smem value in every thread
            const float pj = __shfl_sync(0xffffffffu, p, j);
            const uint4 vw = vs[j * (kDim / 8) + lane];
            const uint32_t vws[4] = {vw.x, vw.y, vw.z, vw.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                acc[2 * w] = fmaf(pj, bits_f32(vws[w] << 16), acc[2 * w]);
                acc[2 * w + 1] = fmaf(pj, bits_f32(vws[w] & 0xFFFF0000u), acc[2 * w + 1]);
            }
        }
        __syncthreads();
    }
    if (splits == 1) {
        float* op = out + ((size_t) t * kHeads + h) * kDim + lane * kLaneDims;
        const float inv = l > 0.f ? 1.0f / l : 0.f;
#pragma unroll
        for (int i = 0; i < kLaneDims; ++i) op[i] = bf16r(acc[i] * inv);
        return;
    }
    const size_t slot = ((size_t) t * splits + sp) * kHeads + h;
    if (lane == 0) {
        pm[slot] = m;
        pl[slot] = l;
    }
    float* ap = pacc + slot * kDim + lane * kLaneDims;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) ap[i] = acc[i];
}

__global__ void __launch_bounds__(kThreads) merge_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                                          const float* __restrict__ pacc, int splits,
                                                          float* __restrict__ out) {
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
            const float* ap = pacc + slot * kDim + lane * kLaneDims;
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) acc[i] = fmaf(ap[i], w, acc[i]);
        }
    }
    float* op = out + ((size_t) t * kHeads + h) * kDim + lane * kLaneDims;
    const float inv = l > 0.f ? 1.0f / l : 0.f;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) op[i] = bf16r(acc[i] * inv);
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
        merge_kernel<<<n_tokens, kThreads, 0, as_stream(stream)>>>(pm, pl, pacc, splits, out);
        check_launch("sparse_mqa merge");
    }
    finish("sparse_mqa", stream);
}

}  // namespace basalt::models::mistral5
