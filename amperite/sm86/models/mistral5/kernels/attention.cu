// One-KV-head attention over an index list, no rope: the 16 query heads of a token share each gathered key and value row.
// One block a token, one warp a head; an online softmax over tiles of 32 rows.
#include "basalt/models/mistral5/kernels.hpp"

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kDim = 256;
constexpr int kHeads = 16;
constexpr int kTile = 32;
constexpr int kLaneDims = kDim / 32;  // 8

__global__ void __launch_bounds__(kHeads * 32)
attn_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
            const int32_t* __restrict__ idx, int topk, float scale, float* __restrict__ out) {
    extern __shared__ uint4 tiles[];  // K rows then V rows, kTile x kDim bf16 each
    uint4* ktile = tiles;
    uint4* vtile = tiles + kTile * kDim / 8;
    __shared__ int rows[kTile];
    const int t = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int32_t* ir = idx + (size_t) t * topk;

    float qr[kLaneDims], acc[kLaneDims];
    const float* qp = q + ((size_t) t * kHeads + h) * kDim + lane * kLaneDims;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) {
        qr[i] = qp[i] * scale;
        acc[i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;

    for (int base = 0; base < topk; base += kTile) {
        if (threadIdx.x < kTile) rows[threadIdx.x] = base + (int) threadIdx.x < topk ? ir[base + threadIdx.x] : -1;
        __syncthreads();
        if (rows[0] < 0) break;  // the list is valid entries then -1: the block leaves here together
        for (int i = threadIdx.x; i < kTile * kDim / 8; i += blockDim.x) {
            const int r = i / (kDim / 8), c = i % (kDim / 8);
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (rows[r] >= 0) {
                kv = reinterpret_cast<const uint4*>(kc + (size_t) rows[r] * kDim)[c];
                vv = reinterpret_cast<const uint4*>(vc + (size_t) rows[r] * kDim)[c];
            }
            ktile[i] = kv;
            vtile[i] = vv;
        }
        __syncthreads();
        for (int j = 0; j < kTile; ++j) {
            if (rows[j] < 0) break;  // uniform: the same smem value in every thread
            const uint4 kw = ktile[j * (kDim / 8) + lane];
            const uint32_t kws[4] = {kw.x, kw.y, kw.z, kw.w};
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                s = fmaf(qr[2 * w], bits_f32(kws[w] << 16), s);
                s = fmaf(qr[2 * w + 1], bits_f32(kws[w] & 0xFFFF0000u), s);
            }
            s = warp_sum(s);
            const float m_new = fmaxf(m, s);
            const float alpha = expf(m - m_new);
            const float p = expf(s - m_new);
            l = l * alpha + p;
            const uint4 vw = vtile[j * (kDim / 8) + lane];
            const uint32_t vws[4] = {vw.x, vw.y, vw.z, vw.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                acc[2 * w] = fmaf(p, bits_f32(vws[w] << 16), acc[2 * w] * alpha);
                acc[2 * w + 1] = fmaf(p, bits_f32(vws[w] & 0xFFFF0000u), acc[2 * w + 1] * alpha);
            }
            m = m_new;
        }
        __syncthreads();
    }
    float* op = out + ((size_t) t * kHeads + h) * kDim + lane * kLaneDims;
    const float inv = l > 0.f ? 1.0f / l : 0.f;
#pragma unroll
    for (int i = 0; i < kLaneDims; ++i) op[i] = bf16r(acc[i] * inv);
}

}  // namespace

void sparse_mqa(const AttnDims& d, const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* idx, int topk,
                float* out, int n_tokens, void* stream) {
    if (d.heads != kHeads || d.dim != kDim)
        throw std::runtime_error("mistral5 sparse_mqa: the kernel is built for 16 heads of 256");
    if (n_tokens <= 0) return;
    const size_t smem = 2 * (size_t) kTile * kDim * sizeof(uint16_t);
    attn_kernel<<<n_tokens, kHeads * 32, smem, as_stream(stream)>>>(q, kc, vc, idx, topk, d.scale, out);
    finish("sparse_mqa", stream);
}

}  // namespace basalt::models::mistral5
