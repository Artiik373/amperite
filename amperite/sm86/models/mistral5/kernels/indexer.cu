// The DSA indexer: E4M3 quantisation of q and k, the logits over the cached keys, and the exact top-k.
//
// logit(s) = sum_h wq[h] * relu(q8_h . k8_s) * kscale_s, with q8 and k8 the E4M3 codes decoded. The chosen positions come out
// in ascending position order, so the attention that reads them sums in a fixed order.
#include "basalt/models/mistral5/kernels.hpp"

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kDim = 128;
constexpr int kHeads = 4;

__device__ __forceinline__ float block_max128(float v, float* red) {
    v = warp_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = red[0];
    for (int i = 1; i < (int) (blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    return m;
}

__global__ void __launch_bounds__(kDim) q_prep_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                       uint8_t* __restrict__ q8, float* __restrict__ wq, int heads,
                                                       float weights_scale) {
    __shared__ float red[8];
    const size_t vec = blockIdx.x;  // token * heads + head
    const float v = q[vec * kDim + threadIdx.x];
    const float amax = block_max128(fabsf(v), red);
    const float scale = ue8m0_scale(amax);
    const float s = fminf(fmaxf(v * (1.0f / scale), -448.0f), 448.0f);
    q8[vec * kDim + threadIdx.x] = e4m3_encode(s);
    if (threadIdx.x == 0) wq[vec] = w[vec] * scale * weights_scale;
    (void) heads;
}

__global__ void __launch_bounds__(kDim)
k_write_kernel(const float* __restrict__ k, const uint16_t* __restrict__ ln_w, const uint16_t* __restrict__ ln_b,
               uint8_t* __restrict__ codes, float* __restrict__ scales, int pos0, float eps) {
    __shared__ float red[8];
    const int t = blockIdx.x, i = threadIdx.x;
    const float x = k[(size_t) t * kDim + i];
    const float mean = block_sum(x, red) / (float) kDim;
    const float dx = x - mean;
    const float var = block_sum(dx * dx, red) / (float) kDim;
    const float rstd = rsqrtf(var + eps);
    const float n = bf16r(dx * rstd * bf16_to_f32(ln_w[i]) + bf16_to_f32(ln_b[i]));
    const float amax = block_max128(fabsf(n), red);
    const float scale = ue8m0_scale(amax);
    const float s = fminf(fmaxf(n * (1.0f / scale), -448.0f), 448.0f);
    codes[(size_t) (pos0 + t) * kDim + i] = e4m3_encode(s);
    if (i == 0) scales[pos0 + t] = scale;
}

__global__ void __launch_bounds__(256)
logits_kernel(const uint8_t* __restrict__ q8, const float* __restrict__ wq, const uint8_t* __restrict__ codes,
              const float* __restrict__ scales, int pos0, float* __restrict__ logits, int ctx_max) {
    __shared__ float qf[kHeads * kDim];
    __shared__ float lut[256];
    __shared__ float wqs[kHeads];
    const int t = blockIdx.y;
    const int n = pos0 + t + 1;
    const int s0 = blockIdx.x * 256;
    if (s0 >= n) return;
    lut[threadIdx.x] = e4m3_decode((uint8_t) threadIdx.x);
    __syncthreads();
    for (int i = threadIdx.x; i < kHeads * kDim; i += 256) qf[i] = lut[q8[(size_t) t * kHeads * kDim + i]];
    if (threadIdx.x < kHeads) wqs[threadIdx.x] = wq[(size_t) t * kHeads + threadIdx.x];
    __syncthreads();
    const int s = s0 + threadIdx.x;
    if (s >= n) return;
    float dot[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) dot[h] = 0.f;
    const uint4* kr = reinterpret_cast<const uint4*>(codes + (size_t) s * kDim);
#pragma unroll 2
    for (int c = 0; c < kDim / 16; ++c) {
        const uint4 pk = kr[c];
        float kv[16];
        const uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
        for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int b = 0; b < 4; ++b) kv[w * 4 + b] = lut[(words[w] >> (8 * b)) & 0xFFu];
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            float a = dot[h];
#pragma unroll
            for (int i = 0; i < 16; ++i) a = fmaf(qf[h * kDim + c * 16 + i], kv[i], a);
            dot[h] = a;
        }
    }
    float logit = 0.f;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) logit = fmaf(wqs[h], fmaxf(dot[h], 0.0f), logit);
    logits[(size_t) t * ctx_max + s] = logit * scales[s];
}

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = f32_bits(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive prefix count of `flag` over the block, and the block's total. wsum: 32 ints.
__device__ __forceinline__ int block_scan(bool flag, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const uint32_t m = __ballot_sync(0xffffffffu, flag);
    const int pre = __popc(m & ((1u << lane) - 1u));
    __syncthreads();
    if (lane == 0) wsum[w] = __popc(m);
    __syncthreads();
    int base = 0, tot = 0;
    for (int i = 0; i < nw; ++i) {
        if (i < w) base += wsum[i];
        tot += wsum[i];
    }
    total = tot;
    return base + pre;
}

__global__ void __launch_bounds__(1024)
select_kernel(const float* __restrict__ logits, int ctx_max, int pos0, int topk, int32_t* __restrict__ idx) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_remaining;
    __shared__ int wsum[32];
    __shared__ int s_taken_eq, s_out;
    const int t = blockIdx.x;
    const int n = pos0 + t + 1;
    const float* row = logits + (size_t) t * ctx_max;
    int32_t* out = idx + (size_t) t * topk;
    if (n <= topk) {
        for (int i = threadIdx.x; i < topk; i += blockDim.x) out[i] = i < n ? i : -1;
        return;
    }
    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_remaining = topk;
        s_taken_eq = 0;
        s_out = 0;
    }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t k = order_key(row[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int rem = s_remaining, bin = 0;
            for (int b = 255; b >= 0; --b) {
                if ((int) hist[b] >= rem) {
                    bin = b;
                    break;
                }
                rem -= (int) hist[b];
            }
            s_remaining = rem;
            s_prefix = prefix | ((unsigned) bin << shift);
            s_mask = mask | (0xFFu << shift);
        }
        __syncthreads();
    }
    const unsigned thr = s_prefix;
    const int eq_want = s_remaining;  // how many of the keys equal to thr are taken (the first by position)
    for (int base = 0; base < n; base += blockDim.x) {
        const int i = base + threadIdx.x;
        uint32_t k = 0;
        if (i < n) k = order_key(row[i]);
        const bool gt = i < n && k > thr;
        const bool eq = i < n && k == thr;
        int eq_total;
        const int eq_pre = block_scan(eq, wsum, eq_total);
        const bool take_eq = eq && (s_taken_eq + eq_pre) < eq_want;
        int sel_total;
        const int sel_pre = block_scan(gt || take_eq, wsum, sel_total);
        if (gt || take_eq) out[s_out + sel_pre] = i;
        __syncthreads();
        if (threadIdx.x == 0) {
            s_taken_eq += eq_total;
            s_out += sel_total;
        }
        __syncthreads();
    }
}

void check_dims(const IndexDims& d) {
    if (d.dim != kDim || d.heads != kHeads)
        throw std::runtime_error("mistral5 indexer: the kernels are built for 4 heads of 128");
}

}  // namespace

void index_q_prep(const IndexDims& d, const float* q, const float* w, uint8_t* q8, float* wq, int n_tokens, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    const float ws = (1.0f / sqrtf((float) d.dim)) * (1.0f / sqrtf((float) d.heads));
    q_prep_kernel<<<n_tokens * d.heads, kDim, 0, as_stream(stream)>>>(q, w, q8, wq, d.heads, ws);
    finish("index_q_prep", stream);
}

void index_k_write(const IndexDims& d, const float* k, const uint16_t* ln_w, const uint16_t* ln_b, uint8_t* k_codes,
                   float* k_scale, int pos0, int n_tokens, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    k_write_kernel<<<n_tokens, kDim, 0, as_stream(stream)>>>(k, ln_w, ln_b, k_codes, k_scale, pos0, d.eps);
    finish("index_k_write", stream);
}

void index_topk(const IndexDims& d, const uint8_t* q8, const float* wq, const uint8_t* k_codes, const float* k_scale,
                int pos0, int n_tokens, float* logits, int ctx_max, int32_t* idx, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    const int ctx = pos0 + n_tokens;
    if (ctx_max < ctx) throw std::runtime_error("mistral5 index_topk: ctx_max is below pos0 + n_tokens");
    if (ctx > d.topk) {
        const dim3 grid((ctx + 255) / 256, n_tokens);
        logits_kernel<<<grid, 256, 0, as_stream(stream)>>>(q8, wq, k_codes, k_scale, pos0, logits, ctx_max);
        check_launch("index_topk logits");
    }
    select_kernel<<<n_tokens, 1024, 0, as_stream(stream)>>>(logits, ctx_max, pos0, d.topk, idx);
    finish("index_topk", stream);
}

}  // namespace basalt::models::mistral5
