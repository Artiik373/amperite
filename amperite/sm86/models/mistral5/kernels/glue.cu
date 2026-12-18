// Small row kernels the Mistral 5 forward needs between the large ones: embedding gather, bf16 rounding, K/V cache stores.
#include "basalt/models/mistral5/kernels.hpp"

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

__global__ void gather_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens, float* __restrict__ out,
                              int hidden) {
    const uint16_t* row = table + (size_t) tokens[blockIdx.x] * hidden;
    float* dst = out + (size_t) blockIdx.x * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) dst[i] = bf16_to_f32(row[i]);
}

__global__ void count_kernel(const int32_t* __restrict__ ids, int n, uint32_t* __restrict__ heat) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(heat + ids[i], 1u);
}

// One block a row; sums in double, as the host loop this follows, so the order of the partial sums does not show in the result.
__global__ void layernorm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, int n,
                                 float eps, float* __restrict__ out) {
    __shared__ double red[kThreads / 32];
    __shared__ double stat[2];
    const float* r = x + (size_t) blockIdx.x * n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    auto block_sum = [&](double v) {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        double t = 0;
        for (int i = 0; i < kThreads / 32; ++i) t += red[i];
        __syncthreads();
        return t;
    };
    double s = 0;
    for (int i = threadIdx.x; i < n; i += kThreads) s += r[i];
    const double mean = block_sum(s) / n;
    double q = 0;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const double d = (double) r[i] - mean;
        q += d * d;
    }
    const double inv = 1.0 / sqrt(block_sum(q) / n + (double) eps);
    float* d = out + (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += kThreads) d[i] = (float) (((double) r[i] - mean) * inv * (double) w[i] + (double) b[i]);
}

__global__ void round_kernel(float* __restrict__ x, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = bf16r(x[i]);
}

__global__ void store_kernel(const float* __restrict__ k, const float* __restrict__ v, uint16_t* __restrict__ kc,
                             uint16_t* __restrict__ vc, int pos0, int dim) {
    const size_t dst = (size_t) (pos0 + blockIdx.x) * dim, src = (size_t) blockIdx.x * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        kc[dst + i] = (uint16_t) (f32_bits(bf16r(k[src + i])) >> 16);
        vc[dst + i] = (uint16_t) (f32_bits(bf16r(v[src + i])) >> 16);
    }
}

}  // namespace

void embed_gather(const uint16_t* table, const int32_t* tokens, float* out, int n_tokens, int hidden, void* stream) {
    if (n_tokens <= 0) return;
    gather_kernel<<<n_tokens, kThreads, 0, as_stream(stream)>>>(table, tokens, out, hidden);
    finish("embed_gather", stream);
}

void count_experts(const int32_t* ids, int n, uint32_t* heat, void* stream) {
    count_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, (cudaStream_t) stream>>>(ids, n, heat);
    finish("count_experts", stream);
}

void layernorm_rows(const float* x, const float* w, const float* b, int n_rows, int n, float eps, float* out, void* stream) {
    if (n_rows <= 0) return;
    layernorm_kernel<<<n_rows, kThreads, 0, as_stream(stream)>>>(x, w, b, n, eps, out);
    finish("layernorm_rows", stream);
}

void round_bf16(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + kThreads - 1) / kThreads < 4096 ? (n + kThreads - 1) / kThreads : 4096);
    round_kernel<<<blocks, kThreads, 0, as_stream(stream)>>>(x, n);
    finish("round_bf16", stream);
}

void kv_store(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int pos0, int n_tokens, int dim, void* stream) {
    if (n_tokens <= 0) return;
    store_kernel<<<n_tokens, kThreads, 0, as_stream(stream)>>>(k, v, kc, vc, pos0, dim);
    finish("kv_store", stream);
}

}  // namespace basalt::models::mistral5
