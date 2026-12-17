// Mistral 5's three-stream residual: the embedding broadcast, the fused write + read + RMSNorm, and the elementwise
// clamped squared ReLU. One block a token; the result for a token does not depend on T.
#include "basalt/models/mistral5/kernels.hpp"

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxStreams = 4;

__global__ void __launch_bounds__(kThreads) broadcast_kernel(const float* __restrict__ x, float* __restrict__ streams,
                                                              int hidden, int n_streams) {
    const float* xr = x + (size_t) blockIdx.x * hidden;
    float* row = streams + (size_t) blockIdx.x * hidden * n_streams;
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
        const float v = xr[i];
        for (int s = 0; s < n_streams; ++s) row[(size_t) s * hidden + i] = v;
    }
}

struct ReadArgs {
    const uint16_t* read_logit;
    const uint16_t* norm_w;
    float* out;
};

// Normalise the bf16-rounded mix held in `mix` and store it. red: 32 floats.
__device__ void norm_store(const float* __restrict__ mix, const ReadArgs& r, int t, int hidden, float eps, float* red) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < hidden; i += kThreads) ss = fmaf(mix[i], mix[i], ss);
    const float tot = block_sum(ss, red);
    const float inv = rsqrtf(tot / (float) hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += kThreads)
        r.out[(size_t) t * hidden + i] = bf16r(mix[i] * inv * bf16_to_f32(r.norm_w[i]));
}

__global__ void __launch_bounds__(kThreads)
write_read_kernel(float* __restrict__ streams, const float* __restrict__ update, const float* __restrict__ extra,
                  const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit, ReadArgs r1,
                  ReadArgs r2, bool has_write, bool has_r2, int hidden, int n_streams, float max_forget, float eps) {
    extern __shared__ float smem[];
    float* mix1 = smem;
    float* mix2 = smem + hidden;
    __shared__ float red[32];
    __shared__ float wr[kMaxStreams], ret[kMaxStreams], f1[kMaxStreams], f2[kMaxStreams];
    const int t = blockIdx.x;
    if (threadIdx.x < n_streams) {
        const int s = threadIdx.x;
        if (has_write) {
            wr[s] = sigmoidf(bf16_to_f32(write_logit[s])) * 2.0f;
            ret[s] = fmaf(sigmoidf(-bf16_to_f32(retention_logit[s])), -max_forget, 1.0f);
        }
        f1[s] = bf16r(sigmoidf(bf16_to_f32(r1.read_logit[s])));
        if (has_r2) f2[s] = bf16r(sigmoidf(bf16_to_f32(r2.read_logit[s])));
    }
    __syncthreads();
    float* row = streams + (size_t) t * hidden * n_streams;
    for (int i = threadIdx.x; i < hidden; i += kThreads) {
        float u = 0.f;
        if (has_write) {
            u = update[(size_t) t * hidden + i];
            if (extra != nullptr) u += extra[(size_t) t * hidden + i];
        }
        float m1 = 0.f, m2 = 0.f;
        for (int s = 0; s < n_streams; ++s) {
            float x = row[(size_t) s * hidden + i];
            if (has_write) {
                x = bf16r(fmaf(u, wr[s], x * ret[s]));
                row[(size_t) s * hidden + i] = x;
            }
            m1 = fmaf(f1[s], x, m1);
            if (has_r2) m2 = fmaf(f2[s], x, m2);
        }
        mix1[i] = bf16r(m1);
        if (has_r2) mix2[i] = bf16r(m2);
    }
    __syncthreads();
    norm_store(mix1, r1, t, hidden, eps, red);
    if (has_r2) norm_store(mix2, r2, t, hidden, eps, red);
}

__global__ void __launch_bounds__(256) relu2_kernel(const float* __restrict__ x, float* __restrict__ out, int64_t n,
                                                     float scale, bool round_mid) {
    const float inv = 1.0f / scale;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        float c = scale * tanhf(x[i] * inv);
        if (round_mid) c = bf16r(c);
        c = fmaxf(c, 0.0f);
        out[i] = bf16r(c * c);
    }
}

}  // namespace

void wide_broadcast(const float* x, float* streams, int n_tokens, const WideDims& d, void* stream) {
    if (n_tokens <= 0) return;
    broadcast_kernel<<<n_tokens, kThreads, 0, as_stream(stream)>>>(x, streams, d.hidden, d.streams);
    finish("wide_broadcast", stream);
}

void wide_write_read(const WideDims& d, int n_tokens, float* streams, const WideWrite* write, const WideRead& read1,
                     const WideRead* read2, void* stream) {
    if (n_tokens <= 0) return;
    if (d.streams > kMaxStreams) throw std::runtime_error("mistral5 wide_write_read: too many streams");
    const ReadArgs a1{read1.read_logit, read1.norm_w, read1.out};
    const ReadArgs a2 = read2 ? ReadArgs{read2->read_logit, read2->norm_w, read2->out} : a1;
    const size_t smem = (size_t) (read2 ? 2 : 1) * d.hidden * sizeof(float);
    write_read_kernel<<<n_tokens, kThreads, smem, as_stream(stream)>>>(
        streams, write ? write->update : nullptr, write ? write->extra : nullptr, write ? write->write_logit : nullptr,
        write ? write->retention_logit : nullptr, a1, a2, write != nullptr, read2 != nullptr, d.hidden, d.streams,
        d.max_forget, d.eps);
    finish("wide_write_read", stream);
}

void clamped_relu2(const float* x, float* out, int64_t n, float scale, bool round_mid, void* stream) {
    if (n <= 0) return;
    const int64_t blocks = (n + 255) / 256;
    relu2_kernel<<<(unsigned) (blocks < 4096 ? blocks : 4096), 256, 0, as_stream(stream)>>>(x, out, n, scale, round_mid);
    finish("clamped_relu2", stream);
}

}  // namespace basalt::models::mistral5
