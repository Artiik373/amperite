// Mistral 5's three-stream residual: the embedding broadcast, the fused write + read + RMSNorm, and the elementwise
// clamped squared ReLU. One block a token; the result for a token does not depend on T.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxStreams = 4;

__device__ __forceinline__ float bf16r_hw(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float4 bf16r4_hw(float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    const float2 a = __bfloat1622float2(lo);
    const float2 b = __bfloat1622float2(hi);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 load_bf16x4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(bits_f32(u.x << 16), bits_f32(u.x & 0xFFFF0000u),
                       bits_f32(u.y << 16), bits_f32(u.y & 0xFFFF0000u));
}

__global__ void __launch_bounds__(kThreads) broadcast_kernel(const float* __restrict__ x, float* __restrict__ streams,
                                                              int hidden, int n_streams) {
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * hidden);
    float4* row = reinterpret_cast<float4*>(streams + (size_t) blockIdx.x * hidden * n_streams);
    const int h4 = hidden >> 2;
    for (int i = threadIdx.x; i < h4; i += kThreads) {
        const float4 v = xr[i];
        for (int s = 0; s < n_streams; ++s) row[(size_t) s * h4 + i] = v;
    }
}

struct ReadArgs {
    const uint16_t* read_logit;
    const uint16_t* norm_w;
    float* out;
};

__device__ __forceinline__ void store_bf16x4(uint16_t* p, float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&lo);
    u.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(p) = u;
}

__global__ void __launch_bounds__(kThreads) broadcast_b16_kernel(const float* __restrict__ x, uint16_t* __restrict__ streams,
                                                                  int hidden, int n_streams) {
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * hidden);
    uint16_t* row = streams + (size_t) blockIdx.x * hidden * n_streams;
    const int h4 = hidden >> 2;
    for (int i = threadIdx.x; i < h4; i += kThreads) {
        const float4 v = xr[i];
        for (int s = 0; s < n_streams; ++s) store_bf16x4(row + (size_t) s * hidden + i * 4, v);
    }
}

template <int kVecs, bool kHasWrite, bool kHasR2>
__global__ void __launch_bounds__(kThreads)
write_read_reg_b16_kernel(uint16_t* __restrict__ streams, const float* __restrict__ update, const float* __restrict__ extra,
                          const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit,
                          ReadArgs r1, ReadArgs r2, int n_streams, float max_forget, float eps) {
    constexpr int kHidden = kVecs * kThreads * 4;
    __shared__ float red[32];
    __shared__ float wr[kMaxStreams], ret[kMaxStreams], f1[kMaxStreams], f2[kMaxStreams];
    const int t = blockIdx.x;
    if (threadIdx.x < n_streams) {
        const int s = threadIdx.x;
        if constexpr (kHasWrite) {
            wr[s] = sigmoidf(bf16_to_f32(write_logit[s])) * 2.0f;
            ret[s] = fmaf(sigmoidf(-bf16_to_f32(retention_logit[s])), -max_forget, 1.0f);
        }
        f1[s] = bf16r_hw(sigmoidf(bf16_to_f32(r1.read_logit[s])));
        if constexpr (kHasR2) f2[s] = bf16r_hw(sigmoidf(bf16_to_f32(r2.read_logit[s])));
    }
    __syncthreads();

    uint16_t* row = streams + (size_t) t * kHidden * n_streams;
    const float4* upd4 = kHasWrite ? reinterpret_cast<const float4*>(update + (size_t) t * kHidden) : nullptr;
    const float4* ext4 = (kHasWrite && extra != nullptr) ? reinterpret_cast<const float4*>(extra + (size_t) t * kHidden) : nullptr;

    float4 m1[kVecs], m2[kVecs];
    float ss1 = 0.f, ss2 = 0.f;
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int idx = threadIdx.x + v * kThreads;
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (kHasWrite) {
            u = upd4[idx];
            if (ext4 != nullptr) {
                const float4 e = ext4[idx];
                u.x += e.x; u.y += e.y; u.z += e.z; u.w += e.w;
            }
        }
        float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s >= n_streams) break;
            float4 x = load_bf16x4(row + (size_t) s * kHidden + idx * 4);
            if constexpr (kHasWrite) {
                x.x = bf16r_hw(fmaf(u.x, wr[s], x.x * ret[s]));
                x.y = bf16r_hw(fmaf(u.y, wr[s], x.y * ret[s]));
                x.z = bf16r_hw(fmaf(u.z, wr[s], x.z * ret[s]));
                x.w = bf16r_hw(fmaf(u.w, wr[s], x.w * ret[s]));
                store_bf16x4(row + (size_t) s * kHidden + idx * 4, x);
            }
            const float c1 = f1[s];
            a1.x = fmaf(c1, x.x, a1.x);
            a1.y = fmaf(c1, x.y, a1.y);
            a1.z = fmaf(c1, x.z, a1.z);
            a1.w = fmaf(c1, x.w, a1.w);
            if constexpr (kHasR2) {
                const float c2 = f2[s];
                a2.x = fmaf(c2, x.x, a2.x);
                a2.y = fmaf(c2, x.y, a2.y);
                a2.z = fmaf(c2, x.z, a2.z);
                a2.w = fmaf(c2, x.w, a2.w);
            }
        }
        for (int s = 3; s < n_streams; ++s) {
            float4 x = load_bf16x4(row + (size_t) s * kHidden + idx * 4);
            if constexpr (kHasWrite) {
                x.x = bf16r_hw(fmaf(u.x, wr[s], x.x * ret[s]));
                x.y = bf16r_hw(fmaf(u.y, wr[s], x.y * ret[s]));
                x.z = bf16r_hw(fmaf(u.z, wr[s], x.z * ret[s]));
                x.w = bf16r_hw(fmaf(u.w, wr[s], x.w * ret[s]));
                store_bf16x4(row + (size_t) s * kHidden + idx * 4, x);
            }
            const float c1 = f1[s];
            a1.x = fmaf(c1, x.x, a1.x);
            a1.y = fmaf(c1, x.y, a1.y);
            a1.z = fmaf(c1, x.z, a1.z);
            a1.w = fmaf(c1, x.w, a1.w);
            if constexpr (kHasR2) {
                const float c2 = f2[s];
                a2.x = fmaf(c2, x.x, a2.x);
                a2.y = fmaf(c2, x.y, a2.y);
                a2.z = fmaf(c2, x.z, a2.z);
                a2.w = fmaf(c2, x.w, a2.w);
            }
        }
        m1[v] = bf16r4_hw(a1);
        ss1 = fmaf(m1[v].x, m1[v].x, fmaf(m1[v].y, m1[v].y, fmaf(m1[v].z, m1[v].z, fmaf(m1[v].w, m1[v].w, ss1))));
        if constexpr (kHasR2) {
            m2[v] = bf16r4_hw(a2);
            if (r2.norm_w != nullptr)
                ss2 = fmaf(m2[v].x, m2[v].x, fmaf(m2[v].y, m2[v].y, fmaf(m2[v].z, m2[v].z, fmaf(m2[v].w, m2[v].w, ss2))));
        }
    }

    const float inv1 = rsqrtf(block_sum(ss1, red) / (float) kHidden + eps);
    float4* out1 = reinterpret_cast<float4*>(r1.out + (size_t) t * kHidden);
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int idx = threadIdx.x + v * kThreads;
        const float4 w = load_bf16x4(r1.norm_w + idx * 4);
        out1[idx] = bf16r4_hw(make_float4(m1[v].x * inv1 * w.x, m1[v].y * inv1 * w.y,
                                          m1[v].z * inv1 * w.z, m1[v].w * inv1 * w.w));
    }
    if constexpr (kHasR2) {
        float4* out2 = reinterpret_cast<float4*>(r2.out + (size_t) t * kHidden);
        if (r2.norm_w != nullptr) {
            const float inv2 = rsqrtf(block_sum(ss2, red) / (float) kHidden + eps);
#pragma unroll
            for (int v = 0; v < kVecs; ++v) {
                const int idx = threadIdx.x + v * kThreads;
                const float4 w = load_bf16x4(r2.norm_w + idx * 4);
                out2[idx] = bf16r4_hw(make_float4(m2[v].x * inv2 * w.x, m2[v].y * inv2 * w.y,
                                                  m2[v].z * inv2 * w.z, m2[v].w * inv2 * w.w));
            }
        } else {
#pragma unroll
            for (int v = 0; v < kVecs; ++v) {
                const int idx = threadIdx.x + v * kThreads;
                out2[idx] = m2[v];
            }
        }
    }
}

// Fast path for hidden == 3072 (3 float4 per thread in registers, zero shared memory for mix).
template <int kVecs, bool kHasWrite, bool kHasR2>
__global__ void __launch_bounds__(kThreads)
write_read_reg_kernel(float* __restrict__ streams, const float* __restrict__ update, const float* __restrict__ extra,
                      const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ retention_logit, ReadArgs r1,
                      ReadArgs r2, int n_streams, float max_forget, float eps) {
    constexpr int kHidden = kVecs * kThreads * 4;
    constexpr int kH4 = kHidden / 4;
    __shared__ float red[32];
    __shared__ float wr[kMaxStreams], ret[kMaxStreams], f1[kMaxStreams], f2[kMaxStreams];
    const int t = blockIdx.x;
    if (threadIdx.x < n_streams) {
        const int s = threadIdx.x;
        if constexpr (kHasWrite) {
            wr[s] = sigmoidf(bf16_to_f32(write_logit[s])) * 2.0f;
            ret[s] = fmaf(sigmoidf(-bf16_to_f32(retention_logit[s])), -max_forget, 1.0f);
        }
        f1[s] = bf16r_hw(sigmoidf(bf16_to_f32(r1.read_logit[s])));
        if constexpr (kHasR2) f2[s] = bf16r_hw(sigmoidf(bf16_to_f32(r2.read_logit[s])));
    }
    __syncthreads();

    float4* row = reinterpret_cast<float4*>(streams + (size_t) t * kHidden * n_streams);
    const float4* upd4 = kHasWrite ? reinterpret_cast<const float4*>(update + (size_t) t * kHidden) : nullptr;
    const float4* ext4 = (kHasWrite && extra != nullptr) ? reinterpret_cast<const float4*>(extra + (size_t) t * kHidden) : nullptr;

    float4 m1[kVecs], m2[kVecs];
    float ss1 = 0.f, ss2 = 0.f;
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int idx = threadIdx.x + v * kThreads;
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (kHasWrite) {
            u = upd4[idx];
            if (ext4 != nullptr) {
                const float4 e = ext4[idx];
                u.x += e.x; u.y += e.y; u.z += e.z; u.w += e.w;
            }
        }
        float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s >= n_streams) break;
            float4 x = row[(size_t) s * kH4 + idx];
            if constexpr (kHasWrite) {
                x.x = bf16r_hw(fmaf(u.x, wr[s], x.x * ret[s]));
                x.y = bf16r_hw(fmaf(u.y, wr[s], x.y * ret[s]));
                x.z = bf16r_hw(fmaf(u.z, wr[s], x.z * ret[s]));
                x.w = bf16r_hw(fmaf(u.w, wr[s], x.w * ret[s]));
                row[(size_t) s * kH4 + idx] = x;
            }
            const float c1 = f1[s];
            a1.x = fmaf(c1, x.x, a1.x);
            a1.y = fmaf(c1, x.y, a1.y);
            a1.z = fmaf(c1, x.z, a1.z);
            a1.w = fmaf(c1, x.w, a1.w);
            if constexpr (kHasR2) {
                const float c2 = f2[s];
                a2.x = fmaf(c2, x.x, a2.x);
                a2.y = fmaf(c2, x.y, a2.y);
                a2.z = fmaf(c2, x.z, a2.z);
                a2.w = fmaf(c2, x.w, a2.w);
            }
        }
        for (int s = 3; s < n_streams; ++s) {
            float4 x = row[(size_t) s * kH4 + idx];
            if constexpr (kHasWrite) {
                x.x = bf16r_hw(fmaf(u.x, wr[s], x.x * ret[s]));
                x.y = bf16r_hw(fmaf(u.y, wr[s], x.y * ret[s]));
                x.z = bf16r_hw(fmaf(u.z, wr[s], x.z * ret[s]));
                x.w = bf16r_hw(fmaf(u.w, wr[s], x.w * ret[s]));
                row[(size_t) s * kH4 + idx] = x;
            }
            const float c1 = f1[s];
            a1.x = fmaf(c1, x.x, a1.x);
            a1.y = fmaf(c1, x.y, a1.y);
            a1.z = fmaf(c1, x.z, a1.z);
            a1.w = fmaf(c1, x.w, a1.w);
            if constexpr (kHasR2) {
                const float c2 = f2[s];
                a2.x = fmaf(c2, x.x, a2.x);
                a2.y = fmaf(c2, x.y, a2.y);
                a2.z = fmaf(c2, x.z, a2.z);
                a2.w = fmaf(c2, x.w, a2.w);
            }
        }
        m1[v] = bf16r4_hw(a1);
        ss1 = fmaf(m1[v].x, m1[v].x, fmaf(m1[v].y, m1[v].y, fmaf(m1[v].z, m1[v].z, fmaf(m1[v].w, m1[v].w, ss1))));
        if constexpr (kHasR2) {
            m2[v] = bf16r4_hw(a2);
            if (r2.norm_w != nullptr)
                ss2 = fmaf(m2[v].x, m2[v].x, fmaf(m2[v].y, m2[v].y, fmaf(m2[v].z, m2[v].z, fmaf(m2[v].w, m2[v].w, ss2))));
        }
    }

    const float inv1 = rsqrtf(block_sum(ss1, red) / (float) kHidden + eps);
    float4* out1 = reinterpret_cast<float4*>(r1.out + (size_t) t * kHidden);
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int idx = threadIdx.x + v * kThreads;
        const float4 w = load_bf16x4(r1.norm_w + idx * 4);
        out1[idx] = bf16r4_hw(make_float4(m1[v].x * inv1 * w.x, m1[v].y * inv1 * w.y,
                                          m1[v].z * inv1 * w.z, m1[v].w * inv1 * w.w));
    }
    if constexpr (kHasR2) {
        float4* out2 = reinterpret_cast<float4*>(r2.out + (size_t) t * kHidden);
        if (r2.norm_w != nullptr) {
            const float inv2 = rsqrtf(block_sum(ss2, red) / (float) kHidden + eps);
#pragma unroll
            for (int v = 0; v < kVecs; ++v) {
                const int idx = threadIdx.x + v * kThreads;
                const float4 w = load_bf16x4(r2.norm_w + idx * 4);
                out2[idx] = bf16r4_hw(make_float4(m2[v].x * inv2 * w.x, m2[v].y * inv2 * w.y,
                                                  m2[v].z * inv2 * w.z, m2[v].w * inv2 * w.w));
            }
        } else {
#pragma unroll
            for (int v = 0; v < kVecs; ++v) {
                const int idx = threadIdx.x + v * kThreads;
                out2[idx] = m2[v];
            }
        }
    }
}

// Generic fallback for non-3072 hidden sizes.
__device__ void norm_store(const float* __restrict__ mix, const ReadArgs& r, int t, int hidden, float eps, float* red) {
    if (r.norm_w == nullptr) {
        for (int i = threadIdx.x; i < hidden; i += kThreads) r.out[(size_t) t * hidden + i] = mix[i];
        return;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < hidden; i += kThreads) ss = fmaf(mix[i], mix[i], ss);
    const float tot = block_sum(ss, red);
    const float inv = rsqrtf(tot / (float) hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += kThreads)
        r.out[(size_t) t * hidden + i] = bf16r_hw(mix[i] * inv * bf16_to_f32(r.norm_w[i]));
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
        f1[s] = bf16r_hw(sigmoidf(bf16_to_f32(r1.read_logit[s])));
        if (has_r2) f2[s] = bf16r_hw(sigmoidf(bf16_to_f32(r2.read_logit[s])));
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
                x = bf16r_hw(fmaf(u, wr[s], x * ret[s]));
                row[(size_t) s * hidden + i] = x;
            }
            m1 = fmaf(f1[s], x, m1);
            if (has_r2) m2 = fmaf(f2[s], x, m2);
        }
        mix1[i] = bf16r_hw(m1);
        if (has_r2) mix2[i] = bf16r_hw(m2);
    }
    __syncthreads();
    norm_store(mix1, r1, t, hidden, eps, red);
    if (has_r2) norm_store(mix2, r2, t, hidden, eps, red);
}

__global__ void __launch_bounds__(256) relu2_vec4_kernel(const float4* __restrict__ x, float4* __restrict__ out, int64_t n4,
                                                          float scale, bool round_mid) {
    const float inv = 1.0f / scale;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = x[i];
        auto act = [&](float a) {
            float c = scale * tanhf(a * inv);
            if (round_mid) c = bf16r_hw(c);
            c = fmaxf(c, 0.0f);
            return bf16r_hw(c * c);
        };
        out[i] = make_float4(act(v.x), act(v.y), act(v.z), act(v.w));
    }
}

__global__ void __launch_bounds__(256) relu2_kernel(const float* __restrict__ x, float* __restrict__ out, int64_t n,
                                                     float scale, bool round_mid) {
    const float inv = 1.0f / scale;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        float c = scale * tanhf(x[i] * inv);
        if (round_mid) c = bf16r_hw(c);
        c = fmaxf(c, 0.0f);
        out[i] = bf16r_hw(c * c);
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
    const bool hw = write != nullptr, hr2 = read2 != nullptr;
    if (d.hidden == 3072) {
        if (hw && hr2)
            write_read_reg_kernel<3, true, true><<<n_tokens, kThreads, 0, as_stream(stream)>>>(
                streams, write->update, write->extra, write->write_logit, write->retention_logit, a1, a2,
                d.streams, d.max_forget, d.eps);
        else if (hw)
            write_read_reg_kernel<3, true, false><<<n_tokens, kThreads, 0, as_stream(stream)>>>(
                streams, write->update, write->extra, write->write_logit, write->retention_logit, a1, a2,
                d.streams, d.max_forget, d.eps);
        else if (hr2)
            write_read_reg_kernel<3, false, true><<<n_tokens, kThreads, 0, as_stream(stream)>>>(
                streams, nullptr, nullptr, nullptr, nullptr, a1, a2, d.streams, d.max_forget, d.eps);
        else
            write_read_reg_kernel<3, false, false><<<n_tokens, kThreads, 0, as_stream(stream)>>>(
                streams, nullptr, nullptr, nullptr, nullptr, a1, a2, d.streams, d.max_forget, d.eps);
        finish("wide_write_read", stream);
        return;
    }
    const size_t smem = (size_t) (hr2 ? 2 : 1) * d.hidden * sizeof(float);
    write_read_kernel<<<n_tokens, kThreads, smem, as_stream(stream)>>>(
        streams, hw ? write->update : nullptr, hw ? write->extra : nullptr, hw ? write->write_logit : nullptr,
        hw ? write->retention_logit : nullptr, a1, a2, hw, hr2, d.hidden, d.streams, d.max_forget, d.eps);
    finish("wide_write_read", stream);
}

void wide_broadcast_b16(const float* x, uint16_t* streams, int n_tokens, const WideDims& d, void* stream) {
    if (n_tokens <= 0) return;
    broadcast_b16_kernel<<<n_tokens, kThreads, 0, as_stream(stream)>>>(x, streams, d.hidden, d.streams);
    finish("wide_broadcast_b16", stream);
}

void wide_write_read_b16(const WideDims& d, int n_tokens, uint16_t* streams, const WideWrite* write,
                         const WideRead& read1, const WideRead* read2, void* stream) {
    if (n_tokens <= 0) return;
    if (d.streams > kMaxStreams) throw std::runtime_error("mistral5 wide_write_read_b16: too many streams");
    if (d.hidden != 3072) throw std::runtime_error("mistral5 wide_write_read_b16: hidden must be 3072");
    const ReadArgs a1{read1.read_logit, read1.norm_w, read1.out};
    const ReadArgs a2 = read2 ? ReadArgs{read2->read_logit, read2->norm_w, read2->out} : a1;
    const bool hw = write != nullptr, hr2 = read2 != nullptr;
    if (hw && hr2)
        write_read_reg_b16_kernel<3, true, true><<<n_tokens, kThreads, 0, as_stream(stream)>>>(
            streams, write->update, write->extra, write->write_logit, write->retention_logit, a1, a2,
            d.streams, d.max_forget, d.eps);
    else if (hw)
        write_read_reg_b16_kernel<3, true, false><<<n_tokens, kThreads, 0, as_stream(stream)>>>(
            streams, write->update, write->extra, write->write_logit, write->retention_logit, a1, a2,
            d.streams, d.max_forget, d.eps);
    else if (hr2)
        write_read_reg_b16_kernel<3, false, true><<<n_tokens, kThreads, 0, as_stream(stream)>>>(
            streams, nullptr, nullptr, nullptr, nullptr, a1, a2, d.streams, d.max_forget, d.eps);
    else
        write_read_reg_b16_kernel<3, false, false><<<n_tokens, kThreads, 0, as_stream(stream)>>>(
            streams, nullptr, nullptr, nullptr, nullptr, a1, a2, d.streams, d.max_forget, d.eps);
    finish("wide_write_read_b16", stream);
}

void clamped_relu2(const float* x, float* out, int64_t n, float scale, bool round_mid, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
        const int64_t n4 = n >> 2;
        const int64_t blocks = (n4 + 255) / 256;
        relu2_vec4_kernel<<<(unsigned) (blocks < 4096 ? blocks : 4096), 256, 0, as_stream(stream)>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n4, scale, round_mid);
        finish("clamped_relu2", stream);
        return;
    }
    const int64_t blocks = (n + 255) / 256;
    relu2_kernel<<<(unsigned) (blocks < 4096 ? blocks : 4096), 256, 0, as_stream(stream)>>>(x, out, n, scale, round_mid);
    finish("clamped_relu2", stream);
}

}  // namespace basalt::models::mistral5
