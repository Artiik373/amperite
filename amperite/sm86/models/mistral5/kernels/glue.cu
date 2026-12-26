// Small row kernels the Mistral 5 forward needs between the large ones: embedding gather, bf16 rounding, K/V cache stores.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads)
gather_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens, float* __restrict__ out,
              int hidden) {
    const uint16_t* row = table + (size_t) tokens[blockIdx.x] * hidden;
    float* dst = out + (size_t) blockIdx.x * hidden;
    const int h4 = hidden >> 2;
    const uint2* src4 = reinterpret_cast<const uint2*>(row);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    // Batch up to 4 uint2 loads per thread before storing to hide host-memory latency.
    int i = threadIdx.x;
    for (; i + 3 * kThreads < h4; i += 4 * kThreads) {
        const uint2 u0 = src4[i];
        const uint2 u1 = src4[i + kThreads];
        const uint2 u2 = src4[i + 2 * kThreads];
        const uint2 u3 = src4[i + 3 * kThreads];
        dst4[i] = make_float4(bits_f32(u0.x << 16), bits_f32(u0.x & 0xFFFF0000u),
                              bits_f32(u0.y << 16), bits_f32(u0.y & 0xFFFF0000u));
        dst4[i + kThreads] = make_float4(bits_f32(u1.x << 16), bits_f32(u1.x & 0xFFFF0000u),
                                         bits_f32(u1.y << 16), bits_f32(u1.y & 0xFFFF0000u));
        dst4[i + 2 * kThreads] = make_float4(bits_f32(u2.x << 16), bits_f32(u2.x & 0xFFFF0000u),
                                             bits_f32(u2.y << 16), bits_f32(u2.y & 0xFFFF0000u));
        dst4[i + 3 * kThreads] = make_float4(bits_f32(u3.x << 16), bits_f32(u3.x & 0xFFFF0000u),
                                             bits_f32(u3.y << 16), bits_f32(u3.y & 0xFFFF0000u));
    }
    for (; i < h4; i += kThreads) {
        const uint2 u = src4[i];
        dst4[i] = make_float4(bits_f32(u.x << 16), bits_f32(u.x & 0xFFFF0000u),
                              bits_f32(u.y << 16), bits_f32(u.y & 0xFFFF0000u));
    }
    for (int j = (h4 << 2) + threadIdx.x; j < hidden; j += blockDim.x) dst[j] = bf16_to_f32(row[j]);
}

__global__ void count_kernel(const int32_t* __restrict__ ids, int n, uint32_t* __restrict__ heat) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(heat + ids[i], 1u);
}

// One block a row; vectorized float4 loads with double sums for exact parity against the CPU reference.
__global__ void __launch_bounds__(kThreads)
layernorm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, int n,
                 float eps, float* __restrict__ out) {
    __shared__ double red[kThreads / 32];
    const float* r = x + (size_t) blockIdx.x * n;
    float* d = out + (size_t) blockIdx.x * n;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    auto bsum = [&](double v) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        double t = 0.0;
#pragma unroll
        for (int i = 0; i < kThreads / 32; ++i) t += red[i];
        __syncthreads();
        return t;
    };
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(r);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        float4* d4 = reinterpret_cast<float4*>(d);
        double s = 0.0;
        for (int i = threadIdx.x; i < n4; i += kThreads) {
            const float4 v = r4[i];
            s += (double) v.x + (double) v.y + (double) v.z + (double) v.w;
        }
        const double mean = bsum(s) / (double) n;
        double q = 0.0;
        for (int i = threadIdx.x; i < n4; i += kThreads) {
            const float4 v = r4[i];
            const double dx = (double) v.x - mean, dy = (double) v.y - mean;
            const double dz = (double) v.z - mean, dw = (double) v.w - mean;
            q += dx * dx + dy * dy + dz * dz + dw * dw;
        }
        const double inv = 1.0 / sqrt(bsum(q) / (double) n + (double) eps);
        for (int i = threadIdx.x; i < n4; i += kThreads) {
            const float4 v = r4[i];
            const float4 wv = w4[i];
            const float4 bv = b4[i];
            d4[i] = make_float4((float) (((double) v.x - mean) * inv * (double) wv.x + (double) bv.x),
                                (float) (((double) v.y - mean) * inv * (double) wv.y + (double) bv.y),
                                (float) (((double) v.z - mean) * inv * (double) wv.z + (double) bv.z),
                                (float) (((double) v.w - mean) * inv * (double) wv.w + (double) bv.w));
        }
        return;
    }
    double s = 0.0;
    for (int i = threadIdx.x; i < n; i += kThreads) s += (double) r[i];
    const double mean = bsum(s) / (double) n;
    double q = 0.0;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const double df = (double) r[i] - mean;
        q += df * df;
    }
    const double inv = 1.0 / sqrt(bsum(q) / (double) n + (double) eps);
    for (int i = threadIdx.x; i < n; i += kThreads) d[i] = (float) (((double) r[i] - mean) * inv * (double) w[i] + (double) b[i]);
}

__global__ void __launch_bounds__(kThreads) round_vec4_kernel(float4* __restrict__ x, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = x[i];
        const float2 a = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
        const float2 b = __bfloat1622float2(__floats2bfloat162_rn(v.z, v.w));
        x[i] = make_float4(a.x, a.y, b.x, b.y);
    }
}

__global__ void __launch_bounds__(kThreads) round_kernel(float* __restrict__ x, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = __bfloat162float(__float2bfloat16_rn(x[i]));
}

__global__ void __launch_bounds__(kThreads)
store_kernel(const float* __restrict__ k, const float* __restrict__ v, uint16_t* __restrict__ kc,
             uint16_t* __restrict__ vc, int pos0, int dim) {
    const size_t dst = (size_t) (pos0 + blockIdx.x) * dim, src = (size_t) blockIdx.x * dim;
    const int d4 = dim >> 2;
    const float4* k4 = reinterpret_cast<const float4*>(k + src);
    const float4* v4 = reinterpret_cast<const float4*>(v + src);
    uint2* kc4 = reinterpret_cast<uint2*>(kc + dst);
    uint2* vc4 = reinterpret_cast<uint2*>(vc + dst);
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 kv = k4[i], vv = v4[i];
        const __nv_bfloat162 k0 = __floats2bfloat162_rn(kv.x, kv.y), k1 = __floats2bfloat162_rn(kv.z, kv.w);
        const __nv_bfloat162 v0 = __floats2bfloat162_rn(vv.x, vv.y), v1 = __floats2bfloat162_rn(vv.z, vv.w);
        kc4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&k0), *reinterpret_cast<const uint32_t*>(&k1));
        vc4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&v0), *reinterpret_cast<const uint32_t*>(&v1));
    }
    for (int i = (d4 << 2) + threadIdx.x; i < dim; i += blockDim.x) {
        const __nv_bfloat16 kb = __float2bfloat16_rn(k[src + i]);
        const __nv_bfloat16 vb = __float2bfloat16_rn(v[src + i]);
        kc[dst + i] = *reinterpret_cast<const uint16_t*>(&kb);
        vc[dst + i] = *reinterpret_cast<const uint16_t*>(&vb);
    }
}

// One warp per group of kKvGroup channels, two per lane; one block per token.
__device__ __forceinline__ void store_group_int8(const float* __restrict__ x, int8_t* __restrict__ q, uint16_t* __restrict__ sc,
                                                 int lane) {
    const float2 xv = reinterpret_cast<const float2*>(x)[lane];
    const float a = __bfloat162float(__float2bfloat16_rn(xv.x)), b = __bfloat162float(__float2bfloat16_rn(xv.y));
    float m = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const __half h = __float2half_rn(m / 127.f);
    const float s = __half2float(h);
    const int qa = s > 0.f ? max(-127, min(127, __float2int_rn(a / s))) : 0;
    const int qb = s > 0.f ? max(-127, min(127, __float2int_rn(b / s))) : 0;
    reinterpret_cast<char2*>(q)[lane] = make_char2((signed char) qa, (signed char) qb);
    if (lane == 0) *sc = __half_as_ushort(h);
}

__global__ void store_int8_kernel(const float* __restrict__ k, const float* __restrict__ v, int8_t* __restrict__ kq,
                                  uint16_t* __restrict__ ks, int8_t* __restrict__ vq, uint16_t* __restrict__ vs, int pos0,
                                  int dim) {
    const int gi = threadIdx.x >> 5, lane = threadIdx.x & 31, groups = dim / kKvGroup;
    const size_t src = (size_t) blockIdx.x * dim + (size_t) gi * kKvGroup;
    const size_t row = (size_t) (pos0 + blockIdx.x);
    const size_t dst = row * dim + (size_t) gi * kKvGroup, sdst = row * groups + gi;
    store_group_int8(k + src, kq + dst, ks + sdst, lane);
    store_group_int8(v + src, vq + dst, vs + sdst, lane);
}

__global__ void __launch_bounds__(kThreads)
moe_d2h_signal_kernel(const int32_t* __restrict__ ids, const float* __restrict__ rw, const float* __restrict__ lat,
                      int np, int lat_floats, int32_t* __restrict__ h_ids, float* __restrict__ h_rw,
                      float* __restrict__ h_lat, uint32_t* __restrict__ h_flag, uint32_t* __restrict__ d_seq) {
    const int tid = threadIdx.x;
    if (tid < np) {
        h_ids[tid] = ids[tid];
        h_rw[tid] = rw[tid];
    }
    const int n4 = lat_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(lat);
    float4* dst4 = reinterpret_cast<float4*>(h_lat);
    for (int i = tid; i < n4; i += kThreads) dst4[i] = src4[i];
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t next = *d_seq + 1u;
        *d_seq = next;
        *reinterpret_cast<volatile uint32_t*>(h_flag) = next;
    }
}

// One block: the ids to mapped host memory, then the flag (after a system-scope fence).
__global__ void __launch_bounds__(1024)
ids_d2h_signal_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ h_ids, uint32_t* __restrict__ h_flag,
                      uint32_t* __restrict__ d_seq) {
    const int n4 = n >> 2;
    const int4* src4 = reinterpret_cast<const int4*>(ids);
    int4* dst4 = reinterpret_cast<int4*>(h_ids);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    for (int i = n4 * 4 + threadIdx.x; i < n; i += blockDim.x) h_ids[i] = ids[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t next = *d_seq + 1u;
        *d_seq = next;
        *reinterpret_cast<volatile uint32_t*>(h_flag) = next;
    }
}

__global__ void __launch_bounds__(1024)
pick_prob_signal_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ pick,
                        int32_t* __restrict__ h_pick, float* __restrict__ h_prob, uint32_t* __restrict__ h_flag,
                        uint32_t* __restrict__ d_seq) {
    __shared__ float part[32];
    const int tok = pick[0];
    const float m = logits[tok];
    float s = 0.f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(logits[i] - m);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int w = 0; w < 32; ++w) tot += part[w];
        h_pick[0] = tok;
        h_prob[0] = 1.f / tot;
        __threadfence_system();
        const uint32_t next = *d_seq + 1u;
        *d_seq = next;
        *reinterpret_cast<volatile uint32_t*>(h_flag) = next;
    }
}

__global__ void __launch_bounds__(1)
pick_d2h_signal_kernel(const int32_t* __restrict__ pick, int32_t* __restrict__ h_pick,
                       uint32_t* __restrict__ h_flag, uint32_t* __restrict__ d_seq) {
    h_pick[0] = pick[0];
    __threadfence_system();
    const uint32_t next = *d_seq + 1u;
    *d_seq = next;
    *reinterpret_cast<volatile uint32_t*>(h_flag) = next;
}

}  // namespace

__global__ void __launch_bounds__(256)
gather_rows_bytes_kernel(const uint8_t* __restrict__ src, size_t src_stride, const int32_t* __restrict__ ids,
                         uint8_t* __restrict__ dst, size_t row_bytes) {
    const int r = blockIdx.x;
    const uint8_t* s = src + (size_t) ids[r] * src_stride;
    uint8_t* d = dst + (size_t) r * row_bytes;
    if ((row_bytes & 3u) == 0 && (src_stride & 3u) == 0 && (reinterpret_cast<uintptr_t>(s) & 3u) == 0 &&
        (reinterpret_cast<uintptr_t>(d) & 3u) == 0) {
        const size_t n4 = row_bytes >> 2;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(s);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(d);
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
        return;
    }
    for (size_t i = threadIdx.x; i < row_bytes; i += blockDim.x) d[i] = s[i];
}

__global__ void __launch_bounds__(1024)
pick_prob_map_signal_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ map,
                            int32_t* __restrict__ h_pick, float* __restrict__ h_prob, uint32_t* __restrict__ h_flag,
                            uint32_t* __restrict__ d_seq) {
    __shared__ float best_val[32];
    __shared__ int best_idx[32];
    __shared__ float part[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float bv = -__int_as_float(0x7f800000);
    int bi = 0x7fffffff;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        const float v = logits[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        best_val[warp] = bv;
        best_idx[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float v = -__int_as_float(0x7f800000);
        int idx = 0x7fffffff;
        for (int w = 0; w < 32; ++w)
            if (best_val[w] > v || (best_val[w] == v && best_idx[w] < idx)) {
                v = best_val[w];
                idx = best_idx[w];
            }
        best_val[0] = v;
        best_idx[0] = idx;
    }
    __syncthreads();
    const float m = best_val[0];
    const int pick = best_idx[0];
    float s = 0.f;
    for (int i = tid; i < n_vocab; i += blockDim.x) s += __expf(logits[i] - m);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 32; ++w) tot += part[w];
        h_pick[0] = map ? map[pick] : pick;
        h_prob[0] = tot > 0.f ? 1.f / tot : 0.f;
        __threadfence_system();
        const uint32_t next = *d_seq + 1u;
        *d_seq = next;
        *reinterpret_cast<volatile uint32_t*>(h_flag) = next;
    }
}

__global__ void __launch_bounds__(256)
gather_rows_flat_kernel(const float* __restrict__ src, const int32_t* __restrict__ ids, float* __restrict__ dst,
                        int width) {
    const int r = blockIdx.x;
    const int t = ids[r];
    const float4* s4 = reinterpret_cast<const float4*>(src + (size_t) t * width);
    float4* d4 = reinterpret_cast<float4*>(dst + (size_t) r * width);
    const int w4 = width >> 2;
    for (int i = threadIdx.x; i < w4; i += blockDim.x) d4[i] = s4[i];
}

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

void gather_rows_flat(const float* src, const int32_t* ids, float* dst, int n_rows, int width, void* stream) {
    if (n_rows <= 0) return;
    gather_rows_flat_kernel<<<n_rows, 256, 0, as_stream(stream)>>>(src, ids, dst, width);
    finish("gather_rows_flat", stream);
}

void round_bf16(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        const int64_t n4 = n >> 2;
        const int blocks = (int) ((n4 + kThreads - 1) / kThreads < 4096 ? (n4 + kThreads - 1) / kThreads : 4096);
        round_vec4_kernel<<<blocks, kThreads, 0, as_stream(stream)>>>(reinterpret_cast<float4*>(x), n4);
        finish("round_bf16", stream);
        return;
    }
    const int blocks = (int) ((n + kThreads - 1) / kThreads < 4096 ? (n + kThreads - 1) / kThreads : 4096);
    round_kernel<<<blocks, kThreads, 0, as_stream(stream)>>>(x, n);
    finish("round_bf16", stream);
}

void kv_store(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int pos0, int n_tokens, int dim, void* stream) {
    if (n_tokens <= 0) return;
    store_kernel<<<n_tokens, kThreads, 0, as_stream(stream)>>>(k, v, kc, vc, pos0, dim);
    finish("kv_store", stream);
}

void kv_store_int8(const float* k, const float* v, int8_t* kq, uint16_t* ks, int8_t* vq, uint16_t* vs, int pos0,
                   int n_tokens, int dim, void* stream) {
    if (n_tokens <= 0) return;
    if (dim % kKvGroup || dim / kKvGroup > 32) throw std::runtime_error("mistral5 kv_store_int8: dim must be 64 .. 2048 in steps of 64");
    store_int8_kernel<<<n_tokens, dim / kKvGroup * 32, 0, as_stream(stream)>>>(k, v, kq, ks, vq, vs, pos0, dim);
    finish("kv_store_int8", stream);
}

void ids_d2h_signal(const int32_t* ids, int n, int32_t* h_ids_dev, uint32_t* h_flag_dev, uint32_t* d_seq, void* stream) {
    if (n <= 0) return;
    ids_d2h_signal_kernel<<<1, 1024, 0, as_stream(stream)>>>(ids, n, h_ids_dev, h_flag_dev, d_seq);
    finish("ids_d2h_signal", stream);
}

void moe_d2h_signal(const int32_t* ids, const float* rw, const float* lat, int np, int lat_floats,
                    int32_t* h_ids_dev, float* h_rw_dev, float* h_lat_dev, uint32_t* h_flag_dev, uint32_t* d_seq,
                    void* stream) {
    moe_d2h_signal_kernel<<<1, kThreads, 0, as_stream(stream)>>>(ids, rw, lat, np, lat_floats, h_ids_dev, h_rw_dev,
                                                                  h_lat_dev, h_flag_dev, d_seq);
    finish("moe_d2h_signal", stream);
}

void pick_prob_d2h_signal(const float* logits, int n_vocab, const int32_t* pick, int32_t* h_pick_dev, float* h_prob_dev,
                          uint32_t* h_flag_dev, uint32_t* d_seq, void* stream) {
    pick_prob_signal_kernel<<<1, 1024, 0, as_stream(stream)>>>(logits, n_vocab, pick, h_pick_dev, h_prob_dev, h_flag_dev,
                                                              d_seq);
    finish("pick_prob_d2h_signal", stream);
}

void pick_prob_map_d2h_signal(const float* logits, int n_vocab, const int32_t* map, int32_t* h_pick_dev, float* h_prob_dev,
                              uint32_t* h_flag_dev, uint32_t* d_seq, void* stream) {
    pick_prob_map_signal_kernel<<<1, 1024, 0, as_stream(stream)>>>(logits, n_vocab, map, h_pick_dev, h_prob_dev, h_flag_dev,
                                                                  d_seq);
    finish("pick_prob_map_d2h_signal", stream);
}

void gather_rows_bytes(const void* src, size_t src_stride, const int32_t* ids, void* dst, int n_rows, size_t row_bytes,
                       void* stream) {
    if (n_rows <= 0 || row_bytes == 0) return;
    gather_rows_bytes_kernel<<<n_rows, kThreads, 0, as_stream(stream)>>>(
        static_cast<const uint8_t*>(src), src_stride, ids, static_cast<uint8_t*>(dst), row_bytes);
    finish("gather_rows_bytes", stream);
}

void pick_d2h_signal(const int32_t* pick, int32_t* h_pick_dev, uint32_t* h_flag_dev, uint32_t* d_seq, void* stream) {
    pick_d2h_signal_kernel<<<1, 1, 0, as_stream(stream)>>>(pick, h_pick_dev, h_flag_dev, d_seq);
    finish("pick_d2h_signal", stream);
}

}  // namespace basalt::models::mistral5
