// Gated DeltaProduct: the causal conv + SiLU over q, k and v, and the Householder recurrence with its gated norm.
//
// The recurrence of a token, per value head h with state S [v_dim][k_dim]:
//   S *= exp(g);  for each of the hh updates j:  S += beta_j * (v_j - S k_j) k_j^T;   o = S q
// q and k are L2-normalised (+1e-6 inside the root) and q is scaled by k_dim^-0.5. g = -exp(A_log) softplus(decay + dt_bias),
// beta = sigmoid(logit). The output is rmsnorm(bf16(o) * silu(z)) * w over each head's v_dim values.
//
// Recurrence tiling: BV = 8 value rows per block (24 heads * 8 tiles = 192 blocks), 1 warp per value row (256 threads/block),
// 4 contiguous K elements (float4) per lane for coalesced 16-byte state loads/stores and full SM occupancy.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kKDim = 128, kVDim = 64, kHH = 3, kConv = 4;
constexpr int kBV = 8;              // value rows per block -> 24 * 8 = 192 blocks
constexpr int kThreads = kBV * 32;  // 256 threads: 1 warp per value row, 1 float4 per lane
constexpr int kConvChunk = 64;      // tokens per block of the conv

__device__ __forceinline__ float bf16r_hw(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float conv_input(const float* __restrict__ qkv, const float* __restrict__ hist, int channels,
                                            int c, int t) {
    return t < 0 ? hist[(size_t) c * (kConv - 1) + (kConv - 1 + t)] : qkv[(size_t) t * channels + c];
}

__global__ void __launch_bounds__(256)
conv_kernel(const float* __restrict__ qkv, const uint16_t* __restrict__ w, const float* __restrict__ hist_in,
            float* __restrict__ hist_out, int n_keep, float* __restrict__ y, int n_tokens, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t0 = blockIdx.y * kConvChunk;
    const int t1 = min(t0 + kConvChunk, n_tokens);
    const uint2 wu = __ldg(reinterpret_cast<const uint2*>(w + (size_t) c * kConv));
    const float w0 = bits_f32(wu.x << 16), w1 = bits_f32(wu.x & 0xFFFF0000u);
    const float w2 = bits_f32(wu.y << 16), w3 = bits_f32(wu.y & 0xFFFF0000u);
    float u0 = conv_input(qkv, hist_in, channels, c, t0 - 3);
    float u1 = conv_input(qkv, hist_in, channels, c, t0 - 2);
    float u2 = conv_input(qkv, hist_in, channels, c, t0 - 1);
    float nh0 = 0.f, nh1 = 0.f, nh2 = 0.f;
    const bool writes_hist = blockIdx.y == 0 && n_keep > 0;
    if (writes_hist) {
        nh0 = conv_input(qkv, hist_in, channels, c, n_keep - 3);
        nh1 = conv_input(qkv, hist_in, channels, c, n_keep - 2);
        nh2 = conv_input(qkv, hist_in, channels, c, n_keep - 1);
    }
    for (int t = t0; t < t1; ++t) {
        const float u3 = qkv[(size_t) t * channels + c];
        const float s = fmaf(w3, u3, fmaf(w2, u2, fmaf(w1, u1, w0 * u0)));
        y[(size_t) t * channels + c] = bf16r_hw(siluf(s));
        u0 = u1;
        u1 = u2;
        u2 = u3;
    }
    if (writes_hist) {
        float* ho = hist_out + (size_t) c * (kConv - 1);
        ho[0] = nh0;
        ho[1] = nh1;
        ho[2] = nh2;
    }
}

// T > 8 recurrence: 192 blocks (24 heads x 8 V-tiles), 4 warps/block (2 value rows per warp), 4-token tiling.
__global__ void __launch_bounds__(128)
recur_bv8_r2_kernel(const float* __restrict__ qkv, const float* __restrict__ db, const float* __restrict__ z,
                    const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
                    const float* __restrict__ state_in, float* __restrict__ state_out,
                    int n_keep, float* __restrict__ og_out, int n_tokens, int heads) {
    constexpr int kTile = 4;
    __shared__ float4 qs[kTile][kKDim / 4];
    __shared__ float4 ks[kTile][kHH][kKDim / 4];
    __shared__ float vs[kTile][kHH][kBV];
    __shared__ float bs[kTile][kHH];
    __shared__ float decay_s[kTile];

    const int h = blockIdx.x;
    const int v0 = blockIdx.y * kBV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = v0 + warp * 2;
    const int channels = heads * kKDim + heads * kHH * kKDim + heads * kHH * kVDim;
    const int out_dim = heads * kVDim;
    const int db_stride = heads + heads * kHH;
    const size_t k_off = (size_t) heads * kKDim, v_off = k_off + (size_t) heads * kHH * kKDim;

    float4 S0 = reinterpret_cast<const float4*>(state_in + ((size_t) h * kVDim + r0) * kKDim)[lane];
    float4 S1 = reinterpret_cast<const float4*>(state_in + ((size_t) h * kVDim + r0 + 1) * kKDim)[lane];
    if (n_keep == 0) {
        reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + r0) * kKDim)[lane] = S0;
        reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + r0 + 1) * kKDim)[lane] = S1;
    }

    const float a = expf(bf16_to_f32(a_log[h]));
    const float dtb = bf16_to_f32(dt_bias[h]);
    const float inv_sqrt_k = rsqrtf((float) kKDim);

    for (int t_base = 0; t_base < n_tokens; t_base += kTile) {
        const int tn = min(kTile, n_tokens - t_base);
        for (int tt = 0; tt < tn; ++tt) {
            const int t = t_base + tt;
            const float* qr = qkv + (size_t) t * channels;
            const float* src = warp == 0 ? qr + (size_t) h * kKDim
                                         : qr + k_off + ((size_t) h * kHH + (warp - 1)) * kKDim;
            const float4 v = __ldg(reinterpret_cast<const float4*>(src) + lane);
            const float s = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            float r = rsqrtf(s + 1e-6f);
            if (warp == 0) r *= inv_sqrt_k;
            float4* dst = warp == 0 ? qs[tt] : ks[tt][warp - 1];
            dst[lane] = make_float4(v.x * r, v.y * r, v.z * r, v.w * r);
        }
        for (int idx = tid; idx < tn * kHH * kBV; idx += 128) {
            const int tt = idx / (kHH * kBV), rem = idx % (kHH * kBV);
            const int j = rem / kBV, rv = rem % kBV;
            const float* qr = qkv + (size_t) (t_base + tt) * channels;
            vs[tt][j][rv] = __ldg(qr + v_off + ((size_t) h * kHH + j) * kVDim + v0 + rv);
        }
        for (int idx = tid; idx < tn * kHH; idx += 128) {
            const int tt = idx / kHH, j = idx % kHH;
            bs[tt][j] = sigmoidf(__ldg(db + (size_t) (t_base + tt) * db_stride + heads + h * kHH + j));
        }
        if (tid < tn) {
            const float x = __ldg(db + (size_t) (t_base + tid) * db_stride + h) + dtb;
            const float sp = x <= 20.0f ? logf(1.0f + expf(x)) : x;
            decay_s[tid] = expf(-a * sp);
        }
        __syncthreads();

        for (int tt = 0; tt < tn; ++tt) {
            const int t = t_base + tt;
            const float decay = decay_s[tt];
            S0.x *= decay; S0.y *= decay; S0.z *= decay; S0.w *= decay;
            S1.x *= decay; S1.y *= decay; S1.z *= decay; S1.w *= decay;

#pragma unroll
            for (int j = 0; j < kHH; ++j) {
                const float4 kv = ks[tt][j][lane];
                const float bj = bs[tt][j];
                const float p0 = warp_sum(fmaf(S0.x, kv.x, fmaf(S0.y, kv.y, fmaf(S0.z, kv.z, S0.w * kv.w))));
                const float p1 = warp_sum(fmaf(S1.x, kv.x, fmaf(S1.y, kv.y, fmaf(S1.z, kv.z, S1.w * kv.w))));
                const float d0 = bj * (vs[tt][j][warp * 2] - p0);
                const float d1 = bj * (vs[tt][j][warp * 2 + 1] - p1);
                S0.x = fmaf(d0, kv.x, S0.x); S0.y = fmaf(d0, kv.y, S0.y); S0.z = fmaf(d0, kv.z, S0.z); S0.w = fmaf(d0, kv.w, S0.w);
                S1.x = fmaf(d1, kv.x, S1.x); S1.y = fmaf(d1, kv.y, S1.y); S1.z = fmaf(d1, kv.z, S1.z); S1.w = fmaf(d1, kv.w, S1.w);
            }

            const float4 qv = qs[tt][lane];
            const float o0 = warp_sum(fmaf(S0.x, qv.x, fmaf(S0.y, qv.y, fmaf(S0.z, qv.z, S0.w * qv.w))));
            const float o1 = warp_sum(fmaf(S1.x, qv.x, fmaf(S1.y, qv.y, fmaf(S1.z, qv.z, S1.w * qv.w))));
            if (lane == 0) {
                const size_t i0 = (size_t) t * out_dim + h * kVDim + r0;
                og_out[i0] = bf16r_hw(o0) * siluf(__ldg(z + i0));
                og_out[i0 + 1] = bf16r_hw(o1) * siluf(__ldg(z + i0 + 1));
            }
            if (t + 1 == n_keep) {
                reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + r0) * kKDim)[lane] = S0;
                reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + r0 + 1) * kKDim)[lane] = S1;
            }
        }
        if (t_base + kTile < n_tokens) __syncthreads();
    }
}

// Single-launch fused recurrence for decode windows (T <= 8): 24 blocks (1 per head), 8 warps/block (8 rows per warp),
// 1 coalesced float4 per lane per row, bitwise identical warp reduction order to recur_bv8_kernel.
__global__ void __launch_bounds__(kThreads)
recur_fused_kernel(const float* __restrict__ qkv, const float* __restrict__ db, const float* __restrict__ z,
                   const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
                   const uint16_t* __restrict__ o_norm_w, const float* __restrict__ state_in, float* __restrict__ state_out,
                   int n_keep, float* __restrict__ y, int n_tokens, int heads, float eps) {
    __shared__ float4 qs[kKDim / 4];
    __shared__ float4 ks[kHH][kKDim / 4];
    __shared__ float vs[kHH][kVDim];
    __shared__ float bs[kHH];
    __shared__ float decay_s;
    __shared__ float og[kVDim];
    __shared__ float inv_rms;

    const int h = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = warp * kBV;
    const int channels = heads * kKDim + heads * kHH * kKDim + heads * kHH * kVDim;
    const int out_dim = heads * kVDim;
    const int db_stride = heads + heads * kHH;
    const size_t k_off = (size_t) heads * kKDim, v_off = k_off + (size_t) heads * kHH * kKDim;

    float4 S[kBV];
#pragma unroll
    for (int rv = 0; rv < kBV; ++rv) {
        const float4* st_in = reinterpret_cast<const float4*>(state_in + ((size_t) h * kVDim + r0 + rv) * kKDim);
        S[rv] = st_in[lane];
    }
    if (n_keep == 0) {
#pragma unroll
        for (int rv = 0; rv < kBV; ++rv) {
            float4* st_out = reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + r0 + rv) * kKDim);
            st_out[lane] = S[rv];
        }
    }

    const float a = expf(bf16_to_f32(a_log[h]));
    const float dtb = bf16_to_f32(dt_bias[h]);

    for (int t = 0; t < n_tokens; ++t) {
        const float* qr = qkv + (size_t) t * channels;
        if (warp < 1 + kHH) {
            const float* src = warp == 0 ? qr + (size_t) h * kKDim
                                         : qr + k_off + ((size_t) h * kHH + (warp - 1)) * kKDim;
            const float4 v = reinterpret_cast<const float4*>(src)[lane];
            const float s = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
            float r = rsqrtf(s + 1e-6f);
            if (warp == 0) r *= rsqrtf((float) kKDim);
            float4* dst = warp == 0 ? qs : ks[warp - 1];
            dst[lane] = make_float4(v.x * r, v.y * r, v.z * r, v.w * r);
        }
        if (tid < kHH * kVDim) vs[tid / kVDim][tid % kVDim] = qr[v_off + (size_t) h * kHH * kVDim + tid];
        if (tid < kHH) bs[tid] = sigmoidf(db[(size_t) t * db_stride + heads + h * kHH + tid]);
        if (tid == 0) {
            const float x = db[(size_t) t * db_stride + h] + dtb;
            const float sp = x <= 20.0f ? logf(1.0f + expf(x)) : x;
            decay_s = expf(-a * sp);
        }
        __syncthreads();

        const float decay = decay_s;
#pragma unroll
        for (int rv = 0; rv < kBV; ++rv) {
            S[rv].x *= decay;
            S[rv].y *= decay;
            S[rv].z *= decay;
            S[rv].w *= decay;
        }
#pragma unroll
        for (int j = 0; j < kHH; ++j) {
            const float4 kv = ks[j][lane];
            const float bj = bs[j];
#pragma unroll
            for (int rv = 0; rv < kBV; ++rv) {
                const float p = warp_sum(fmaf(S[rv].x, kv.x, fmaf(S[rv].y, kv.y, fmaf(S[rv].z, kv.z, S[rv].w * kv.w))));
                const float delta = bj * (vs[j][r0 + rv] - p);
                S[rv].x = fmaf(delta, kv.x, S[rv].x);
                S[rv].y = fmaf(delta, kv.y, S[rv].y);
                S[rv].z = fmaf(delta, kv.z, S[rv].z);
                S[rv].w = fmaf(delta, kv.w, S[rv].w);
            }
        }
        const float4 qv = qs[lane];
#pragma unroll
        for (int rv = 0; rv < kBV; ++rv) {
            const float o = warp_sum(fmaf(S[rv].x, qv.x, fmaf(S[rv].y, qv.y, fmaf(S[rv].z, qv.z, S[rv].w * qv.w))));
            if (lane == 0) {
                const int row = r0 + rv;
                og[row] = bf16r_hw(o) * siluf(z[(size_t) t * out_dim + h * kVDim + row]);
            }
        }
        __syncthreads();
        if (warp == 0) {
            const float s = warp_sum(og[lane] * og[lane] + og[lane + 32] * og[lane + 32]);
            if (lane == 0) inv_rms = rsqrtf(s / (float) kVDim + eps);
        }
        __syncthreads();
        if (tid < kVDim) {
            y[(size_t) t * out_dim + h * kVDim + tid] =
                bf16r_hw(og[tid] * inv_rms * bf16_to_f32(o_norm_w[h * kVDim + tid]));
        }
        if (t + 1 == n_keep) {
#pragma unroll
            for (int rv = 0; rv < kBV; ++rv) {
                float4* st_out = reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + r0 + rv) * kKDim);
                st_out[lane] = S[rv];
            }
        }
        if (t + 1 < n_tokens) __syncthreads();
    }
}

__global__ void __launch_bounds__(kVDim)
gdp_head_norm_kernel(float* __restrict__ y, const uint16_t* __restrict__ o_norm_w, int out_dim, float eps) {
    __shared__ float wsum[2];
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t idx = (size_t) t * out_dim + h * kVDim + tid;
    const float v = y[idx];
    const float ws = warp_sum(v * v);
    if (lane == 0) wsum[warp] = ws;
    __syncthreads();
    const float inv_rms = rsqrtf((wsum[0] + wsum[1]) / (float) kVDim + eps);
    y[idx] = bf16r_hw(v * inv_rms * bf16_to_f32(o_norm_w[h * kVDim + tid]));
}

void check_dims(const GdpDims& d) {
    if (d.k_dim != kKDim || d.v_dim != kVDim || d.hh != kHH || d.conv != kConv)
        throw std::runtime_error("mistral5 gdp: the kernels are built for k_dim 128, v_dim 64, 3 updates, conv width 4");
}

}  // namespace

void gdp_conv(const GdpDims& d, const float* qkv, const uint16_t* conv_w, const float* hist_in, float* hist_out, int n_keep,
              float* y, int n_tokens, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    const int channels = d.channels();
    const dim3 grid((channels + 255) / 256, (n_tokens + kConvChunk - 1) / kConvChunk);
    conv_kernel<<<grid, 256, 0, as_stream(stream)>>>(qkv, conv_w, hist_in, hist_out, n_keep, y, n_tokens, channels);
    finish("gdp_conv", stream);
}

void gdp_recur(const GdpDims& d, const float* qkv, const float* db, const float* z, const uint16_t* a_log,
               const uint16_t* dt_bias, const uint16_t* o_norm_w, const float* state_in, float* state_out, int n_keep,
               float* y, int n_tokens, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    const cudaStream_t cs = as_stream(stream);
    if (n_tokens <= 8) {
        recur_fused_kernel<<<d.heads, kThreads, 0, cs>>>(
            qkv, db, z, a_log, dt_bias, o_norm_w, state_in, state_out, n_keep, y, n_tokens, d.heads, d.eps);
        finish("gdp_recur", stream);
        return;
    }
    recur_bv8_r2_kernel<<<dim3(d.heads, kVDim / kBV), 128, 0, cs>>>(
        qkv, db, z, a_log, dt_bias, state_in, state_out, n_keep, y, n_tokens, d.heads);
    check_launch("gdp_recur");
    gdp_head_norm_kernel<<<dim3(d.heads, n_tokens), kVDim, 0, cs>>>(y, o_norm_w, d.out_dim(), d.eps);
    finish("gdp_recur", stream);
}

}  // namespace basalt::models::mistral5
