// Gated DeltaProduct: the causal conv + SiLU over q, k and v, and the Householder recurrence with its gated norm.
//
// The recurrence of a token, per value head h with state S [v_dim][k_dim]:
//   S *= exp(g);  for each of the hh updates j:  S += beta_j * (v_j - S k_j) k_j^T;   o = S q
// q and k are L2-normalised (+1e-6 inside the root) and q is scaled by k_dim^-0.5. g = -exp(A_log) softplus(decay + dt_bias),
// beta = sigmoid(logit). The output is rmsnorm(bf16(o) * silu(z)) * w over each head's v_dim values.
#include "basalt/models/mistral5/kernels.hpp"

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kKDim = 128, kVDim = 64, kHH = 3, kConv = 4;
constexpr int kThreads = 256;       // 64 value rows x 4 lanes
constexpr int kConvChunk = 64;      // tokens per block of the conv

__device__ __forceinline__ float conv_input(const float* __restrict__ qkv, const float* __restrict__ hist, int channels,
                                            int c, int t) {
    return t < 0 ? hist[(size_t) c * (kConv - 1) + (kConv - 1 + t)] : qkv[(size_t) t * channels + c];
}

__global__ void __launch_bounds__(128)
conv_kernel(const float* __restrict__ qkv, const uint16_t* __restrict__ w, const float* __restrict__ hist_in,
            float* __restrict__ hist_out, int n_keep, float* __restrict__ y, int n_tokens, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t0 = blockIdx.y * kConvChunk;
    const int t1 = min(t0 + kConvChunk, n_tokens);
    float wk[kConv];
    for (int j = 0; j < kConv; ++j) wk[j] = bf16_to_f32(w[(size_t) c * kConv + j]);
    float u0 = conv_input(qkv, hist_in, channels, c, t0 - 3);
    float u1 = conv_input(qkv, hist_in, channels, c, t0 - 2);
    float u2 = conv_input(qkv, hist_in, channels, c, t0 - 1);
    // the new history reads old history values: gather before any thread of this channel writes
    float nh[kConv - 1];
    const bool writes_hist = blockIdx.y == 0;
    if (writes_hist)
        for (int j = 0; j < kConv - 1; ++j) nh[j] = conv_input(qkv, hist_in, channels, c, n_keep - 3 + j);
    for (int t = t0; t < t1; ++t) {
        const float u3 = qkv[(size_t) t * channels + c];
        float s = wk[0] * u0;
        s = fmaf(wk[1], u1, s);
        s = fmaf(wk[2], u2, s);
        s = fmaf(wk[3], u3, s);
        y[(size_t) t * channels + c] = bf16r(siluf(s));
        u0 = u1;
        u1 = u2;
        u2 = u3;
    }
    if (writes_hist && n_keep >= 0)
        for (int j = 0; j < kConv - 1; ++j) hist_out[(size_t) c * (kConv - 1) + j] = nh[j];
}

// Dot of a thread's 32 state values with the vector at stride 4, in four independent chains.
__device__ __forceinline__ float dot32(const float (&S)[32], const float* __restrict__ v, int ql) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
        a0 = fmaf(S[i], v[ql + 4 * i], a0);
        a1 = fmaf(S[i + 1], v[ql + 4 * (i + 1)], a1);
        a2 = fmaf(S[i + 2], v[ql + 4 * (i + 2)], a2);
        a3 = fmaf(S[i + 3], v[ql + 4 * (i + 3)], a3);
    }
    return (a0 + a1) + (a2 + a3);
}

__global__ void __launch_bounds__(kThreads)
recur_kernel(const float* __restrict__ qkv, const float* __restrict__ db, const float* __restrict__ z,
             const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
             const uint16_t* __restrict__ o_norm_w, const float* __restrict__ state_in, float* __restrict__ state_out,
             int n_keep, float* __restrict__ y, int n_tokens, int heads, float eps) {
    __shared__ float qs[kKDim];
    __shared__ float ks[kHH][kKDim];
    __shared__ float vs[kHH][kVDim];
    __shared__ float bs[kHH];
    __shared__ float gs;
    __shared__ float og[kVDim];
    __shared__ float inv_rms;

    const int h = blockIdx.x;
    const int tid = threadIdx.x, row = tid >> 2, ql = tid & 3, warp = tid >> 5, lane = tid & 31;
    const int channels = heads * kKDim + heads * kHH * kKDim + heads * kHH * kVDim;
    const int out_dim = heads * kVDim;
    const int db_stride = heads + heads * kHH;
    const size_t k_off = (size_t) heads * kKDim, v_off = k_off + (size_t) heads * kHH * kKDim;

    float S[32];
    float* st_out = state_out + ((size_t) h * kVDim + row) * kKDim;
    const float* st_in = state_in + ((size_t) h * kVDim + row) * kKDim;
#pragma unroll
    for (int i = 0; i < 32; ++i) S[i] = st_in[ql + 4 * i];
    if (n_keep == 0) {
#pragma unroll
        for (int i = 0; i < 32; ++i) st_out[ql + 4 * i] = S[i];
    }
    const float a = expf(bf16_to_f32(a_log[h]));
    const float dtb = bf16_to_f32(dt_bias[h]);

    for (int t = 0; t < n_tokens; ++t) {
        const float* qr = qkv + (size_t) t * channels;
        // warps 0..3 normalise q and the three keys
        if (warp < 1 + kHH) {
            const float* src = warp == 0 ? qr + (size_t) h * kKDim : qr + k_off + ((size_t) h * kHH + (warp - 1)) * kKDim;
            const float4 v = reinterpret_cast<const float4*>(src)[lane];
            const float s = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
            float r = 1.0f / sqrtf(s + 1e-6f);
            if (warp == 0) r *= rsqrtf((float) kKDim);
            float* dst = warp == 0 ? qs : ks[warp - 1];
            dst[lane * 4 + 0] = v.x * r;
            dst[lane * 4 + 1] = v.y * r;
            dst[lane * 4 + 2] = v.z * r;
            dst[lane * 4 + 3] = v.w * r;
        }
        if (tid < kHH * kVDim) vs[tid / kVDim][tid % kVDim] = qr[v_off + (size_t) h * kHH * kVDim + tid];
        if (tid < kHH) bs[tid] = sigmoidf(db[(size_t) t * db_stride + heads + h * kHH + tid]);
        if (tid == 0) {
            const float x = db[(size_t) t * db_stride + h] + dtb;
            const float sp = x <= 20.0f ? logf(1.0f + expf(x)) : x;
            gs = -a * sp;
        }
        __syncthreads();
        const float decay = expf(gs);
#pragma unroll
        for (int i = 0; i < 32; ++i) S[i] *= decay;
#pragma unroll
        for (int j = 0; j < kHH; ++j) {
            float p = dot32(S, ks[j], ql);
            p += __shfl_xor_sync(0xffffffffu, p, 1);
            p += __shfl_xor_sync(0xffffffffu, p, 2);
            const float delta = bs[j] * (vs[j][row] - p);
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] = fmaf(delta, ks[j][ql + 4 * i], S[i]);
        }
        float o = dot32(S, qs, ql);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (ql == 0) og[row] = bf16r(o) * siluf(z[(size_t) t * out_dim + h * kVDim + row]);
        __syncthreads();
        if (warp == 0) {
            const float s = warp_sum(og[lane] * og[lane] + og[lane + 32] * og[lane + 32]);
            if (lane == 0) inv_rms = rsqrtf(s / (float) kVDim + eps);
        }
        __syncthreads();
        if (ql == 0)
            y[(size_t) t * out_dim + h * kVDim + row] =
                bf16r(og[row] * inv_rms * bf16_to_f32(o_norm_w[h * kVDim + row]));
        if (t + 1 == n_keep) {
#pragma unroll
            for (int i = 0; i < 32; ++i) st_out[ql + 4 * i] = S[i];
        }
        __syncthreads();
    }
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
    const dim3 grid((channels + 127) / 128, (n_tokens + kConvChunk - 1) / kConvChunk);
    conv_kernel<<<grid, 128, 0, as_stream(stream)>>>(qkv, conv_w, hist_in, hist_out, n_keep, y, n_tokens, channels);
    finish("gdp_conv", stream);
}

void gdp_recur(const GdpDims& d, const float* qkv, const float* db, const float* z, const uint16_t* a_log,
               const uint16_t* dt_bias, const uint16_t* o_norm_w, const float* state_in, float* state_out, int n_keep,
               float* y, int n_tokens, void* stream) {
    check_dims(d);
    if (n_tokens <= 0) return;
    recur_kernel<<<d.heads, kThreads, 0, as_stream(stream)>>>(qkv, db, z, a_log, dt_bias, o_norm_w, state_in, state_out,
                                                              n_keep, y, n_tokens, d.heads, d.eps);
    finish("gdp_recur", stream);
}

}  // namespace basalt::models::mistral5
