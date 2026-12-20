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

// T > 8 recurrence: Gram-decoupled scan with inline L2-norm + Gram inner products (zero extra workspace).
// Each state row (128 floats) spans 16 lanes (2 float4s/lane), 2 value rows/warp, 4 warps/block -> 8 rows/block (192 blocks).
// All 4 dots (q, k0, k1, k2) execute together with 4-hop shuffles, 3 scalar solves, and 1 fused state update per token.
__global__ void __launch_bounds__(128)
recur_bv8_gram_kernel(const float* __restrict__ qkv, const float* __restrict__ db, const float* __restrict__ z,
                      const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
                      const float* __restrict__ state_in, float* __restrict__ state_out,
                      int n_keep, float* __restrict__ og_out, int n_tokens, int heads) {
    constexpr int kTile = 8;
    constexpr int kLanes = 16;
    constexpr int kRPW = 32 / kLanes;       // 2 value rows per warp
    constexpr int kVecs = (kKDim / 4) / kLanes;  // 2 float4s per lane per row

    __shared__ __align__(16) float4 s_qk[kTile][4][32];
    __shared__ __align__(16) float s_gr[kTile][12];
    __shared__ float s_v[kTile][kHH][kBV];

    const int h = blockIdx.x;
    const int v0 = blockIdx.y * kBV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int part = lane & (kLanes - 1), rl = lane / kLanes;
    const int v_row = v0 + warp * kRPW + rl;
    const int channels = heads * kKDim + heads * kHH * kKDim + heads * kHH * kVDim;
    const int out_dim = heads * kVDim;
    const int db_stride = heads + heads * kHH;
    const size_t k_off = (size_t) heads * kKDim, v_off = k_off + (size_t) heads * kHH * kKDim;

    float4 S[kVecs];
    const float4* si4 = reinterpret_cast<const float4*>(state_in + ((size_t) h * kVDim + v_row) * kKDim);
#pragma unroll
    for (int c = 0; c < kVecs; ++c) S[c] = si4[c * kLanes + part];
    if (n_keep == 0) {
        float4* so4 = reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + v_row) * kKDim);
#pragma unroll
        for (int c = 0; c < kVecs; ++c) so4[c * kLanes + part] = S[c];
    }

    const float a = expf(bf16_to_f32(__ldg(a_log + h)));
    const float dtb = bf16_to_f32(__ldg(dt_bias + h));
    const float inv_sqrt_k = rsqrtf((float) kKDim);
    auto dot4 = [](float4 u, float4 w) { return fmaf(u.x, w.x, fmaf(u.y, w.y, fmaf(u.z, w.z, u.w * w.w))); };

    for (int t0 = 0; t0 < n_tokens; t0 += kTile) {
        const int tn = min(kTile, n_tokens - t0);
        // 4 warps load, L2-normalize, and compute the 6 Gram products for up to 8 tokens.
        for (int tt = warp; tt < tn; tt += 4) {
            const float* qr = qkv + (size_t) (t0 + tt) * channels;
            const float4 qr_raw = __ldg(reinterpret_cast<const float4*>(qr + (size_t) h * kKDim) + lane);
            const float4 k0_raw = __ldg(reinterpret_cast<const float4*>(qr + k_off + ((size_t) h * kHH + 0) * kKDim) + lane);
            const float4 k1_raw = __ldg(reinterpret_cast<const float4*>(qr + k_off + ((size_t) h * kHH + 1) * kKDim) + lane);
            const float4 k2_raw = __ldg(reinterpret_cast<const float4*>(qr + k_off + ((size_t) h * kHH + 2) * kKDim) + lane);
            float ns[4] = {dot4(qr_raw, qr_raw), dot4(k0_raw, k0_raw), dot4(k1_raw, k1_raw), dot4(k2_raw, k2_raw)};
#pragma unroll
            for (int m = 16; m; m >>= 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) ns[j] += __shfl_xor_sync(0xffffffffu, ns[j], m);
            }
            const float rq = rsqrtf(ns[0] + 1e-6f) * inv_sqrt_k;
            const float r0 = rsqrtf(ns[1] + 1e-6f);
            const float r1 = rsqrtf(ns[2] + 1e-6f);
            const float r2 = rsqrtf(ns[3] + 1e-6f);
            const float4 qn = make_float4(qr_raw.x * rq, qr_raw.y * rq, qr_raw.z * rq, qr_raw.w * rq);
            const float4 k0 = make_float4(k0_raw.x * r0, k0_raw.y * r0, k0_raw.z * r0, k0_raw.w * r0);
            const float4 k1 = make_float4(k1_raw.x * r1, k1_raw.y * r1, k1_raw.z * r1, k1_raw.w * r1);
            const float4 k2 = make_float4(k2_raw.x * r2, k2_raw.y * r2, k2_raw.z * r2, k2_raw.w * r2);
            s_qk[tt][0][lane] = qn;
            s_qk[tt][1][lane] = k0;
            s_qk[tt][2][lane] = k1;
            s_qk[tt][3][lane] = k2;
            float gp[6] = {dot4(k0, k1), dot4(k0, k2), dot4(k1, k2), dot4(k0, qn), dot4(k1, qn), dot4(k2, qn)};
#pragma unroll
            for (int m = 16; m; m >>= 1) {
#pragma unroll
                for (int j = 0; j < 6; ++j) gp[j] += __shfl_xor_sync(0xffffffffu, gp[j], m);
            }
            if (lane == 0) {
                const float x = __ldg(db + (size_t) (t0 + tt) * db_stride + h) + dtb;
                const float sp = x <= 20.0f ? logf(1.0f + expf(x)) : x;
                s_gr[tt][0] = expf(-a * sp);
                s_gr[tt][1] = sigmoidf(__ldg(db + (size_t) (t0 + tt) * db_stride + heads + h * kHH + 0));
                s_gr[tt][2] = sigmoidf(__ldg(db + (size_t) (t0 + tt) * db_stride + heads + h * kHH + 1));
                s_gr[tt][3] = sigmoidf(__ldg(db + (size_t) (t0 + tt) * db_stride + heads + h * kHH + 2));
                s_gr[tt][4] = gp[0]; s_gr[tt][5] = gp[1]; s_gr[tt][6] = gp[2];
                s_gr[tt][7] = gp[3]; s_gr[tt][8] = gp[4]; s_gr[tt][9] = gp[5];
            }
        }
        for (int idx = tid; idx < tn * kHH * kBV; idx += 128) {
            const int tt = idx / (kHH * kBV), rem = idx - tt * (kHH * kBV);
            const int j = rem / kBV, rv = rem - j * kBV;
            s_v[tt][j][rv] = __ldg(qkv + (size_t) (t0 + tt) * channels + v_off + ((size_t) h * kHH + j) * kVDim + v0 + rv);
        }
        __syncthreads();

        for (int tt = 0; tt < tn; ++tt) {
            const int t = t0 + tt;
            float4 qv[kVecs], k0[kVecs], k1[kVecs], k2[kVecs];
            float dq = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
            for (int c = 0; c < kVecs; ++c) {
                const int cc = c * kLanes + part;
                qv[c] = s_qk[tt][0][cc];
                k0[c] = s_qk[tt][1][cc];
                k1[c] = s_qk[tt][2][cc];
                k2[c] = s_qk[tt][3][cc];
                dq = fmaf(S[c].x, qv[c].x, fmaf(S[c].y, qv[c].y, fmaf(S[c].z, qv[c].z, fmaf(S[c].w, qv[c].w, dq))));
                d0 = fmaf(S[c].x, k0[c].x, fmaf(S[c].y, k0[c].y, fmaf(S[c].z, k0[c].z, fmaf(S[c].w, k0[c].w, d0))));
                d1 = fmaf(S[c].x, k1[c].x, fmaf(S[c].y, k1[c].y, fmaf(S[c].z, k1[c].z, fmaf(S[c].w, k1[c].w, d1))));
                d2 = fmaf(S[c].x, k2[c].x, fmaf(S[c].y, k2[c].y, fmaf(S[c].z, k2[c].z, fmaf(S[c].w, k2[c].w, d2))));
            }
#pragma unroll
            for (int m = kLanes >> 1; m > 0; m >>= 1) {
                dq += __shfl_xor_sync(0xffffffffu, dq, m);
                d0 += __shfl_xor_sync(0xffffffffu, d0, m);
                d1 += __shfl_xor_sync(0xffffffffu, d1, m);
                d2 += __shfl_xor_sync(0xffffffffu, d2, m);
            }
            const float decay = s_gr[tt][0];
            const float b0 = s_gr[tt][1], b1 = s_gr[tt][2], b2 = s_gr[tt][3];
            const float kk01 = s_gr[tt][4], kk02 = s_gr[tt][5], kk12 = s_gr[tt][6];
            const float kq0 = s_gr[tt][7], kq1 = s_gr[tt][8], kq2 = s_gr[tt][9];
            const int vl = warp * kRPW + rl;
            const float u0 = b0 * (s_v[tt][0][vl] - decay * d0);
            const float u1 = b1 * (s_v[tt][1][vl] - fmaf(u0, kk01, decay * d1));
            const float u2 = b2 * (s_v[tt][2][vl] - fmaf(u1, kk12, fmaf(u0, kk02, decay * d2)));
            if (part == 0) {
                const float o = fmaf(u2, kq2, fmaf(u1, kq1, fmaf(u0, kq0, decay * dq)));
                const size_t oi = (size_t) t * out_dim + h * kVDim + v_row;
                og_out[oi] = bf16r_hw(o) * siluf(__ldg(z + oi));
            }
#pragma unroll
            for (int c = 0; c < kVecs; ++c) {
                S[c].x = fmaf(u2, k2[c].x, fmaf(u1, k1[c].x, fmaf(u0, k0[c].x, S[c].x * decay)));
                S[c].y = fmaf(u2, k2[c].y, fmaf(u1, k1[c].y, fmaf(u0, k0[c].y, S[c].y * decay)));
                S[c].z = fmaf(u2, k2[c].z, fmaf(u1, k1[c].z, fmaf(u0, k0[c].z, S[c].z * decay)));
                S[c].w = fmaf(u2, k2[c].w, fmaf(u1, k1[c].w, fmaf(u0, k0[c].w, S[c].w * decay)));
            }
            if (t + 1 == n_keep) {
                float4* so4 = reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + v_row) * kKDim);
#pragma unroll
                for (int c = 0; c < kVecs; ++c) so4[c * kLanes + part] = S[c];
            }
        }
        if (t0 + kTile < n_tokens) __syncthreads();
    }
}

// Single-launch fused recurrence for decode windows (T <= 8): 24 blocks (1 per head), 8 warps/block (8 rows per warp).
// Uses the exact same 16-lane Gram-decoupled reduction order as recur_bv8_gram_kernel for bitwise window invariance.
__global__ void __launch_bounds__(kThreads)
recur_fused_kernel(const float* __restrict__ qkv, const float* __restrict__ db, const float* __restrict__ z,
                   const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
                   const uint16_t* __restrict__ o_norm_w, const float* __restrict__ state_in, float* __restrict__ state_out,
                   int n_keep, float* __restrict__ y, int n_tokens, int heads, float eps) {
    constexpr int kLanes = 16;
    constexpr int kRPW = 32 / kLanes;            // 2 value rows per lane-pair -> 4 * kRPW = 8 rows per warp
    constexpr int kVecs = (kKDim / 4) / kLanes;  // 2 float4s per lane per row
    constexpr int kRowsPerWarp = kVDim / 8;      // 8 rows per warp -> 4 lane-groups of 2 rows each (or 8 warps x 8 rows)
    (void) kRPW;
    __shared__ __align__(16) float4 s_qk[4][32];
    __shared__ float s_gr[10];
    __shared__ float vs[kHH][kVDim];
    __shared__ float og[kVDim];
    __shared__ float inv_rms;

    const int h = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int part = lane & (kLanes - 1), rl = lane / kLanes;
    const int r0 = warp * kRowsPerWarp;
    const int channels = heads * kKDim + heads * kHH * kKDim + heads * kHH * kVDim;
    const int out_dim = heads * kVDim;
    const int db_stride = heads + heads * kHH;
    const size_t k_off = (size_t) heads * kKDim, v_off = k_off + (size_t) heads * kHH * kKDim;

    // Each warp holds kRowsPerWarp (8) rows split into 4 pairs of 2 rows (matching kLanes=16 layout).
    constexpr int kPairs = kRowsPerWarp / 2;  // 4
    float4 S[kPairs][kVecs];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        const int vr = r0 + p * 2 + rl;
        const float4* si4 = reinterpret_cast<const float4*>(state_in + ((size_t) h * kVDim + vr) * kKDim);
#pragma unroll
        for (int c = 0; c < kVecs; ++c) S[p][c] = si4[c * kLanes + part];
    }
    if (n_keep == 0) {
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int vr = r0 + p * 2 + rl;
            float4* so4 = reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + vr) * kKDim);
#pragma unroll
            for (int c = 0; c < kVecs; ++c) so4[c * kLanes + part] = S[p][c];
        }
    }

    const float a = expf(bf16_to_f32(__ldg(a_log + h)));
    const float dtb = bf16_to_f32(__ldg(dt_bias + h));
    const float inv_sqrt_k = rsqrtf((float) kKDim);
    auto dot4 = [](float4 u, float4 w) { return fmaf(u.x, w.x, fmaf(u.y, w.y, fmaf(u.z, w.z, u.w * w.w))); };

    for (int t = 0; t < n_tokens; ++t) {
        const float* qr = qkv + (size_t) t * channels;
        if (warp == 0) {
            const float4 qr_raw = __ldg(reinterpret_cast<const float4*>(qr + (size_t) h * kKDim) + lane);
            const float4 k0_raw = __ldg(reinterpret_cast<const float4*>(qr + k_off + ((size_t) h * kHH + 0) * kKDim) + lane);
            const float4 k1_raw = __ldg(reinterpret_cast<const float4*>(qr + k_off + ((size_t) h * kHH + 1) * kKDim) + lane);
            const float4 k2_raw = __ldg(reinterpret_cast<const float4*>(qr + k_off + ((size_t) h * kHH + 2) * kKDim) + lane);
            float ns[4] = {dot4(qr_raw, qr_raw), dot4(k0_raw, k0_raw), dot4(k1_raw, k1_raw), dot4(k2_raw, k2_raw)};
#pragma unroll
            for (int m = 16; m; m >>= 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) ns[j] += __shfl_xor_sync(0xffffffffu, ns[j], m);
            }
            const float rq = rsqrtf(ns[0] + 1e-6f) * inv_sqrt_k;
            const float r0n = rsqrtf(ns[1] + 1e-6f);
            const float r1n = rsqrtf(ns[2] + 1e-6f);
            const float r2n = rsqrtf(ns[3] + 1e-6f);
            const float4 qn = make_float4(qr_raw.x * rq, qr_raw.y * rq, qr_raw.z * rq, qr_raw.w * rq);
            const float4 k0 = make_float4(k0_raw.x * r0n, k0_raw.y * r0n, k0_raw.z * r0n, k0_raw.w * r0n);
            const float4 k1 = make_float4(k1_raw.x * r1n, k1_raw.y * r1n, k1_raw.z * r1n, k1_raw.w * r1n);
            const float4 k2 = make_float4(k2_raw.x * r2n, k2_raw.y * r2n, k2_raw.z * r2n, k2_raw.w * r2n);
            s_qk[0][lane] = qn;
            s_qk[1][lane] = k0;
            s_qk[2][lane] = k1;
            s_qk[3][lane] = k2;
            float gp[6] = {dot4(k0, k1), dot4(k0, k2), dot4(k1, k2), dot4(k0, qn), dot4(k1, qn), dot4(k2, qn)};
#pragma unroll
            for (int m = 16; m; m >>= 1) {
#pragma unroll
                for (int j = 0; j < 6; ++j) gp[j] += __shfl_xor_sync(0xffffffffu, gp[j], m);
            }
            if (lane == 0) {
                const float x = __ldg(db + (size_t) t * db_stride + h) + dtb;
                const float sp = x <= 20.0f ? logf(1.0f + expf(x)) : x;
                s_gr[0] = expf(-a * sp);
                s_gr[1] = sigmoidf(__ldg(db + (size_t) t * db_stride + heads + h * kHH + 0));
                s_gr[2] = sigmoidf(__ldg(db + (size_t) t * db_stride + heads + h * kHH + 1));
                s_gr[3] = sigmoidf(__ldg(db + (size_t) t * db_stride + heads + h * kHH + 2));
                s_gr[4] = gp[0]; s_gr[5] = gp[1]; s_gr[6] = gp[2];
                s_gr[7] = gp[3]; s_gr[8] = gp[4]; s_gr[9] = gp[5];
            }
        }
        if (tid < kHH * kVDim) vs[tid / kVDim][tid % kVDim] = qr[v_off + (size_t) h * kHH * kVDim + tid];
        __syncthreads();

        float4 qv[kVecs], k0[kVecs], k1[kVecs], k2[kVecs];
#pragma unroll
        for (int c = 0; c < kVecs; ++c) {
            const int cc = c * kLanes + part;
            qv[c] = s_qk[0][cc];
            k0[c] = s_qk[1][cc];
            k1[c] = s_qk[2][cc];
            k2[c] = s_qk[3][cc];
        }
        const float decay = s_gr[0];
        const float b0 = s_gr[1], b1 = s_gr[2], b2 = s_gr[3];
        const float kk01 = s_gr[4], kk02 = s_gr[5], kk12 = s_gr[6];
        const float kq0 = s_gr[7], kq1 = s_gr[8], kq2 = s_gr[9];

#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int vr = r0 + p * 2 + rl;
            float dq = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
            for (int c = 0; c < kVecs; ++c) {
                dq = fmaf(S[p][c].x, qv[c].x, fmaf(S[p][c].y, qv[c].y, fmaf(S[p][c].z, qv[c].z, fmaf(S[p][c].w, qv[c].w, dq))));
                d0 = fmaf(S[p][c].x, k0[c].x, fmaf(S[p][c].y, k0[c].y, fmaf(S[p][c].z, k0[c].z, fmaf(S[p][c].w, k0[c].w, d0))));
                d1 = fmaf(S[p][c].x, k1[c].x, fmaf(S[p][c].y, k1[c].y, fmaf(S[p][c].z, k1[c].z, fmaf(S[p][c].w, k1[c].w, d1))));
                d2 = fmaf(S[p][c].x, k2[c].x, fmaf(S[p][c].y, k2[c].y, fmaf(S[p][c].z, k2[c].z, fmaf(S[p][c].w, k2[c].w, d2))));
            }
#pragma unroll
            for (int m = kLanes >> 1; m > 0; m >>= 1) {
                dq += __shfl_xor_sync(0xffffffffu, dq, m);
                d0 += __shfl_xor_sync(0xffffffffu, d0, m);
                d1 += __shfl_xor_sync(0xffffffffu, d1, m);
                d2 += __shfl_xor_sync(0xffffffffu, d2, m);
            }
            const float u0 = b0 * (vs[0][vr] - decay * d0);
            const float u1 = b1 * (vs[1][vr] - fmaf(u0, kk01, decay * d1));
            const float u2 = b2 * (vs[2][vr] - fmaf(u1, kk12, fmaf(u0, kk02, decay * d2)));
            if (part == 0) {
                const float o = fmaf(u2, kq2, fmaf(u1, kq1, fmaf(u0, kq0, decay * dq)));
                og[vr] = bf16r_hw(o) * siluf(__ldg(z + (size_t) t * out_dim + h * kVDim + vr));
            }
#pragma unroll
            for (int c = 0; c < kVecs; ++c) {
                S[p][c].x = fmaf(u2, k2[c].x, fmaf(u1, k1[c].x, fmaf(u0, k0[c].x, S[p][c].x * decay)));
                S[p][c].y = fmaf(u2, k2[c].y, fmaf(u1, k1[c].y, fmaf(u0, k0[c].y, S[p][c].y * decay)));
                S[p][c].z = fmaf(u2, k2[c].z, fmaf(u1, k1[c].z, fmaf(u0, k0[c].z, S[p][c].z * decay)));
                S[p][c].w = fmaf(u2, k2[c].w, fmaf(u1, k1[c].w, fmaf(u0, k0[c].w, S[p][c].w * decay)));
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
            for (int p = 0; p < kPairs; ++p) {
                const int vr = r0 + p * 2 + rl;
                float4* so4 = reinterpret_cast<float4*>(state_out + ((size_t) h * kVDim + vr) * kKDim);
#pragma unroll
                for (int c = 0; c < kVecs; ++c) so4[c * kLanes + part] = S[p][c];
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
    recur_bv8_gram_kernel<<<dim3(d.heads, kVDim / kBV), 128, 0, cs>>>(
        qkv, db, z, a_log, dt_bias, state_in, state_out, n_keep, y, n_tokens, d.heads);
    check_launch("gdp_recur");
    gdp_head_norm_kernel<<<dim3(d.heads, n_tokens), kVDim, 0, cs>>>(y, o_norm_w, d.out_dim(), d.eps);
    finish("gdp_recur", stream);
}

}  // namespace basalt::models::mistral5
