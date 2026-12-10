// amperite/sm86/kernels/cuda/sage_attn_sm86.cu - B1: SageAttention-style INT8 QK prefill attention on sm_86.
#include "basalt/kernels/sage_attn_sm86.hpp"

#include <cuda_runtime.h>
#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kBr = 16;   // query rows per warp (matches m16n8k32 M=16)
constexpr int kBc = 32;   // key rows per tile (4 x N=8)

__device__ __forceinline__ void mma_s8_m16n8k32(int* c, const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Compute per-KV-head channel mean of K: mean[kv_h, d] = (1/S) sum_t K[t, kv_h, d].
__global__ void k_channel_mean_kernel(const float* __restrict__ k, float* __restrict__ k_mean,
                                      int n_kv_heads, int seq_len, int head_dim) {
    const int kv_h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (d >= head_dim) return;
    float sum = 0.0f;
    const int stride = n_kv_heads * head_dim;
    for (int t = 0; t < seq_len; ++t) {
        sum += k[(size_t) t * stride + (size_t) kv_h * head_dim + d];
    }
    k_mean[(size_t) kv_h * head_dim + d] = sum / (float) seq_len;
}

// Quantize Q [seq_len, n_heads, head_dim] or smoothed K [seq_len, n_kv_heads, head_dim] per row to INT8.
__global__ void quantize_rows_i8_kernel(const float* __restrict__ src, const float* __restrict__ mean,
                                        int8_t* __restrict__ dst_q, float* __restrict__ dst_scale,
                                        int n_heads, int seq_len, int head_dim) {
    const int row = (int) blockIdx.x;   // t * n_heads + h
    if (row >= seq_len * n_heads) return;
    const int h = row % n_heads;
    const int tid = (int) threadIdx.x;
    const float* x = src + (size_t) row * head_dim;
    const float* m = mean ? (mean + (size_t) h * head_dim) : nullptr;
    float amax = 0.0f;
    for (int d = tid; d < head_dim; d += (int) blockDim.x) {
        const float v = m ? (x[d] - m[d]) : x[d];
        amax = fmaxf(amax, fabsf(v));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_amax[8];
    if ((tid & 31) == 0) s_amax[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        for (int w = 0; w < (int) blockDim.x / 32; ++w) g = fmaxf(g, s_amax[w]);
        s_amax[0] = g > 0.0f ? (g / 127.0f) : 1.0f;
        dst_scale[row] = s_amax[0];
    }
    __syncthreads();
    const float inv = 1.0f / s_amax[0];
    int8_t* out = dst_q + (size_t) row * head_dim;
    for (int d = tid; d < head_dim; d += (int) blockDim.x) {
        const float v = m ? (x[d] - m[d]) : x[d];
        const int qi = __float2int_rn(v * inv);
        out[d] = (int8_t) (qi > 127 ? 127 : (qi < -127 ? -127 : qi));
    }
}

// 1 warp per (q_tile=16, head): QK^T via INT8 mma.sync.m16n8k32, online softmax in FP32, PV in FP32.
__global__ void sage_attn_i8_kernel(const int8_t* __restrict__ q_i8, const float* __restrict__ q_sc,
                                    const int8_t* __restrict__ k_i8, const float* __restrict__ k_sc,
                                    const float* __restrict__ v, float* __restrict__ out,
                                    int n_heads, int n_kv_heads, int seq_len, int head_dim,
                                    float sm_scale, bool causal) {
    const int q_tile = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int kv_h = h / (n_heads / n_kv_heads);
    const int lane = (int) threadIdx.x;   // 0..31
    const int q0 = q_tile * kBr;
    if (q0 >= seq_len) return;

    extern __shared__ unsigned char smem[];
    // Shared buffers: s_q [16][head_dim] i8, s_k [32][head_dim] i8, s_scores [16][32] f32
    int8_t* s_q = reinterpret_cast<int8_t*>(smem);
    int8_t* s_k = s_q + kBr * head_dim;
    float* s_scores = reinterpret_cast<float*>(s_k + kBc * head_dim);
    float* s_o = s_scores + kBr * kBc;   // [16][head_dim] f32

    // Load Q tile into shared memory and zero output tile
    for (int idx = lane; idx < kBr * head_dim; idx += 32) {
        const int r = idx / head_dim;
        const int d = idx % head_dim;
        const int qr = q0 + r;
        s_q[idx] = qr < seq_len ? q_i8[((size_t) qr * n_heads + h) * head_dim + d] : 0;
        s_o[idx] = 0.0f;
    }
    __shared__ float s_m[kBr], s_l[kBr], s_qs[kBr], s_ks[kBc];
    if (lane < kBr) {
        const int qr = q0 + lane;
        s_m[lane] = -1e30f;
        s_l[lane] = 0.0f;
        s_qs[lane] = qr < seq_len ? q_sc[(size_t) qr * n_heads + h] * sm_scale : 0.0f;
    }
    __syncwarp();

    const int g = lane >> 2;         // 0..7
    const int t = lane & 3;          // 0..3
    const int max_k = causal ? min(seq_len, q0 + kBr) : seq_len;

    for (int k0 = 0; k0 < max_k; k0 += kBc) {
        // Load K tile into shared memory
        for (int idx = lane; idx < kBc * head_dim; idx += 32) {
            const int r = idx / head_dim;
            const int d = idx % head_dim;
            const int kr = k0 + r;
            s_k[idx] = kr < seq_len ? k_i8[((size_t) kr * n_kv_heads + kv_h) * head_dim + d] : 0;
        }
        if (lane < kBc) {
            const int kr = k0 + lane;
            s_ks[lane] = kr < seq_len ? k_sc[(size_t) kr * n_kv_heads + kv_h] : 0.0f;
        }
        __syncwarp();

        // QK^T via INT8 mma.sync.m16n8k32: 4 tiles of N=8 cover kBc=32
        for (int nb = 0; nb < kBc; nb += 8) {
            int acc[4] = {0, 0, 0, 0};
            for (int d0 = 0; d0 < head_dim; d0 += 32) {
                unsigned a[4], b[2];
                // m16n8k32 A fragment (row-major): a0=(g, 4t..4t+3), a1=(g+8, 4t..4t+3), a2=(g, 4t+16..19), a3=(g+8, 4t+16..19)
                a[0] = *reinterpret_cast<const unsigned*>(&s_q[g * head_dim + d0 + 4 * t]);
                a[1] = *reinterpret_cast<const unsigned*>(&s_q[(g + 8) * head_dim + d0 + 4 * t]);
                a[2] = *reinterpret_cast<const unsigned*>(&s_q[g * head_dim + d0 + 16 + 4 * t]);
                a[3] = *reinterpret_cast<const unsigned*>(&s_q[(g + 8) * head_dim + d0 + 16 + 4 * t]);
                // B fragment (col-major K^T = row-major K): b0=(nb+g, 4t..4t+3), b1=(nb+g, 4t+16..19)
                b[0] = *reinterpret_cast<const unsigned*>(&s_k[(nb + g) * head_dim + d0 + 4 * t]);
                b[1] = *reinterpret_cast<const unsigned*>(&s_k[(nb + g) * head_dim + d0 + 16 + 4 * t]);
                mma_s8_m16n8k32(acc, a, b);
            }
            const int r0 = g, r1 = g + 8;
            const int c0 = nb + 2 * t, c1 = nb + 2 * t + 1;
            s_scores[r0 * kBc + c0] = (float) acc[0] * s_qs[r0] * s_ks[c0];
            s_scores[r0 * kBc + c1] = (float) acc[1] * s_qs[r0] * s_ks[c1];
            s_scores[r1 * kBc + c0] = (float) acc[2] * s_qs[r1] * s_ks[c0];
            s_scores[r1 * kBc + c1] = (float) acc[3] * s_qs[r1] * s_ks[c1];
        }
        __syncwarp();

        // Online softmax + PV accumulate per query row
        for (int r = 0; r < kBr; ++r) {
            const int qr = q0 + r;
            if (qr >= seq_len) break;
            const int kr = k0 + lane;
            float sc = (kr < seq_len && (!causal || kr <= qr)) ? s_scores[r * kBc + lane] : -1e30f;
            float row_max = sc;
            for (int off = 16; off > 0; off >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = m_old > -1e29f ? __expf(m_old - m_new) : 0.0f;
            const float p = (kr < seq_len && (!causal || kr <= qr)) ? __expf(sc - m_new) : 0.0f;
            float p_sum = p;
            for (int off = 16; off > 0; off >>= 1) p_sum += __shfl_xor_sync(0xffffffffu, p_sum, off);
            s_scores[r * kBc + lane] = p;
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * alpha + p_sum;
            }
            __syncwarp();
            // Rescale O and accumulate P * V
            for (int d = lane; d < head_dim; d += 32) {
                float ov = s_o[r * head_dim + d] * alpha;
                const int valid_k = min(kBc, seq_len - k0);
                for (int kk = 0; kk < valid_k; ++kk) {
                    const float pv = s_scores[r * kBc + kk];
                    if (pv != 0.0f) {
                        ov = fmaf(pv, v[((size_t) (k0 + kk) * n_kv_heads + kv_h) * head_dim + d], ov);
                    }
                }
                s_o[r * head_dim + d] = ov;
            }
            __syncwarp();
        }
    }

    // Write normalized output
    for (int idx = lane; idx < kBr * head_dim; idx += 32) {
        const int r = idx / head_dim;
        const int d = idx % head_dim;
        const int qr = q0 + r;
        if (qr < seq_len) {
            const float inv_l = s_l[r] > 0.0f ? (1.0f / s_l[r]) : 0.0f;
            out[((size_t) qr * n_heads + h) * head_dim + d] = s_o[idx] * inv_l;
        }
    }
}

}  // namespace

void sage_prefill_attn_sm86(const float* q, const float* k, const float* v, float* out,
                            int n_heads, int n_kv_heads, int seq_len, int head_dim,
                            float sm_scale, bool causal, void* stream) {
    if (seq_len <= 0 || head_dim <= 0 || (head_dim % 32) != 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    float* d_k_mean = nullptr;
    int8_t* d_q_i8 = nullptr;
    int8_t* d_k_i8 = nullptr;
    float* d_q_sc = nullptr;
    float* d_k_sc = nullptr;
    const size_t q_elems = (size_t) seq_len * n_heads * head_dim;
    const size_t k_elems = (size_t) seq_len * n_kv_heads * head_dim;
    cudaMallocAsync(&d_k_mean, (size_t) n_kv_heads * head_dim * sizeof(float), cs);
    cudaMallocAsync(&d_q_i8, q_elems, cs);
    cudaMallocAsync(&d_k_i8, k_elems, cs);
    cudaMallocAsync(&d_q_sc, (size_t) seq_len * n_heads * sizeof(float), cs);
    cudaMallocAsync(&d_k_sc, (size_t) seq_len * n_kv_heads * sizeof(float), cs);

    k_channel_mean_kernel<<<(unsigned) n_kv_heads, (unsigned) head_dim, 0, cs>>>(k, d_k_mean, n_kv_heads, seq_len, head_dim);
    quantize_rows_i8_kernel<<<(unsigned) (seq_len * n_heads), 128, 0, cs>>>(q, nullptr, d_q_i8, d_q_sc, n_heads, seq_len, head_dim);
    quantize_rows_i8_kernel<<<(unsigned) (seq_len * n_kv_heads), 128, 0, cs>>>(k, d_k_mean, d_k_i8, d_k_sc, n_kv_heads, seq_len, head_dim);

    const dim3 grid((unsigned) ((seq_len + kBr - 1) / kBr), (unsigned) n_heads);
    const size_t smem_bytes = (size_t) (kBr + kBc) * head_dim + (size_t) kBr * kBc * sizeof(float) + (size_t) kBr * head_dim * sizeof(float);
    sage_attn_i8_kernel<<<grid, 32, smem_bytes, cs>>>(d_q_i8, d_q_sc, d_k_i8, d_k_sc, v, out,
                                                      n_heads, n_kv_heads, seq_len, head_dim, sm_scale, causal);

    cudaFreeAsync(d_k_mean, cs);
    cudaFreeAsync(d_q_i8, cs);
    cudaFreeAsync(d_k_i8, cs);
    cudaFreeAsync(d_q_sc, cs);
    cudaFreeAsync(d_k_sc, cs);
}

}  // namespace basalt::kernels
