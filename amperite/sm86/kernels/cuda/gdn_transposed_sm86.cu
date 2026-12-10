// amperite/sm86/kernels/cuda/gdn_transposed_sm86.cu - B3: zero-smem, zero-barrier transposed GDN decode on sm_86.
#include "basalt/kernels/gdn_transposed_sm86.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void st_global_cs_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.global.cs.u64 [%0], %1;\n" :: "l"(ptr), "l"(val));
}

// Each warp owns one (hv, dv_row) pair; each of the 32 lanes owns 4 contiguous dk elements (128 total).
// Zero shared memory, zero __syncthreads(): every reduction is a 5-step warp shuffle, decay is computed in lane 0
// in FP64 and broadcast via __shfl_sync, and state stores use st.global.cs to avoid L2 pollution.
__global__ void gdn_decode_transposed_kernel(uint16_t* __restrict__ state_f16,
                                             const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             const float* __restrict__ a_raw,
                                             const float* __restrict__ b_raw,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_neg_exp,
                                             float* __restrict__ out,
                                             int T, int n_k_heads, int n_v_heads, int dv,
                                             bool write_state) {
    const int warp_global = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int lane = (int) (threadIdx.x & 31);
    const int total_rows = n_v_heads * dv;
    if (warp_global >= total_rows) return;

    const int hv = warp_global / dv;
    const int r = warp_global % dv;
    const int hk = hv / (n_v_heads / n_k_heads);

    uint64_t* s_row_u64 = reinterpret_cast<uint64_t*>(state_f16 + ((size_t) hv * dv + r) * 128);
    const uint64_t packed = s_row_u64[lane];
    const half2* h2 = reinterpret_cast<const half2*>(&packed);
    float2 s01 = __half22float2(h2[0]);
    float2 s23 = __half22float2(h2[1]);
    float s0 = s01.x, s1 = s01.y, s2 = s23.x, s3 = s23.y;

    const float bias = dt_bias[hv];
    const float aneg = a_neg_exp[hv];
    const int dk_off = lane * 4;

    for (int t = 0; t < T; ++t) {
        // Hoist FP64 decay math to lane 0 once per token and broadcast to the warp
        float g = 0.0f, beta = 0.0f;
        if (lane == 0) {
            const double x = (double) a_raw[(size_t) t * n_v_heads + hv] + (double) bias;
            const double sp = x > 20.0 ? x : log1p(exp(x));
            g = (float) exp((double) aneg * sp);
            beta = 1.0f / (1.0f + expf(-b_raw[(size_t) t * n_v_heads + hv]));
        }
        g = __shfl_sync(0xffffffffu, g, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);

        const float4 qv = *reinterpret_cast<const float4*>(q + ((size_t) t * n_k_heads + hk) * 128 + dk_off);
        const float4 kv = *reinterpret_cast<const float4*>(k + ((size_t) t * n_k_heads + hk) * 128 + dk_off);

        // Decay state: S <- g * S
        s0 *= g; s1 *= g; s2 *= g; s3 *= g;

        // kv_mem = dot(S_row, k)
        float kv_mem = s0 * kv.x + s1 * kv.y + s2 * kv.z + s3 * kv.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) kv_mem += __shfl_xor_sync(0xffffffffu, kv_mem, off);

        const float vr = v[((size_t) t * n_v_heads + hv) * dv + r];
        const float delta = (vr - kv_mem) * beta;

        // S_row += delta * k
        s0 = fmaf(delta, kv.x, s0);
        s1 = fmaf(delta, kv.y, s1);
        s2 = fmaf(delta, kv.z, s2);
        s3 = fmaf(delta, kv.w, s3);

        // out_row = dot(S_row, q)
        float o = s0 * qv.x + s1 * qv.y + s2 * qv.z + s3 * qv.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
        if (lane == 0) out[((size_t) t * n_v_heads + hv) * dv + r] = o;
    }

    if (write_state) {
        half2 out_h2[2];
        out_h2[0] = __float22half2_rn(make_float2(s0, s1));
        out_h2[1] = __float22half2_rn(make_float2(s2, s3));
        uint64_t out_u64;
        memcpy(&out_u64, out_h2, sizeof(out_u64));
        st_global_cs_u64(s_row_u64 + lane, out_u64);
    }
}

}  // namespace

void gdn_decode_transposed_sm86(uint16_t* state_f16, const float* q, const float* k, const float* v,
                                const float* a_raw, const float* b_raw, const float* dt_bias,
                                const float* a_neg_exp, float* out,
                                int T, int n_k_heads, int n_v_heads, int dv,
                                bool write_state, void* stream) {
    if (T <= 0 || n_v_heads <= 0 || dv <= 0) return;
    constexpr int kWarpsPerBlock = 4;   // 128 threads/CTA -> high occupancy, zero smem
    const int total_warps = n_v_heads * dv;
    const int blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gdn_decode_transposed_kernel<<<(unsigned) blocks, kWarpsPerBlock * 32, 0, (cudaStream_t) stream>>>(
        state_f16, q, k, v, a_raw, b_raw, dt_bias, a_neg_exp, out, T, n_k_heads, n_v_heads, dv, write_state);
}

}  // namespace basalt::kernels
