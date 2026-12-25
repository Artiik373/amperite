// y[t][n] = sum_k bf16(x[t][k]) * w[n][k] for a BF16 weight w [n_out][n_in]: the batched linear of the prompt path, on the
// tensor cores with fp32 accumulation (128x128x32 double-buffered cp.async + ldmatrix).
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>

#include <algorithm>

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kBM = 128, kBN = 128, kBK = 32, kPad = 8, kThreads = 256;

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ float bf16r_hw(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// 128x128x32 tile, 8 warps (2x4 warp grid: each warp computes 64x32 = 4x4 m16n8 tiles), 2-stage double buffer.
__global__ void __launch_bounds__(kThreads, 2)
linear_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int n_tokens, int n_in,
              int n_out, bool round_out) {
    __shared__ __align__(16) uint16_t As[2][kBM][kBK + kPad];
    __shared__ __align__(16) uint16_t Bs[2][kBN][kBK + kPad];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int wm = (warp >> 2) * 64;   // 0 or 64 (2 warp rows)
    const int wn = (warp & 3) * 32;    // 0, 32, 64, 96 (4 warp cols)
    const int t0 = blockIdx.y * kBM, n0 = blockIdx.x * kBN;

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.f;

    auto load_stage = [&](int st, int k0) {
        // B: 128 rows x 32 bf16 = 512 uint4 (2 per thread) via cp.async.cg
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * kThreads;
            const int r = idx >> 2;
            const int c8 = (idx & 3) * 8;
            if (n0 + r < n_out) {
                cp_async_cg_16(&Bs[st][r][c8], w + (size_t) (n0 + r) * n_in + k0 + c8);
            } else {
                *reinterpret_cast<uint4*>(&Bs[st][r][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_commit();
        // A: 128 rows x 32 fp32 -> 1024 float4 (4 per thread), cvt to bf16x2
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * kThreads;
            const int r = idx >> 3;
            const int c4 = (idx & 7) * 4;
            uint2 out2 = make_uint2(0u, 0u);
            if (t0 + r < n_tokens) {
                const float4 xv = *reinterpret_cast<const float4*>(x + (size_t) (t0 + r) * n_in + k0 + c4);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(xv.x, xv.y);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(xv.z, xv.w);
                out2 = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
            }
            *reinterpret_cast<uint2*>(&As[st][r][c4]) = out2;
        }
    };

    const int n_steps = n_in / kBK;
    load_stage(0, 0);
    int st = 0;
    for (int step = 0; step < n_steps; ++step) {
        if (step + 1 < n_steps) {
            load_stage(st ^ 1, (step + 1) * kBK);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            uint32_t a[4][4];
            uint32_t b0[4], b1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldmatrix_x4(a[i], &As[st][wm + i * 16 + (lane & 15)][kk + ((lane >> 4) & 1) * 8]);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                ldmatrix_x2(b0[j], b1[j], &Bs[st][wn + j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], a[i], b0[j], b1[j]);
        }
        st ^= 1;
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int t = t0 + wm + i * 16 + g + (r >> 1) * 8;
                const int n = n0 + wn + j * 8 + 2 * tq + (r & 1);
                if (t < n_tokens && n < n_out) {
                    const float v = acc[i][j][r];
                    y[(size_t) t * n_out + n] = round_out ? bf16r_hw(v) : v;
                }
            }
}

}  // namespace

__global__ void __launch_bounds__(256) fp32_to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i]));
}

void fp32_to_bf16(const float* x, uint16_t* out, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t blocks = std::min<int64_t>((n + 255) / 256, 4096);
    fp32_to_bf16_kernel<<<(unsigned) blocks, 256, 0, as_stream(stream)>>>(x, out, n);
    finish("fp32_to_bf16", stream);
}

void bf16_linear(const float* x, const uint16_t* w, float* y, int n_tokens, int n_in, int n_out, bool round_out, void* stream) {
    if (n_in % kBK != 0) throw std::runtime_error("mistral5 bf16_linear: n_in must be a multiple of 32");
    if (n_tokens <= 0 || n_out <= 0) return;
    const dim3 grid((n_out + kBN - 1) / kBN, (n_tokens + kBM - 1) / kBM);
    linear_kernel<<<grid, kThreads, 0, as_stream(stream)>>>(x, w, y, n_tokens, n_in, n_out, round_out);
    finish("bf16_linear", stream);
}

}  // namespace basalt::models::mistral5
