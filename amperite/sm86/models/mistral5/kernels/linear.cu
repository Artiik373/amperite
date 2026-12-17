// y[t][n] = sum_k bf16(x[t][k]) * w[n][k] for a BF16 weight w [n_out][n_in]: the batched linear of the prompt path, on the
// tensor cores with fp32 accumulation. A decode step of one token uses bf16_gemv instead, which streams the weight better.
#include "basalt/models/mistral5/kernels.hpp"

#include "common.cuh"

namespace basalt::models::mistral5 {
namespace {

constexpr int kBM = 64, kBN = 64, kBK = 32, kPad = 8, kThreads = 128;

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(kThreads)
linear_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int n_tokens, int n_in,
              int n_out, bool round_out) {
    __shared__ __align__(16) uint16_t As[kBM][kBK + kPad];
    __shared__ __align__(16) uint16_t Bs[kBN][kBK + kPad];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int t0 = blockIdx.y * kBM, n0 = blockIdx.x * kBN;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.f;

    for (int k0 = 0; k0 < n_in; k0 += kBK) {
        for (int i = tid; i < kBM * kBK; i += kThreads) {
            const int r = i / kBK, c = i % kBK;
            const float v = t0 + r < n_tokens ? x[(size_t) (t0 + r) * n_in + k0 + c] : 0.f;
            As[r][c] = (uint16_t) (f32_bits(bf16r(v)) >> 16);
        }
        for (int i = tid; i < kBN * (kBK / 2); i += kThreads) {
            const int r = i / (kBK / 2), c = i % (kBK / 2);
            const uint32_t v = n0 + r < n_out ? reinterpret_cast<const uint32_t*>(w + (size_t) (n0 + r) * n_in + k0)[c] : 0u;
            reinterpret_cast<uint32_t*>(&Bs[r][0])[c] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = wm + i * 16 + g;
                a[i][0] = *reinterpret_cast<const uint32_t*>(&As[r][kk + 2 * tq]);
                a[i][1] = *reinterpret_cast<const uint32_t*>(&As[r + 8][kk + 2 * tq]);
                a[i][2] = *reinterpret_cast<const uint32_t*>(&As[r][kk + 2 * tq + 8]);
                a[i][3] = *reinterpret_cast<const uint32_t*>(&As[r + 8][kk + 2 * tq + 8]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = wn + j * 8 + g;
                b[j][0] = *reinterpret_cast<const uint32_t*>(&Bs[n][kk + 2 * tq]);
                b[j][1] = *reinterpret_cast<const uint32_t*>(&Bs[n][kk + 2 * tq + 8]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], a[i], b[j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int t = t0 + wm + i * 16 + g + (r >> 1) * 8;
                const int n = n0 + wn + j * 8 + 2 * tq + (r & 1);
                if (t < n_tokens && n < n_out) {
                    const float v = acc[i][j][r];
                    y[(size_t) t * n_out + n] = round_out ? bf16r(v) : v;
                }
            }
}

}  // namespace

void bf16_linear(const float* x, const uint16_t* w, float* y, int n_tokens, int n_in, int n_out, bool round_out, void* stream) {
    if (n_in % kBK != 0) throw std::runtime_error("mistral5 bf16_linear: n_in must be a multiple of 32");
    if (n_tokens <= 0 || n_out <= 0) return;
    const dim3 grid((n_out + kBN - 1) / kBN, (n_tokens + kBM - 1) / kBM);
    linear_kernel<<<grid, kThreads, 0, as_stream(stream)>>>(x, w, y, n_tokens, n_in, n_out, round_out);
    finish("bf16_linear", stream);
}

}  // namespace basalt::models::mistral5
