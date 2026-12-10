// amperite/sm86/kernels/cuda/small_m_bf16_gemv_sm86.cu - B4: small-M BF16 tensor-core GEMV on sm_86.
#include "basalt/kernels/small_m_bf16_gemv_sm86.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

constexpr int kWarps = 4;       // 128 threads/CTA, 4 warps split K for deterministic shared-memory reduce
constexpr int kTileN = 16;      // 16 output rows per CTA (matches m16n8k16 M=16)
constexpr int kTileK = 32;      // 32 K elements = 64 bytes per stage per row (padded to 80 bytes = 5 x 16B)
constexpr int kRowStride = 40;  // 40 uint16_t = 80 bytes (avoids smem bank conflicts for ldmatrix)

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void mma_bf16_m16n8k16(float* c, const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Each CTA owns kTileN=16 output rows and one split-K slice [k_begin, k_end).
// Within the CTA, 4 warps stride across K in double-buffered cp.async.cg stages, then reduce deterministically in smem.
__global__ void small_m_bf16_gemv_kernel(const uint16_t* __restrict__ w,
                                         const uint16_t* __restrict__ x,
                                         float* __restrict__ partials,   // [split_k, M, N] or [M, N] when split_k==1
                                         int M, int N, int K, int split_k) {
    const int n0 = (int) blockIdx.x * kTileN;
    const int sk = (int) blockIdx.y;
    if (n0 >= N) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int t = lane & 3;    // 0..3

    // Partition K (multiple of 32) across split_k CTAs, then across kWarps warps
    const int k_tiles_total = K / kTileK;
    const int tiles_per_sk = (k_tiles_total + split_k - 1) / split_k;
    const int t_start = sk * tiles_per_sk;
    const int t_end = min(k_tiles_total, t_start + tiles_per_sk);

    // Double-buffered weight + activation staging per warp: [2][kWarps][16][40] u16 for W, [2][kWarps][8][40] u16 for X
    __shared__ __align__(16) uint16_t s_w[2][kWarps][kTileN][kRowStride];
    __shared__ __align__(16) uint16_t s_x[2][kWarps][8][kRowStride];
    __shared__ float s_red[kWarps][8][kTileN];

    auto issue_stage = [&](int stage, int kt) {
        const int k0 = kt * kTileK;
        // 32 lanes copy 16 rows x 64 bytes = 64 x 16-byte chunks -> 2 chunks per lane
        for (int c = lane; c < kTileN * 4; c += 32) {
            const int r = c >> 2;
            const int col8 = (c & 3) * 8;
            if (n0 + r < N) {
                cp_async_cg_16(&s_w[stage][warp][r][col8], &w[(size_t) (n0 + r) * K + k0 + col8]);
            } else {
                *reinterpret_cast<uint4*>(&s_w[stage][warp][r][col8]) = make_uint4(0, 0, 0, 0);
            }
        }
        // 32 lanes copy 8 token rows x 64 bytes = 32 x 16-byte chunks -> 1 chunk per lane
        {
            const int r = lane >> 2;
            const int col8 = (lane & 3) * 8;
            if (r < M) {
                cp_async_cg_16(&s_x[stage][warp][r][col8], &x[(size_t) r * K + k0 + col8]);
            } else {
                *reinterpret_cast<uint4*>(&s_x[stage][warp][r][col8]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_commit();
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int first_kt = t_start + warp;
    if (first_kt < t_end) {
        issue_stage(0, first_kt);
    }

    int stage = 0;
    for (int kt = first_kt; kt < t_end; kt += kWarps) {
        const int next_kt = kt + kWarps;
        if (next_kt < t_end) {
            issue_stage(stage ^ 1, next_kt);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();

        // Two m16n8k16 MMAs cover kTileK = 32
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int koff = kk * 16;
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(&s_w[stage][warp][g][koff + 2 * t]);
            a[1] = *reinterpret_cast<const unsigned*>(&s_w[stage][warp][g + 8][koff + 2 * t]);
            a[2] = *reinterpret_cast<const unsigned*>(&s_w[stage][warp][g][koff + 8 + 2 * t]);
            a[3] = *reinterpret_cast<const unsigned*>(&s_w[stage][warp][g + 8][koff + 8 + 2 * t]);
            unsigned b0 = *reinterpret_cast<const unsigned*>(&s_x[stage][warp][g][koff + 2 * t]);
            unsigned b1 = *reinterpret_cast<const unsigned*>(&s_x[stage][warp][g][koff + 8 + 2 * t]);
            mma_bf16_m16n8k16(acc, a, b0, b1);
        }
        stage ^= 1;
    }

    // Store warp's MMA accumulators into shared memory: row = n (g, g+8), col = token m (2t, 2t+1)
    s_red[warp][2 * t][g] = acc[0];
    s_red[warp][2 * t + 1][g] = acc[1];
    s_red[warp][2 * t][g + 8] = acc[2];
    s_red[warp][2 * t + 1][g + 8] = acc[3];
    __syncthreads();

    // Deterministic warp reduction (fixed order 0..kWarps-1)
    for (int idx = tid; idx < M * kTileN; idx += kWarps * 32) {
        const int m = idx / kTileN;
        const int r = idx % kTileN;
        if (n0 + r < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w_i = 0; w_i < kWarps; ++w_i) sum += s_red[w_i][m][r];
            partials[((size_t) sk * M + m) * N + (n0 + r)] = sum;
        }
    }
}

__global__ void reduce_split_k_kernel(const float* __restrict__ partials, float* __restrict__ y,
                                      int M, int N, int split_k) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= M * N) return;
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) sum += partials[(size_t) sk * M * N + idx];
    y[idx] = sum;
}

}  // namespace

void small_m_bf16_gemv_sm86(const uint16_t* w_bf16, const uint16_t* x_bf16, float* y_f32,
                            int M, int N, int K, void* stream) {
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K % kTileK) != 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const int n_blocks = (N + kTileN - 1) / kTileN;
    // Target >= 164 CTAs (~2 waves on 82-SM RTX 3090) when N is narrow
    int split_k = 1;
    if (n_blocks < 82) {
        const int max_sk = (K / kTileK) / kWarps;
        if (max_sk > 1) {
            split_k = min(max_sk, max(1, (164 + n_blocks - 1) / n_blocks));
            if (split_k > 16) split_k = 16;
        }
    }
    if (split_k == 1) {
        small_m_bf16_gemv_kernel<<<dim3((unsigned) n_blocks, 1), kWarps * 32, 0, cs>>>(
            w_bf16, x_bf16, y_f32, M, N, K, 1);
    } else {
        float* d_part = nullptr;
        cudaMallocAsync(&d_part, (size_t) split_k * M * N * sizeof(float), cs);
        small_m_bf16_gemv_kernel<<<dim3((unsigned) n_blocks, (unsigned) split_k), kWarps * 32, 0, cs>>>(
            w_bf16, x_bf16, d_part, M, N, K, split_k);
        const int tot = M * N;
        reduce_split_k_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, cs>>>(d_part, y_f32, M, N, split_k);
        cudaFreeAsync(d_part, cs);
    }
}

}  // namespace basalt::kernels
