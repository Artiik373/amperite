// amperite/sm86/kernels/cuda/had128_reg_sm86.cu - B6: zero-smem in-register had128 + sign + fp32->fp16 cast.
#include "basalt/kernels/had128_reg_sm86.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// 1 warp per 128-element block: each lane holds 4 contiguous floats (4 * 32 = 128).
// Butterfly stages 0,1 run in registers (no shuffles); stages 2..6 run as 5 warp-shuffle XORs. Zero shared memory.
__global__ void had128_sign_f32_to_f16_kernel(const float* __restrict__ x,
                                              const int8_t* __restrict__ signs,
                                              uint16_t* __restrict__ y,
                                              int rows, int cols) {
    const int blocks_per_row = cols >> 7;
    const int warp_global = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    const int lane = (int) (threadIdx.x & 31);
    if (warp_global >= rows * blocks_per_row) return;

    const int row = warp_global / blocks_per_row;
    const int blk = warp_global % blocks_per_row;
    const int col0 = (blk << 7) + (lane << 2);
    const size_t off = (size_t) row * cols + col0;

    float4 v = *reinterpret_cast<const float4*>(x + off);
    if (signs != nullptr) {
        const char4 s = *reinterpret_cast<const char4*>(signs + col0);
        v.x *= (float) s.x;
        v.y *= (float) s.y;
        v.z *= (float) s.z;
        v.w *= (float) s.w;
    }

    // Stage 0 (stride 1) and Stage 1 (stride 2) in registers
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    float b0 = a0 + a2, b1 = a1 + a3;
    float b2 = a0 - a2, b3 = a1 - a3;

    // Stages 2..6 (strides 4, 8, 16, 32, 64 -> warp XOR masks 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, b0, mask);
        const float p1 = __shfl_xor_sync(0xffffffffu, b1, mask);
        const float p2 = __shfl_xor_sync(0xffffffffu, b2, mask);
        const float p3 = __shfl_xor_sync(0xffffffffu, b3, mask);
        const bool hi = (lane & mask) != 0;
        b0 = hi ? (p0 - b0) : (b0 + p0);
        b1 = hi ? (p1 - b1) : (b1 + p1);
        b2 = hi ? (p2 - b2) : (b2 + p2);
        b3 = hi ? (p3 - b3) : (b3 + p3);
    }

    // Normalize by 1/sqrt(128) = 0.08838834764831845f and pack to 2 x half2 (64-bit store)
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    half2 h01 = __float22half2_rn(make_float2(b0 * kInvSqrt128, b1 * kInvSqrt128));
    half2 h23 = __float22half2_rn(make_float2(b2 * kInvSqrt128, b3 * kInvSqrt128));
    uint64_t packed;
    half2 arr[2] = {h01, h23};
    memcpy(&packed, arr, sizeof(packed));
    *reinterpret_cast<uint64_t*>(y + off) = packed;
}

}  // namespace

void had128_sign_f32_to_f16_sm86(const float* x_f32, const int8_t* signs, uint16_t* y_f16,
                                 int rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0 || (cols % 128) != 0) return;
    constexpr int kWarpsPerBlock = 4;
    const int total_warps = rows * (cols >> 7);
    const int blocks = (total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
    had128_sign_f32_to_f16_kernel<<<(unsigned) blocks, kWarpsPerBlock * 32, 0, (cudaStream_t) stream>>>(
        x_f32, signs, y_f16, rows, cols);
}

}  // namespace basalt::kernels
