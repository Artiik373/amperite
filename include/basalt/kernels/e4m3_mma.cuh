// include/basalt/kernels/e4m3_mma.cuh - the E4M3 m16n8k32 product (row.col, FP32 accumulators) on the FP16 tensor cores.
// Every E4M3 value is exact in FP16, so each k32 step is two m16n8k16 FP16 products over the codes converted in
// registers: the low two bytes of every fragment register, then the high two (the same k permutation on A and B).
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::kernels {

/// Two finite E4M3 codes (the low 16 bits, low byte first) as an FP16 pair, exactly: each code's exponent and mantissa
/// moved into FP16's fields give the value times 2^-8 (subnormals too), and the product with 256 is exact.
__device__ __forceinline__ std::uint32_t e4m3x2_f16x2(std::uint32_t w) {
    const std::uint32_t u = (w & 0xFFu) | ((w & 0xFF00u) << 8);
    const std::uint32_t v = ((u & 0x007F007Fu) << 7) | ((u & 0x00800080u) << 8);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&v), __half2(__half(256.0F), __half(256.0F)));
    return *reinterpret_cast<const std::uint32_t*>(&h);
}
/// One finite E4M3 code as a float, exactly.
__device__ __forceinline__ float e4m3_f32(std::uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0F;
}

__device__ __forceinline__ void mma_f16_k16(float (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                            std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/// d += A . B for the fragments of mma.m16n8k32.row.col.f32.e4m3.e4m3.f32.
__device__ __forceinline__ void mma_e4m3_k32(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f16_k16(d, e4m3x2_f16x2(a[0]), e4m3x2_f16x2(a[1]), e4m3x2_f16x2(a[2]), e4m3x2_f16x2(a[3]), e4m3x2_f16x2(b0),
                e4m3x2_f16x2(b1));
    mma_f16_k16(d, e4m3x2_f16x2(a[0] >> 16), e4m3x2_f16x2(a[1] >> 16), e4m3x2_f16x2(a[2] >> 16), e4m3x2_f16x2(a[3] >> 16),
                e4m3x2_f16x2(b0 >> 16), e4m3x2_f16x2(b1 >> 16));
}

}  // namespace basalt::kernels
