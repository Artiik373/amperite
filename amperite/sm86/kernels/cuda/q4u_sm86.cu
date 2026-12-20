// amperite/sm86/kernels/cuda/q4u_sm86.cu - Q4_U (uniform 256-weight INT4, 133 B/block) kernels for sm_86.
// Uses 12-bit 3-plane nibble activations and mma.sync.aligned.m16n8k64.row.col.s32.s4.{s4|u4}.s32 (568 TOP/s on Ampere).
#include "basalt/kernels/q4u_sm86.hpp"

#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

namespace basalt::kernels::q4u {
namespace {

constexpr int kMaxMats = 4;

// 256 values of 8 columns as P nibble planes (exact mma.m16n8k64 B-fragment layout).
template <int P>
struct U4Act {
    int4 q[P][2][32];  // plane, half (0..127 / 128..255), lane
    float4 s[4];       // lane % 4: (s0, s1, s0*sum0, s1*sum1)
};

struct U4Mats {
    const uint8_t* w[kMaxMats];
    float* y[kMaxMats];
    uint16_t* y16[kMaxMats];
    int64_t ld_y[kMaxMats];
    int tiles[kMaxMats];  // rows / 16
    int n;
    int epi;
    uint16_t* act_out;
};

__device__ __forceinline__ int u4_offset(int lane) {
    return (lane / 8) * 64 + ((lane / 4) % 2) * 16 + (lane % 4) * 4;
}

template <int P>
__global__ void __launch_bounds__(256)
u4_quantize_bf16(const uint16_t* __restrict__ x, int64_t K, U4Act<P>* __restrict__ act, int nu, int ncg, int ncol) {
    const int u = blockIdx.x;
    const int c = blockIdx.y * 8 + threadIdx.y;
    const int lane = threadIdx.x;
    const int j = lane / 8, word = (lane / 4) % 2, t = lane % 4;
    float v[8] = {};
    if (c < ncol) {
        const uint16_t* p = x + (int64_t) c * K + (int64_t) u * 256 + u4_offset(lane);
        const uint2 lo = *reinterpret_cast<const uint2*>(p);
        const uint2 hi = *reinterpret_cast<const uint2*>(p + 32);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.x));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.y));
        v[0] = a0.x;
        v[1] = a0.y;
        v[2] = a1.x;
        v[3] = a1.y;
        v[4] = a2.x;
        v[5] = a2.y;
        v[6] = a3.x;
        v[7] = a3.y;
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    constexpr float qmax = (float) ((1 << (4 * P - 1)) - 1);
    const float s = amax / qmax;
    const float is = amax > 0.0f ? qmax / amax : 0.0f;
    int q[8];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = __float2int_rn(v[i] * is);
        sum += q[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);

    uint32_t even[4], odd[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (uint32_t) q[i], hi = (uint32_t) q[i + 4];
        even[i] = (lo & 0x0F0Fu) | ((hi & 0x0F0Fu) << 4);
        odd[i] = ((lo >> 4) & 0x0F0Fu) | (hi & 0xF0F0u);
    }
    const int cg = c / 8, n = c % 8;
    U4Act<P>& y = act[((int64_t) (cg / ncg) * nu + u) * ncg + (cg % ncg)];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const uint32_t* w = (p & 1) ? odd : even;
        reinterpret_cast<uint32_t*>(&y.q[p][j / 2][n * 4 + t])[2 * (j & 1) + word] =
            __byte_perm(w[0] | (w[1] << 16), w[2] | (w[3] << 16), (p / 2) ? 0x7531u : 0x6420u);
    }
    if (lane == 0) {
        float* s01 = reinterpret_cast<float*>(&y.s[n / 2]) + (n & 1);
        s01[0] = s;
        s01[2] = s * (float) sum;
    }
}

__device__ __forceinline__ int4 u4_load(const int4* p) {
    int4 v;
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

template <bool b_signed>
__device__ __forceinline__ void u4_mma(int (&c)[4], const int4& a, int b0, int b1) {
    if constexpr (b_signed) {
        asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ void store_epilogue(int epi, float* y, uint16_t* y16, int64_t ld, int col, int64_t r, float val) {
    if (epi == (int) wgemm::Epilogue::AddBf16) {
        uint16_t* d16 = y16 + (int64_t) col * ld + r;
        *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), val)));
    } else if (epi == (int) wgemm::Epilogue::Add) {
        float* dst = y + (int64_t) col * ld + r;
        *dst = __fadd_rn(*dst, val);
    } else {
        if (y) y[(int64_t) col * ld + r] = val;
    }
}

template <int P, int ncg, int nt, int nw, int nv, bool clamp, bool swiglu>
__global__ void __launch_bounds__(nw * nv * 32)
u4_mul_mat(const __grid_constant__ U4Mats mats, const U4Act<P>* __restrict__ act, int nu, int ncol) {
    extern __shared__ float shmem[];
    constexpr int nr = swiglu ? nt / 2 : nt;
    constexpr int ns = nt * ncg * 4;

    const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
    const int iw = threadIdx.y % nw, iv = threadIdx.y / nw;

    int im = 0, tile0 = blockIdx.y;
    while (tile0 >= (mats.tiles[im] + nr * nv - 1) / (nr * nv)) {
        tile0 -= (mats.tiles[im++] + nr * nv - 1) / (nr * nv);
    }
    tile0 = (tile0 * nv + iv) * nr;
    const int tiles = mats.tiles[im];

    act += (int64_t) blockIdx.x * nu * ncg;

    const int4* xq[nt];
    const uint32_t* xd[nt];
    const uint8_t* xm[nt];
#pragma unroll
    for (int k = 0; k < nt; ++k) {
        const int tile = min(tile0 + (k % nr), tiles - 1);
        const uint8_t* w = mats.w[swiglu ? (k / nr) : im];
        const int64_t size = (int64_t) tiles * nu * 16;
        const int64_t i = (int64_t) tile * nu * 16 + g;
        xq[k] = reinterpret_cast<const int4*>(w) + (int64_t) tile * nu * 128 + lane;
        xd[k] = reinterpret_cast<const uint32_t*>(w + size * 128) + i;
        xm[k] = reinterpret_cast<const uint8_t*>(w + size * 132) + i;
    }

    float sum[nt][ncg][4];
    float* fsum = &sum[0][0][0];
#pragma unroll
    for (int i = 0; i < ns; ++i) fsum[i] = 0.0f;

    for (int u = iw; u < nu; u += nw) {
        int4 x[nt][4];
#pragma unroll
        for (int k = 0; k < nt; ++k) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[k][j] = u4_load(xq[k] + (int64_t) (clamp ? min(u, nu - 1) : u) * 128 + j * 32);
            }
        }
        float d[nt][2], m[nt][2];
#pragma unroll
        for (int k = 0; k < nt; ++k) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const half2 dm = *reinterpret_cast<const half2*>(xd[k] + u * 16 + 8 * r);
                d[k][r] = __low2float(dm);
                m[k][r] = fmaf(8.0f, d[k][r], -__high2float(dm) * (float) xm[k][u * 16 + 8 * r]);
            }
        }
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const U4Act<P>& y = act[(int64_t) u * ncg + c];
            int4 b[P][2];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                b[p][0] = y.q[p][0][lane];
                b[p][1] = y.q[p][1][lane];
            }
            const float4 s = y.s[t];
#pragma unroll
            for (int k = 0; k < nt; ++k) {
                int q[4] = {0, 0, 0, 0};
#pragma unroll
                for (int p = P - 1; p >= 0; --p) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) q[i] <<= 4;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int4& bj = b[p][j / 2];
                        if (p == P - 1) u4_mma<true>(q, x[k][j], (j & 1) ? bj.z : bj.x, (j & 1) ? bj.w : bj.y);
                        else u4_mma<false>(q, x[k][j], (j & 1) ? bj.z : bj.x, (j & 1) ? bj.w : bj.y);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[k][c][i] += d[k][i / 2] * ((i & 1 ? s.y : s.x) * (float) q[i]) +
                                    m[k][i / 2] * (i & 1 ? s.w : s.z);
                }
            }
        }
    }

    if (iw > 0) {
#pragma unroll
        for (int i = 0; i < ns; ++i) shmem[((iv * (nw - 1) + iw - 1) * ns + i) * 32 + lane] = fsum[i];
    }
    if constexpr (nw > 1) __syncthreads();
    if (iw > 0) return;
#pragma unroll
    for (int i = 0; i < ns * (nw - 1); ++i) fsum[i % ns] += shmem[(iv * (nw - 1) * ns + i) * 32 + lane];

    const int64_t rows = (int64_t) tiles * 16;
    float* dst = mats.y[im];
    uint16_t* dst16 = mats.y16[im];
    const int64_t ld = mats.ld_y[im];
#pragma unroll
    for (int k = 0; k < nr; ++k) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = 8 * (blockIdx.x * ncg + c) + 2 * t + (i & 1);
                const int64_t r = (int64_t) (tile0 + k) * 16 + g + 8 * (i / 2);
                if (col >= ncol || r >= rows) continue;
                float f = sum[k][c][i];
                if constexpr (swiglu) {
                    f = f / (1.0f + expf(-f)) * sum[nr + k][c][i];
                    if (dst) dst[(int64_t) col * ld + r] = f;
                    if (mats.act_out) mats.act_out[(int64_t) col * rows + r] = __bfloat16_as_ushort(__float2bfloat16_rn(f));
                } else {
                    store_epilogue(mats.epi, dst, dst16, ld, col, r, f);
                }
            }
        }
    }
}

template <int P>
struct U4Kernel {
    void (*fn)(U4Mats, const U4Act<P>*, int, int);
    int ncg, tiles, warps, smem;
};

template <int P, int ncg, int nt, int nw, int nv, bool clamp, bool swiglu>
U4Kernel<P> get_u4_kernel() {
    static const U4Kernel<P> k = [] {
        constexpr int nr = swiglu ? nt / 2 : nt;
        U4Kernel<P> r;
        r.fn = u4_mul_mat<P, ncg, nt, nw, nv, clamp, swiglu>;
        r.ncg = ncg;
        r.tiles = nr * nv;
        r.warps = nw * nv;
        r.smem = (nw - 1) * nv * nt * ncg * 4 * 32 * (int) sizeof(float);
        if (r.smem > 48 * 1024) cudaFuncSetAttribute(r.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, r.smem);
        return r;
    }();
    return k;
}

U4Kernel<3> select_u4_kernel(int ncol, bool swiglu) {
    const int ncg = ncol <= 32 ? (ncol + 7) / 8 : 4;
    if (swiglu) {
        switch (ncg) {
            case 1: return get_u4_kernel<3, 1, 2, 2, 1, false, true>();
            case 2: return get_u4_kernel<3, 2, 4, 2, 1, true, true>();
            case 3: return get_u4_kernel<3, 3, 4, 2, 1, true, true>();
            default: return get_u4_kernel<3, 4, 4, 2, 1, true, true>();
        }
    }
    switch (ncg) {
        case 1: return get_u4_kernel<3, 1, 1, 2, 1, false, false>();
        case 2: return get_u4_kernel<3, 2, 2, 3, 1, false, false>();
        case 3: return get_u4_kernel<3, 3, 4, 4, 1, true, false>();
        default: return get_u4_kernel<3, 4, 2, 3, 1, true, false>();
    }
}

void* u4_act_scratch(cudaStream_t st, size_t need_bytes) {
    struct Buf {
        void* p = nullptr;
        size_t cap = 0;
    };
    static std::mutex mu;
    static std::map<std::pair<int, cudaStream_t>, Buf> pool;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    Buf& b = pool[{dev, st}];
    if (b.cap < need_bytes) {
        if (b.p) cudaFree(b.p);
        const size_t cap = std::max<size_t>(need_bytes, (size_t) 128 * 4 * sizeof(U4Act<3>));
        if (cudaMalloc(&b.p, cap) != cudaSuccess) {
            cudaGetLastError();
            basalt::log::error("basalt", "q4u: out of VRAM for activation buffer");
            std::exit(1);
        }
        b.cap = cap;
    }
    return b.p;
}

// ---- Q4_U embedding decode (matches museglimmer/kernels/glue.cu embed_rows) ----

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float part[8];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(256)
q4u_embed_kernel(const uint8_t* __restrict__ table, int64_t n_rows, const int32_t* __restrict__ tokens, int E,
                 float eps, bool norm, float* __restrict__ out) {
    const int row_idx = blockIdx.x;
    const int64_t tok = tokens[row_idx];
    const int64_t nu = E / 256;
    const int64_t size = n_rows * nu;
    const int64_t ig = tok / 16;
    const int r = (int) (tok & 15);
    const int r_hi = r >> 3, r_lo = r & 7;
    const uint32_t* xq = reinterpret_cast<const uint32_t*>(table);
    const uint32_t* xd = reinterpret_cast<const uint32_t*>(table + size * 128);
    const uint8_t* xm = table + size * 132;
    float* dst = out + (int64_t) row_idx * E;
    float ss = 0.f;
    for (int64_t u = 0; u < nu; ++u) {
        const half2 dm = *reinterpret_cast<const half2*>(xd + (ig * nu + u) * 16 + r);
        const float d = __low2float(dm);
        const float min_v = __high2float(dm) * (float) xm[(ig * nu + u) * 16 + r];
        // threadIdx.x in 0..255 maps to 1 element of this 256-element unit:
        // j = idx / 64, off = idx % 64, hi_nib = off / 32, rem = off % 32, word = rem / 16, byte_in_16 = rem % 16,
        // t = byte_in_16 / 4, b = byte_in_16 % 4.
        const int idx = threadIdx.x;
        const int j = idx >> 6;
        const int off = idx & 63;
        const int hi_nib = off >> 5;
        const int rem = off & 31;
        const int word = rem >> 4;
        const int t = (rem & 15) >> 2;
        const int b = rem & 3;
        const uint32_t w = xq[((ig * nu + u) * 128 + j * 32 + r_lo * 4 + t) * 4 + word * 2 + r_hi] ^ 0x88888888u;
        const int q = (int) ((w >> (b * 8 + hi_nib * 4)) & 0xFu);
        const float val = d * (float) q - min_v;
        dst[u * 256 + idx] = val;
        ss += val * val;
    }
    if (norm) {
        const float inv = 1.0f / sqrtf(block_sum_256(ss) / (float) E + eps);
        for (int i = threadIdx.x; i < E; i += 256) dst[i] *= inv;
    }
}

// ---- Q4_U -> per-row symmetric INT8 unpack (for cuBLAS INT8 prompt path) ----

// One block a row: 8 warps take the 256-value units in turn, each warp's 32 lanes one 32-bit word (8 nibbles) a
// unit.  The row's packed words and metadata are staged once in shared memory, so the amax and quantize passes read
// the weights from global memory only once.
__global__ void __launch_bounds__(256)
q4u_to_i8_kernel(const uint8_t* __restrict__ w, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows,
                 int8_t* __restrict__ dst_codes, float* __restrict__ dst_scales) {
    const int64_t lr = blockIdx.x;
    if (lr >= n_rows) return;
    const int64_t gr = row0 + lr;
    const int64_t nu = K / 256;
    const int64_t size = total_rows * nu;
    const int64_t ig = gr / 16;
    const int r = (int) (gr & 15);
    const int r_hi = r >> 3, r_lo = r & 7;
    const uint32_t* xq = reinterpret_cast<const uint32_t*>(w);
    const uint32_t* xd = reinterpret_cast<const uint32_t*>(w + size * 128);
    const uint8_t* xm = w + size * 132;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = lane >> 3, t = (lane >> 1) & 3, wd = lane & 1;
    const int word_off = j * 128 + r_lo * 16 + t * 4 + wd * 2 + r_hi;
    const int k_base = j * 64 + wd * 16 + t * 4;
    extern __shared__ uint32_t sm[];
    uint32_t* const sw = sm;
    uint32_t* const sdm = sw + (size_t) nu * 32;
    uint8_t* const sxm = reinterpret_cast<uint8_t*>(sdm + nu);

    for (int64_t u = warp; u < nu; u += 8) {
        sw[(size_t) u * 32 + lane] = xq[(ig * nu + u) * 512 + word_off];
        if (lane == 0) {
            sdm[u] = xd[(ig * nu + u) * 16 + r];
            sxm[u] = xm[(ig * nu + u) * 16 + r];
        }
    }
    __syncthreads();

    float amax = 0.0f;
    for (int64_t u = warp; u < nu; u += 8) {
        float d = 0.0f, min_v = 0.0f;
        if (lane == 0) {
            const uint32_t dm_bits = sdm[u];
            const half2 dm = *reinterpret_cast<const half2*>(&dm_bits);
            d = __low2float(dm);
            min_v = __high2float(dm) * (float) sxm[u];
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        min_v = __shfl_sync(0xffffffffu, min_v, 0);
        const uint32_t word32 = sw[(size_t) u * 32 + lane] ^ 0x88888888u;
#pragma unroll
        for (int hi = 0; hi < 2; ++hi)
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int q = (int) ((word32 >> (b * 8 + hi * 4)) & 0xFu);
                amax = fmaxf(amax, fabsf(d * (float) q - min_v));
            }
    }
    __shared__ float rmax_sh[8];
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) rmax_sh[warp] = amax;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 8 ? rmax_sh[threadIdx.x] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) rmax_sh[0] = v;
    }
    __syncthreads();
    const float rmax = rmax_sh[0];
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    if (threadIdx.x == 0) dst_scales[lr] = rmax * (1.0f / 127.0f);

    int8_t* dst = dst_codes + lr * K;
    for (int64_t u = warp; u < nu; u += 8) {
        float d = 0.0f, min_v = 0.0f;
        if (lane == 0) {
            const uint32_t dm_bits = sdm[u];
            const half2 dm = *reinterpret_cast<const half2*>(&dm_bits);
            d = __low2float(dm);
            min_v = __high2float(dm) * (float) sxm[u];
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        min_v = __shfl_sync(0xffffffffu, min_v, 0);
        const uint32_t word32 = sw[(size_t) u * 32 + lane] ^ 0x88888888u;
        int8_t* row = dst + u * 256 + k_base;
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            uint32_t packed = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int q = (int) ((word32 >> (b * 8 + hi * 4)) & 0xFu);
                const int qi = max(-127, min(127, __float2int_rn((d * (float) q - min_v) * inv)));
                packed |= (uint32_t) (uint8_t) (int8_t) qi << (b * 8);
            }
            *reinterpret_cast<uint32_t*>(row + hi * 32) = packed;
        }
    }
}

}  // namespace

bool gemm(const wgemm::Call& c, const uint16_t* act_bf16, int T, void* stream) {
    if (T <= 0 || c.K % 256 != 0) return false;
    const bool swiglu = c.epi == wgemm::Epilogue::SwiGLU;
    if (swiglu ? (c.n != 2 || c.m[0].rows != c.m[1].rows) : (c.n < 1 || c.n > kMaxMats)) return false;
    for (int i = 0; i < c.n; ++i) {
        if (c.m[i].rows % 16 != 0) return false;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const int nu = (int) (c.K / 256);
    const U4Kernel<3> k = select_u4_kernel(T, swiglu);
    const int nsets = (T + 8 * k.ncg - 1) / (8 * k.ncg);
    const int groups = nsets * k.ncg;
    U4Act<3>* act = static_cast<U4Act<3>*>(u4_act_scratch(st, (size_t) nu * (size_t) groups * sizeof(U4Act<3>)));

    u4_quantize_bf16<3><<<dim3((unsigned) nu, (unsigned) groups), dim3(32, 8), 0, st>>>(
        act_bf16, c.K, act, nu, k.ncg, T);

    U4Mats mats{};
    mats.n = c.n;
    mats.epi = (int) c.epi;
    mats.act_out = static_cast<uint16_t*>(c.act_out);
    int blocks = 0;
    for (int i = 0; i < c.n; ++i) {
        mats.w[i] = c.m[i].w;
        mats.y[i] = c.m[i].y;
        mats.y16[i] = c.m[i].y16;
        mats.ld_y[i] = c.m[i].ld_y;
        mats.tiles[i] = (int) (c.m[i].rows / 16);
        if (!swiglu || i == 0) blocks += (mats.tiles[i] + k.tiles - 1) / k.tiles;
    }
    k.fn<<<dim3((unsigned) nsets, (unsigned) blocks), dim3(32, (unsigned) k.warps), (size_t) k.smem, st>>>(
        mats, act, nu, T);
    return true;
}

void embed_rows(const uint8_t* table, int64_t n_rows, const int32_t* tokens, int rows, int E, float rms_eps, float* out,
                bool norm, void* stream) {
    if (rows <= 0) return;
    q4u_embed_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(table, n_rows, tokens, E, rms_eps, norm, out);
}

void to_i8_slice(const uint8_t* w, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, int8_t* dst_codes,
                 float* dst_scales, void* stream) {
    if (n_rows <= 0) return;
    const size_t smem = (size_t) (K / 256) * (32 * sizeof(uint32_t) + sizeof(uint32_t) + sizeof(uint8_t));
    if (smem > 48 * 1024) {
        static const int max_smem = [] {
            int dev = 0, v = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            if (v > 48 * 1024 && cudaFuncSetAttribute(q4u_to_i8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, v) != cudaSuccess)
                v = 0;
            return v;
        }();
        if (smem > (size_t) max_smem) {
            basalt::log::error("basalt", "q4u to_i8_slice: K %lld exceeds the shared memory row cache", (long long) K);
            std::exit(1);
        }
    }
    q4u_to_i8_kernel<<<(unsigned) n_rows, 256, smem, (cudaStream_t) stream>>>(
        w, total_rows, K, row0, n_rows, dst_codes, dst_scales);
}

}  // namespace basalt::kernels::q4u
