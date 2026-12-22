// amperite/sm86/models/museglimmer/kernels/attn_prompt.cu - sm_86 twin of src/models/museglimmer/kernels/attn_prompt.cu.
// Uses cooperative cp.async staging + __syncthreads() double buffering into the same 128-byte-swizzled shared-memory
// tile layout (the chunked I8 path prefetches raw codes in registers and decodes into a double-buffered fp16 stage),
// keeping the exact same m16n8k16 fp16 FlashAttention-2 fragment math, online softmax, and gate sigmoid.
#include "basalt/kernels/narrow_bf16.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
constexpr int HD = kHeadDim;
constexpr float kLog2e = 1.4426950408889634f;
constexpr int kConsumers = 7;
constexpr int kThreads = kConsumers * 32;

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_h(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void add_hacc(const unsigned (&h)[2], float (&s)[4]) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
    s[0] += a.x;
    s[1] += a.y;
    s[2] += b.x;
    s[3] += b.y;
}
__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, bool valid) {
    const unsigned n = valid ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(su32(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async4_z(void* dst, const void* src, bool valid) {
    const unsigned n = valid ? 4u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(su32(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <int kKeys> __device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

struct PromptArgs {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    int big, small, split;
    int valid_cells;
};

template <int KF, int kKeys, int kStages>
struct Cfg {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr bool kAsyncI8 = KF == (int) KvType::I8 && kStages >= 2;
    static constexpr int kStage = 2 * kKeys * HD * 2;
    static constexpr int kRawI8Row = HD + 2 * (HD / kKvGroup);   // codes + fp16 scales per head (132 B for HD=128)
    static constexpr int kRawI8Stage = 2 * kKeys * kRawI8Row;
    static constexpr size_t smem() {
        return kAsyncI8 ? (size_t) kStage + (size_t) kStages * kRawI8Stage : (size_t) kStages * kStage;
    }
};

template <int kKeys, int kWarps = kConsumers>
__device__ __forceinline__ void load_raw_i8(uint8_t* raw, const SegKv& kv, int n_kv, int h, int c0, int cap,
                                            int valid_cells, int tid) {
    constexpr int kThr = kWarps * 32;
    constexpr int chunks_per_row = HD / 16;   // 8 x 16B code chunks
    constexpr int total_c = 2 * kKeys * chunks_per_row;
    for (int i = tid; i < total_c; i += kThr) {
        const int part = i / (kKeys * chunks_per_row);
        const int rem = i - part * (kKeys * chunks_per_row);
        const int r = rem / chunks_per_row;
        const int c16 = rem - r * chunks_per_row;
        const int cell = c0 + r;
        const bool ok = cell >= 0 && cell < valid_cells && cell < cap;
        const uint8_t* base = static_cast<const uint8_t*>(part == 0 ? kv.k : kv.v);
        const int64_t stride = part == 0 ? kv.cs : kv.vcs;
        const uint8_t* src = base + (int64_t) (ok ? cell : 0) * stride + (int64_t) h * HD + 16 * c16;
        uint8_t* dst = raw + (part * kKeys + r) * HD + 16 * c16;
        cp_async16_z(dst, src, ok);
    }
    constexpr int sc_bytes = (HD / kKvGroup) * 2;
    constexpr int total_s = 2 * kKeys;
    uint8_t* sc_dst_base = raw + 2 * kKeys * HD;
    for (int i = tid; i < total_s; i += kThr) {
        const int part = i / kKeys;
        const int r = i - part * kKeys;
        const int cell = c0 + r;
        const bool ok = cell >= 0 && cell < valid_cells && cell < cap;
        const uint8_t* base = static_cast<const uint8_t*>(part == 0 ? kv.k : kv.v);
        const int64_t stride = part == 0 ? kv.cs : kv.vcs;
        const uint8_t* src = base + (int64_t) (ok ? cell : 0) * stride + (int64_t) n_kv * HD + (int64_t) h * sc_bytes;
        cp_async4_z(sc_dst_base + i * sc_bytes, src, ok);
    }
}

template <int kKeys, int kWarps = kConsumers>
__device__ __forceinline__ void decode_raw_i8(const uint8_t* raw, __half* stage, int tid) {
    constexpr int kThr = kWarps * 32;
    constexpr int chunks_per_row = HD / 8;
    constexpr int total = 2 * kKeys * chunks_per_row;
    const __half* sc_base = reinterpret_cast<const __half*>(raw + 2 * kKeys * HD);
    const __half2 bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
    for (int i = tid; i < total; i += kThr) {
        const int part = i / (kKeys * chunks_per_row);
        const int rem = i - part * (kKeys * chunks_per_row);
        const int r = rem / chunks_per_row;
        const int c8 = rem - r * chunks_per_row;
        const uint2 w2 = *reinterpret_cast<const uint2*>(raw + (part * kKeys + r) * HD + 8 * c8);
        const __half sc = sc_base[(part * kKeys + r) * (HD / kKvGroup) + (8 * c8) / kKvGroup];
        const __half2 sc2 = __half2(sc, sc);
        const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
        unsigned q[4];
        q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
        q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
        q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
        q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
            q[k] = *reinterpret_cast<const unsigned*>(&v);
        }
        *reinterpret_cast<uint4*>(stage + part * kKeys * HD + sw<kKeys>(r, 8 * c8)) = make_uint4(q[0], q[1], q[2], q[3]);
    }
}

template <int KF, int kKeys, int kWarps = kConsumers>
__device__ __forceinline__ void load_tile_direct(__half* stage, const SegKv& kv, int h, int c0, int cap,
                                                 int valid_cells, int tid) {
    // 2 parts (K, V) x kKeys rows x (HD / 8 = 16) 16-byte chunks
    constexpr int chunks_per_row = HD / 8;
    constexpr int total = 2 * kKeys * chunks_per_row;
    for (int i = tid; i < total; i += kWarps * 32) {
        const int part = i / (kKeys * chunks_per_row);
        const int rem = i - part * (kKeys * chunks_per_row);
        const int r = rem / chunks_per_row;
        const int c8 = rem - r * chunks_per_row;
        const int cell = c0 + r;
        const bool ok = cell >= 0 && cell < valid_cells && cell < cap;
        const uint8_t* base = static_cast<const uint8_t*>(part == 0 ? kv.k : kv.v);
        const int64_t stride = part == 0 ? kv.cs : kv.vcs;
        const uint8_t* src = base + (int64_t) (ok ? cell : 0) * stride + ((int64_t) h * HD + 8 * c8) * 2;
        __half* dst = stage + part * kKeys * HD + sw<kKeys>(r, 8 * c8);
        cp_async16_z(dst, src, ok);
    }
}

template <int KF, int kKeys>
__device__ __forceinline__ void load_tile_convert(__half* stage, const SegKv& kv, int n_kv, int h, int c0, int cap,
                                                  int valid_cells, int tid) {
    constexpr int chunks_per_row = HD / 8;
    constexpr int total = 2 * kKeys * chunks_per_row;
    constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    for (int i = tid; i < total; i += kThreads) {
        const int part = i / (kKeys * chunks_per_row);
        const int rem = i - part * (kKeys * chunks_per_row);
        const int r = rem / chunks_per_row;
        const int c8 = rem - r * chunks_per_row;
        const int cell = c0 + r;
        const bool ok = cell >= 0 && cell < valid_cells && cell < cap;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
            const uint8_t* base = static_cast<const uint8_t*>(part == 0 ? kv.k : kv.v);
            const int64_t stride = part == 0 ? kv.cs : kv.vcs;
            const uint8_t* rowp = base + (int64_t) cell * stride;
            const uint8_t* codes = rowp + (int64_t) h * kRowB;
            if constexpr (KF == (int) KvType::N4) {
                const uint8_t sc = rowp[(int64_t) n_kv * kRowB + h * (HD / kKvGroup4) + c8 / 2];
                out = kv4_decode8(*reinterpret_cast<const uint32_t*>(codes + 4 * c8), sc);
            } else if constexpr (KF == (int) KvType::F8) {
                const uint2 w2 = *reinterpret_cast<const uint2*>(codes + 8 * c8);
                const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                 *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
            } else {
                const uint2 w2 = *reinterpret_cast<const uint2*>(codes + 8 * c8);
                const __half* scales = reinterpret_cast<const __half*>(rowp + (int64_t) n_kv * HD);
                const __half sc = scales[h * (HD / kKvGroup) + (8 * c8) / kKvGroup];
                const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                unsigned q[4];
                q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                    q[k] = *reinterpret_cast<const unsigned*>(&v);
                }
                out = make_uint4(q[0], q[1], q[2], q[3]);
            }
        }
        *reinterpret_cast<uint4*>(stage + part * kKeys * HD + sw<kKeys>(r, 8 * c8)) = out;
    }
}

template <int KF, int kKeys, int kStages, int kWarps = kConsumers, int kMinBlks = 1>
__global__ void __launch_bounds__(kWarps * 32, kMinBlks)
    attn_prompt_kernel(const PromptArgs a, int rows) {
    using C = Cfg<KF, kKeys, kStages>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;
    extern __shared__ __align__(1024) uint8_t sm[];
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kWarps / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const int active = (P * G + 15) / 16;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    const auto stage_ptr = [&](int s) { return reinterpret_cast<__half*>(sm + s * C::kStage); };

    int rlo[2] = {}, rhi[2] = {}, rrow[2] = {}, rhead[2] = {};
    bool rok[2] = {};
    unsigned qf[KS][4];
    float o[NT][4];
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    if (wp < active) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = wp * 16 + g + 8 * e;
            rok[e] = rr < P * G;
            rrow[e] = rok[e] ? first + rr % P : last;
            rhead[e] = h * G + (rok[e] ? rr / P : 0);
            const int p = (int) a.pos0 + rrow[e];
            rhi[e] = p;
            rlo[e] = W > 0 ? p - W + 1 : 0;
        }
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
                qf[ks][r] = h2(v.x, v.y);
            }
#pragma unroll
        for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    }

    const auto qk = [&](const __half* Kt, float (&s)[NK][4]) {
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
    };
    const auto soft_pv = [&](int tile, const float (&s)[NK][4], const __half* Vt) {
        const int tile_lo = tile * kKeys, tile_hi = tile_lo + kKeys - 1;
        const bool need_mask = tile_lo < rlo[0] || tile_lo < rlo[1] || tile_hi > rhi[0] || tile_hi > rhi[1];
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    if (need_mask) {
                        const int key = tile_lo + nt * 8 + 2 * t + c;
                        const bool ok = key >= rlo[e] && key <= rhi[e];
                        v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    } else {
                        v[nt][c] = s[nt][2 * e + c] * kLog2e;
                    }
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    };

    if constexpr (C::kDirect) {
        const int ntiles = t1 - t0 + 1;
        load_tile_direct<KF, kKeys, kWarps>(stage_ptr(0), cache, h, cell0(t0), cap, a.valid_cells, tid);
        cp_commit();
        for (int i = 0; i < ntiles; ++i) {
            const int cur = i % kStages;
            if (i + 1 < ntiles) {
                load_tile_direct<KF, kKeys, kWarps>(stage_ptr((i + 1) % kStages), cache, h, cell0(t0 + i + 1), cap,
                                                    a.valid_cells, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            if (wp < active) {
                float sc[NK][4] = {};
                const __half* st = stage_ptr(cur);
                qk(st, sc);
                soft_pv(t0 + i, sc, st + kKeys * HD);
            }
            __syncthreads();
        }
    } else if constexpr (C::kAsyncI8) {
        const int ntiles = t1 - t0 + 1;
        uint8_t* const raw0 = sm + C::kStage;
        __half* const st = stage_ptr(0);
        load_raw_i8<kKeys, kWarps>(raw0, cache, n_kv, h, cell0(t0), cap, a.valid_cells, tid);
        cp_commit();
        for (int i = 0; i < ntiles; ++i) {
            const int cur = i % kStages;
            if (i + 1 < ntiles) {
                load_raw_i8<kKeys, kWarps>(raw0 + ((i + 1) % kStages) * C::kRawI8Stage, cache, n_kv, h, cell0(t0 + i + 1),
                                           cap, a.valid_cells, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            decode_raw_i8<kKeys, kWarps>(raw0 + cur * C::kRawI8Stage, st, tid);
            __syncthreads();
            if (wp < active) {
                float sc[NK][4] = {};
                qk(st, sc);
                soft_pv(t0 + i, sc, st + kKeys * HD);
            }
            __syncthreads();
        }
    } else {
        for (int tile = t0; tile <= t1; ++tile) {
            __half* st = stage_ptr(0);
            load_tile_convert<KF, kKeys>(st, cache, n_kv, h, cell0(tile), cap, a.valid_cells, tid);
            __syncthreads();
            if (wp < active) {
                float sc[NK][4] = {};
                qk(st, sc);
                soft_pv(tile, sc, st + kKeys * HD);
            }
            __syncthreads();
        }
    }

    if (wp >= active) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

template <int kWarps = kConsumers>
int shape(PromptArgs& a, int rows, int G) {
    int dev = 0, sms = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.sh.n_kv, per = 16 * kWarps / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

template <int kKeys, int kWarps, int kFlushTiles, int kMinBlks = 2, bool kWindow = false>
__global__ void __launch_bounds__(kWarps * 32, kMinBlks)
    attn_prompt_i8_chunked_kernel(const PromptArgs a, int rows) {
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;
    static constexpr int kThr = kWarps * 32;
    static constexpr int kStageH = 2 * kKeys * HD;
    static constexpr int kChunks = 2 * kKeys * (HD / 16);
    static constexpr int kSlots = (kChunks + kThr - 1) / kThr;
    static constexpr int kScBytes = (HD / kKvGroup) * 2;
    extern __shared__ __align__(1024) uint8_t sm[];
    const int n_head = a.sh.n_head, n_kv = a.sh.n_kv, G = n_head / n_kv;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int b = blockIdx.x, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kWarps / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const int active = (P * G + 15) / 16;
    const int W = kWindow ? a.sh.window : 0;
    const int kmax = (int) a.pos0 + last;
    const int kmin = kWindow ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const int t0 = kmin / kKeys;
    const int ntiles = kmax / kKeys - t0 + 1;
    const int cap = (int) a.kv.cap, kbase = kmin - kmin % cap;
    __half* const stage = reinterpret_cast<__half*>(sm);

    int rlo[2] = {}, rhi[2] = {};
    unsigned qf[KS][4];
    unsigned o16[NT][2];
    float m_w[2] = {-INFINITY, -INFINITY}, l_w[2] = {0.f, 0.f};
    float m_g[2] = {-INFINITY, -INFINITY}, l_g[2] = {0.f, 0.f};
    if (wp < active) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = wp * 16 + g + 8 * e;
            const bool ok = rr < P * G;
            const int rrow = ok ? first + rr % P : last;
            const int rhead = h * G + (ok ? rr / P : 0);
            const int p = (int) a.pos0 + rrow;
            rhi[e] = p;
            if constexpr (kWindow) rlo[e] = max(0, p - W + 1);
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                const float2 v0 = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow * n_head + rhead) * HD + ks * 16 + 2 * t);
                const float2 v1 = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow * n_head + rhead) * HD + ks * 16 + 2 * t + 8);
                qf[ks][e] = h2(v0.x, v0.y);
                qf[ks][e + 2] = h2(v1.x, v1.y);
            }
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) o16[i][0] = o16[i][1] = 0u;
    }

    const auto cell_at = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    const auto issue = [&](int tile, uint4 (&cd)[kSlots], __half (&sc)[kSlots]) {
        const int c0 = cell_at(tile);
#pragma unroll
        for (int slot = 0; slot < kSlots; ++slot) {
            const int ci = tid + slot * kThr;
            cd[slot] = make_uint4(0u, 0u, 0u, 0u);
            sc[slot] = __ushort_as_half(0);
            if (ci >= kChunks) continue;
            const int part = ci / (kKeys * 8), rem = ci - part * kKeys * 8;
            const int r = rem >> 3, c16 = rem & 7;
            const int cell = c0 + r;
            if (cell < 0 || cell >= a.valid_cells || cell >= cap) continue;
            const uint8_t* base = static_cast<const uint8_t*>(part == 0 ? a.kv.k : a.kv.v);
            const int64_t stride = part == 0 ? a.kv.cs : a.kv.vcs;
            const uint8_t* rowp = base + (int64_t) cell * stride;
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(rowp + (int64_t) h * HD + 16 * c16));
            cd[slot] = v;
            sc[slot] = __ldg(reinterpret_cast<const __half*>(rowp + (int64_t) n_kv * HD + (int64_t) h * kScBytes) +
                             (c16 >> 2));
        }
    };
    const auto decode_into = [&](__half* dst, const uint4 (&cd)[kSlots], const __half (&sc)[kSlots]) {
#pragma unroll
        for (int slot = 0; slot < kSlots; ++slot) {
            const int ci = tid + slot * kThr;
            if (ci >= kChunks) continue;
            const int part = ci / (kKeys * 8), rem = ci - part * kKeys * 8;
            const int r = rem >> 3, c16 = rem & 7;
            const __half2 sc2 = __half2(sc[slot], sc[slot]);
            const __half2 bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const unsigned w0 = (u == 0 ? cd[slot].x : cd[slot].z) ^ 0x80808080u;
                const unsigned w1 = (u == 0 ? cd[slot].y : cd[slot].w) ^ 0x80808080u;
                unsigned q[4];
                q[0] = __byte_perm(w0, 0x64646464u, 0x5140);
                q[1] = __byte_perm(w0, 0x64646464u, 0x7362);
                q[2] = __byte_perm(w1, 0x64646464u, 0x5140);
                q[3] = __byte_perm(w1, 0x64646464u, 0x7362);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                    q[k] = *reinterpret_cast<const unsigned*>(&v);
                }
                *reinterpret_cast<uint4*>(dst + part * kKeys * HD + sw<kKeys>(r, 16 * c16 + 8 * u)) =
                    make_uint4(q[0], q[1], q[2], q[3]);
            }
        }
    };

    auto flush_merge = [&](bool first_flush, bool final_flush) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float lwt = qsum(l_w[e]);
            const int rr = wp * 16 + g + 8 * e;
            if (rr >= P * G) continue;
            const int rrow = first + rr % P;
            const int rhead = h * G + rr / P;
            const float mn = fmaxf(m_g[e], m_w[e]);
            const float cg = (first_flush || m_g[e] == -INFINITY) ? 0.f : ex2(m_g[e] - mn);
            const float cw = (m_w[e] == -INFINITY) ? 0.f : ex2(m_w[e] - mn);
            const float l_new = l_g[e] * cg + lwt * cw;
            const float inv = l_new > 0.f ? (1.0f / l_new) : 0.f;
            const float ag = (l_g[e] * cg) * inv;
            const float aw = cw * inv;
            float* op = a.out + ((size_t) rrow * n_head + rhead) * HD + 2 * t;
            const float* gt = final_flush ? (a.gate + (size_t) rrow * a.ld_gate + (size_t) rhead * HD + 2 * t) : nullptr;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(&o16[dt][e]));
                float r0, r1;
                if (first_flush) {
                    r0 = ov.x * aw;
                    r1 = ov.y * aw;
                } else {
                    const float2 prev = *reinterpret_cast<const float2*>(op + dt * 8);
                    r0 = prev.x * ag + ov.x * aw;
                    r1 = prev.y * ag + ov.y * aw;
                }
                if (final_flush) {
                    const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
                    r0 *= 1.0f / (1.0f + expf(-gv.x));
                    r1 *= 1.0f / (1.0f + expf(-gv.y));
                }
                *reinterpret_cast<float2*>(op + dt * 8) = make_float2(r0, r1);
                if (!final_flush) o16[dt][e] = 0u;
            }
            m_g[e] = mn;
            l_g[e] = l_new;
            m_w[e] = -INFINITY;
            l_w[e] = 0.f;
        }
    };

    uint4 cd[kSlots];
    __half sc[kSlots];
    issue(t0, cd, sc);
    decode_into(stage, cd, sc);
    __syncthreads();
    bool flushed_once = false;
    for (int i = 0; i < ntiles; ++i) {
        if (i + 1 < ntiles) issue(t0 + i + 1, cd, sc);
        const __half* st = stage + (i & 1) * kStageH;
        if (wp < active) {
            float s[NK][4] = {};
            // 2x-rate FP16-accumulate QK MMA flushed to FP32 every 32 dimensions.
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                unsigned h0[2], h1[2];
#pragma unroll
                for (int kg = 0; kg < KS / 2; ++kg) {
                    h0[0] = h0[1] = h1[0] = h1[1] = 0u;
#pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        const int ks = kg * 2 + kk;
                        unsigned b0, b1, b2, b3;
                        ldsm4(b0, b1, b2, b3,
                              st + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                        mma_h(h0, qf[ks], b0, b1);
                        mma_h(h1, qf[ks], b2, b3);
                    }
                    add_hacc(h0, s[2 * kb]);
                    add_hacc(h1, s[2 * kb + 1]);
                }
            }
            const int tile_lo = (t0 + i) * kKeys, tile_hi = tile_lo + kKeys - 1;
            float corr_e[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const bool need_mask = tile_hi > rhi[e] || (kWindow && tile_lo < rlo[e]);
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < NK; ++nt) {
                    float v0 = s[nt][2 * e] * kLog2e, v1 = s[nt][2 * e + 1] * kLog2e;
                    if (need_mask) {
                        const int k0 = tile_lo + nt * 8 + 2 * t;
                        if constexpr (kWindow) {
                            if (k0 < rlo[e] || k0 > rhi[e]) v0 = -INFINITY;
                            if (k0 + 1 < rlo[e] || k0 + 1 > rhi[e]) v1 = -INFINITY;
                        } else {
                            if (k0 > rhi[e]) v0 = -INFINITY;
                            if (k0 + 1 > rhi[e]) v1 = -INFINITY;
                        }
                    }
                    s[nt][2 * e] = v0;
                    s[nt][2 * e + 1] = v1;
                    mx = fmaxf(mx, fmaxf(v0, v1));
                }
                mx = qmax(mx);
                const float mn = fmaxf(m_w[e], mx);
                const float corr = (m_w[e] == -INFINITY || mn == -INFINITY) ? 0.f : ex2(m_w[e] - mn);
                corr_e[e] = corr;
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < NK; ++nt) {
                    const float p0 = s[nt][2 * e] == -INFINITY ? 0.f : ex2(s[nt][2 * e] - mn);
                    const float p1 = s[nt][2 * e + 1] == -INFINITY ? 0.f : ex2(s[nt][2 * e + 1] - mn);
                    s[nt][2 * e] = p0;
                    s[nt][2 * e + 1] = p1;
                    sum += p0 + p1;
                }
                l_w[e] = l_w[e] * corr + sum;
                m_w[e] = mn;
            }
            const __half2 c0 = __float2half2_rn(corr_e[0]), c1 = __float2half2_rn(corr_e[1]);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                const __half2 a16 = __hmul2(*reinterpret_cast<const __half2*>(&o16[dt][0]), c0);
                const __half2 b16 = __hmul2(*reinterpret_cast<const __half2*>(&o16[dt][1]), c1);
                o16[dt][0] = *reinterpret_cast<const unsigned*>(&a16);
                o16[dt][1] = *reinterpret_cast<const unsigned*>(&b16);
            }
            const __half* Vt = st + kKeys * HD;
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                const unsigned pa[4] = {
                    h2(s[2 * kb][0], s[2 * kb][1]), h2(s[2 * kb][2], s[2 * kb][3]),
                    h2(s[2 * kb + 1][0], s[2 * kb + 1][1]), h2(s[2 * kb + 1][2], s[2 * kb + 1][3])};
#pragma unroll
                for (int dt = 0; dt < NT; dt += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                                 : "+r"(o16[dt][0]), "+r"(o16[dt][1])
                                 : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                                 : "+r"(o16[dt + 1][0]), "+r"(o16[dt + 1][1])
                                 : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "r"(b2), "r"(b3));
                }
            }
            if ((i + 1) % kFlushTiles == 0 && (i + 1) < ntiles) {
                flush_merge(!flushed_once, false);
                flushed_once = true;
            }
        }
        if (i + 1 < ntiles) decode_into(stage + ((i + 1) & 1) * kStageH, cd, sc);
        __syncthreads();
    }
    if (wp < active) flush_merge(!flushed_once, true);
}

template <int kKeys, int kWarps, int kFlushTiles, int kMinBlks = 2, bool kWindow = false>
void launch_i8_chunked(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = Cfg<(int) KvType::I8, kKeys, 2>;
    static constexpr size_t kSmem = (size_t) 2 * C::kStage;
    static_assert(kSmem * kMinBlks <= 100 * 1024, "smem budget");
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes(KvType::I8, a.sh.n_kv, HD);
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    a.valid_cells = (int) std::min<int64_t>(kv.cap, a.pos0 + rows);
    const dim3 grid((unsigned) shape<kWarps>(a, rows, G));
    const auto kernel = attn_prompt_i8_chunked_kernel<kKeys, kWarps, kFlushTiles, kMinBlks, kWindow>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
    bk::launch_pdl(kernel, grid, dim3(kWarps * 32), kSmem, st, a, rows);
}

template <int KF, int kKeys, int kStages, int kWarps = kConsumers, int kMinBlks = 1>
void launch(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = Cfg<KF, kKeys, kStages>;
    static_assert(C::smem() * kMinBlks <= 100 * 1024, "smem budget");
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    a.valid_cells = (int) std::min<int64_t>(kv.cap, a.pos0 + rows);
    const dim3 grid((unsigned) shape<kWarps>(a, rows, G));
    const auto kernel = attn_prompt_kernel<KF, kKeys, kStages, kWarps, kMinBlks>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    bk::launch_pdl(kernel, grid, dim3(kWarps * 32), C::smem(), st, a, rows);
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || (16 * kConsumers) % G ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    PromptArgs a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, 0, 0, 0, 0};
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
    if (p.kv_type == KvType::F16) {
        if ((16 * 8) % G == 0) launch<F16, 32, 2, 8, 2>(a, rows, G, st);
        else launch<F16, 48, 2>(a, rows, G, st);
    } else if (p.kv_type == KvType::I8) {
        if ((16 * 8) % G == 0 && rows >= 512) {
            if (p.sh.window > 0)
                launch_i8_chunked<32, 8, 128, 2, true>(a, rows, G, st);
            else if (p.pos0 + rows >= 4096)
                launch_i8_chunked<32, 16, 128, 1, false>(a, rows, G, st);
            else
                launch<I8, 32, 2, 8, 2>(a, rows, G, st);
        } else launch<I8, 96, 2>(a, rows, G, st);
    } else if (p.kv_type == KvType::N4) launch<N4, 32, 1>(a, rows, G, st);
    else launch<F8, 48, 1>(a, rows, G, st);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

namespace {

__global__ void nvfp4_to_bf16_slice_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                           int64_t K, int64_t row0, int64_t n_rows, uint16_t* __restrict__ dst) {
    const int64_t ng = K / 16;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * ng) return;
    const int64_t rl = i / ng, gi = i - rl * ng;
    const int64_t r = row0 + rl;
    const unsigned sb = __ldg(scales + bk::nvfp4p::scale_index(r, gi, K));
    const unsigned sc = bk::e4m3x2_bf16x2(sb | (sb << 8));
    const uint2 c = __ldg(reinterpret_cast<const uint2*>(codes + r * (K / 2) + gi * 8));
    unsigned h[8];
    bk::e2m1x8_bf16x2_scaled(c.x, sc, *reinterpret_cast<unsigned(*)[4]>(h));
    bk::e2m1x8_bf16x2_scaled(c.y, sc, *reinterpret_cast<unsigned(*)[4]>(h + 4));
    uint4* d = reinterpret_cast<uint4*>(dst + rl * K + gi * 16);
    d[0] = make_uint4(h[0], h[1], h[2], h[3]);
    d[1] = make_uint4(h[4], h[5], h[6], h[7]);
}

__global__ void swiglu_bf16_slice_kernel(const float2* __restrict__ g, const float2* __restrict__ u,
                                         unsigned* __restrict__ out, int64_t rows, int64_t cols2, int64_t ld_out2) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols2) return;
    const int64_t r = i / cols2, c = i - r * cols2;
    const float2 gv = g[i], uv = u[i];
    const float x0 = gv.x / (1.0f + __expf(-gv.x)) * uv.x;
    const float x1 = gv.y / (1.0f + __expf(-gv.y)) * uv.y;
    const __nv_bfloat162 b = __floats2bfloat162_rn(x0, x1);
    out[r * ld_out2 + c] = *reinterpret_cast<const unsigned*>(&b);
}

// Fast exact E2M1 -> FP16 (lo byte is always 0), folded with E4M3 * tensor_scale for CUBLAS_COMPUTE_16F.
__device__ __forceinline__ void e2m1x8_f16x2_scaled(unsigned w, half2 sc, half2 (&h)[4]) {
    const unsigned idx = w & 0x77777777u;
    const unsigned hi0 = __byte_perm(0x3E3C3800u, 0x46444240u, idx);
    const unsigned hi1 = __byte_perm(0x3E3C3800u, 0x46444240u, idx >> 16);
    const unsigned h0 = ((hi0 & 0x000000FFu) << 8) | ((hi0 & 0x0000FF00u) << 16) | ((w << 12) & 0x8000u) | ((w << 24) & 0x80000000u);
    const unsigned h1 = ((hi0 & 0x00FF0000u) >> 8) | (hi0 & 0xFF000000u)         | ((w << 4)  & 0x8000u) | ((w << 16) & 0x80000000u);
    const unsigned h2 = ((hi1 & 0x000000FFu) << 8) | ((hi1 & 0x0000FF00u) << 16) | ((w >> 4)  & 0x8000u) | ((w << 8)  & 0x80000000u);
    const unsigned h3 = ((hi1 & 0x00FF0000u) >> 8) | (hi1 & 0xFF000000u)         | ((w >> 12) & 0x8000u) | (w         & 0x80000000u);
    h[0] = __hmul2(*reinterpret_cast<const half2*>(&h0), sc);
    h[1] = __hmul2(*reinterpret_cast<const half2*>(&h1), sc);
    h[2] = __hmul2(*reinterpret_cast<const half2*>(&h2), sc);
    h[3] = __hmul2(*reinterpret_cast<const half2*>(&h3), sc);
}

__global__ void nvfp4_to_f16_slice_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                          const float* __restrict__ gs_ptr, int64_t K, int64_t row0, int64_t n_rows,
                                          uint16_t* __restrict__ dst) {
    const int64_t ng = K / 16;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * ng) return;
    const int64_t rl = i / ng, gi = i - rl * ng;
    const int64_t r = row0 + rl;
    const unsigned sb = __ldg(scales + bk::nvfp4p::scale_index(r, gi, K));
    const __half sh = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sb, __NV_E4M3));
    const float gs = __ldg(gs_ptr);
    const half2 sc = __float2half2_rn(__half2float(sh) * gs);
    const uint2 c = __ldg(reinterpret_cast<const uint2*>(codes + r * (K / 2) + gi * 8));
    half2 h[8];
    e2m1x8_f16x2_scaled(c.x, sc, *reinterpret_cast<half2(*)[4]>(h));
    e2m1x8_f16x2_scaled(c.y, sc, *reinterpret_cast<half2(*)[4]>(h + 4));
    uint4* d = reinterpret_cast<uint4*>(dst + rl * K + gi * 16);
    d[0] = *reinterpret_cast<const uint4*>(h);
    d[1] = *reinterpret_cast<const uint4*>(h + 4);
}

__global__ void rms_norm_f16_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, int64_t K,
                                    uint16_t* __restrict__ out) {
    __shared__ float red[16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* r = x + (int64_t) blockIdx.x * K;
    half2* d = reinterpret_cast<half2*>(out + (int64_t) blockIdx.x * K);
    const int64_t K4 = K >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(r);
    float ss = 0.0f;
    for (int64_t i = tid; i < K4; i += blockDim.x) {
        const float4 v = r4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? red[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        red[0] = rsqrtf(t / (float) K + eps);
    }
    __syncthreads();
    const float inv = red[0];
    const float4* w4 = reinterpret_cast<const float4*>(w);
    for (int64_t i = tid; i < K4; i += blockDim.x) {
        const float4 v = r4[i], gv = w4[i];
        d[2 * i] = __floats2half2_rn(v.x * inv * gv.x, v.y * inv * gv.y);
        d[2 * i + 1] = __floats2half2_rn(v.z * inv * gv.z, v.w * inv * gv.w);
    }
}

__global__ void f32_to_f16_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
    const half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    dst[i] = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}

__global__ void f16_to_f32_kernel(const uint2* __restrict__ src, float4* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 u = src[i];
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    dst[i] = make_float4(a.x, a.y, b.x, b.y);
}

__global__ void swiglu_f16_slice_kernel(const half2* __restrict__ g, const half2* __restrict__ u,
                                        half2* __restrict__ out, int64_t rows, int64_t cols2, int64_t ld_out2) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols2) return;
    const int64_t r = i / cols2, c = i - r * cols2;
    const float2 gv = __half22float2(g[i]), uv = __half22float2(u[i]);
    const float x0 = gv.x / (1.0f + __expf(-gv.x)) * uv.x;
    const float x1 = gv.y / (1.0f + __expf(-gv.y)) * uv.y;
    out[r * ld_out2 + c] = __floats2half2_rn(x0, x1);
}

// Fast 1-pass NVFP4 -> symmetric per-row INT8 plane (uint32 monotonic UE4M3 max + bit-shift decode + 128 thr/blk).
// Supports K <= 2048 * 16 = 32768.
__global__ void nvfp4_to_i8_slice_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                         const float* __restrict__ gs_ptr, int64_t K, int64_t row0, int64_t n_rows,
                                         int8_t* __restrict__ dst, float* __restrict__ row_sc) {
    constexpr int kMaxNg = 2048;
    __shared__ uint8_t srow[kMaxNg];
    __shared__ unsigned red[8];
    const int64_t rl = blockIdx.x;
    if (rl >= n_rows) return;
    const int64_t r = row0 + rl;
    const int64_t ng = K / 16;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    unsigned mx = 0u;
    for (int64_t gi = tid; gi < ng; gi += blockDim.x) {
        const unsigned sb = __ldg(scales + bk::nvfp4p::scale_index(r, gi, K)) & 0x7Fu;
        srow[gi] = (uint8_t) sb;
        mx = max(mx, sb);
    }
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        unsigned t = lane < (blockDim.x >> 5) ? red[lane] : 0u;
        for (int o = 4; o > 0; o >>= 1) t = max(t, __shfl_xor_sync(0xffffffffu, t, o));
        red[0] = t;
    }
    __syncthreads();
    const unsigned hs_m = red[0] << 7;
    const float rmax = __half2float(*reinterpret_cast<const __half*>(&hs_m)) * 256.0f;
    const float inv = rmax > 0.0f ? (127.0f / (12.0f * rmax)) : 0.0f;
    if (tid == 0) row_sc[rl] = rmax * (6.0f / 127.0f) * __ldg(gs_ptr);
    const uint8_t* crow = codes + r * (K / 2);
    uint4* drow = reinterpret_cast<uint4*>(dst + rl * K);
    static constexpr float kE2M1x2[8] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f};
    for (int64_t gi = tid; gi < ng; gi += blockDim.x) {
        const unsigned hs = ((unsigned) srow[gi]) << 7;
        const float sv = __half2float(*reinterpret_cast<const __half*>(&hs)) * 256.0f;
        const float f = sv * inv;
        const uint2 c = __ldg(reinterpret_cast<const uint2*>(crow + gi * 8));
        auto pack4 = [&](unsigned word) -> unsigned {
            const float f0 = kE2M1x2[word & 7u] * ((word & 8u) ? -f : f);
            const float f1 = kE2M1x2[(word >> 4) & 7u] * ((word & 0x80u) ? -f : f);
            const float f2 = kE2M1x2[(word >> 8) & 7u] * ((word & 0x800u) ? -f : f);
            const float f3 = kE2M1x2[(word >> 12) & 7u] * ((word & 0x8000u) ? -f : f);
            return (unsigned) (__float2int_rn(f0) & 0xFF) | ((unsigned) (__float2int_rn(f1) & 0xFF) << 8) |
                   ((unsigned) (__float2int_rn(f2) & 0xFF) << 16) | ((unsigned) (__float2int_rn(f3) & 0xFF) << 24);
        };
        drow[gi] = make_uint4(pack4(c.x), pack4(c.x >> 16), pack4(c.y), pack4(c.y >> 16));
    }
}

__global__ void swiglu_bf16_in_out_slice_kernel(const __nv_bfloat162* __restrict__ g, const __nv_bfloat162* __restrict__ u,
                                                __nv_bfloat162* __restrict__ out, int64_t rows, int64_t cols2,
                                                int64_t ld_out2) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols2) return;
    const int64_t r = i / cols2, c = i - r * cols2;
    const float2 gv = __bfloat1622float2(g[i]), uv = __bfloat1622float2(u[i]);
    const float x0 = gv.x / (1.0f + __expf(-gv.x)) * uv.x;
    const float x1 = gv.y / (1.0f + __expf(-gv.y)) * uv.y;
    out[r * ld_out2 + c] = __floats2bfloat162_rn(x0, x1);
}

// Fused RMSNorm -> symmetric per-row INT8 plane (1 kernel instead of rms_norm_rows + i8::quantize).
__global__ void rms_norm_i8_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, int64_t K,
                                   int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4* r4 = reinterpret_cast<const float4*>(x + (int64_t) blockIdx.x * K);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const int64_t K4 = K >> 2;
    float ss = 0.0f;
    for (int64_t i = tid; i < K4; i += blockDim.x) {
        const float4 v = r4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? red[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        red[0] = rsqrtf(t / (float) K + eps);
    }
    __syncthreads();
    const float inv = red[0];
    float amax = 0.0f;
    for (int64_t i = tid; i < K4; i += blockDim.x) {
        const float4 v = r4[i], gv = w4[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x * inv * gv.x), fabsf(v.y * inv * gv.y)),
                                 fmaxf(fabsf(v.z * inv * gv.z), fabsf(v.w * inv * gv.w))));
    }
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? red[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        red[0] = t;
    }
    __syncthreads();
    const float mx = red[0];
    const float qscale = mx > 0.0f ? (127.0f / mx) : 0.0f;
    const float s = inv * qscale;
    if (tid == 0) scales[blockIdx.x] = mx * (1.0f / 127.0f);
    uint32_t* dst = reinterpret_cast<uint32_t*>(codes + (int64_t) blockIdx.x * K);
    for (int64_t i = tid; i < K4; i += blockDim.x) {
        const float4 v = r4[i], gv = w4[i];
        const int q0 = max(-127, min(127, __float2int_rn(v.x * gv.x * s)));
        const int q1 = max(-127, min(127, __float2int_rn(v.y * gv.y * s)));
        const int q2 = max(-127, min(127, __float2int_rn(v.z * gv.z * s)));
        const int q3 = max(-127, min(127, __float2int_rn(v.w * gv.w * s)));
        dst[i] = (unsigned) (q0 & 0xFF) | ((unsigned) (q1 & 0xFF) << 8) |
                 ((unsigned) (q2 & 0xFF) << 16) | ((unsigned) (q3 & 0xFF) << 24);
    }
}

__global__ void i32_to_f32_scaled_kernel(const int4* __restrict__ src, const float4* __restrict__ wsc,
                                         const float* __restrict__ asc, int64_t N4, float4* __restrict__ dst) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N4) return;
    const int64_t r = blockIdx.y;
    const int64_t idx = r * N4 + c;
    const int4 v = src[idx];
    const float4 ws = __ldg(wsc + c);
    const float sa = __ldg(asc + r);
    dst[idx] = make_float4((float) v.x * ws.x * sa, (float) v.y * ws.y * sa,
                           (float) v.z * ws.z * sa, (float) v.w * ws.w * sa);
}

__global__ void swiglu_i32_bf16_slice_kernel(const int4* __restrict__ g, const int4* __restrict__ u,
                                             const float4* __restrict__ wg, const float4* __restrict__ wu,
                                             const float* __restrict__ asc, uint2* __restrict__ out,
                                             int64_t cols4, int64_t ld_out4) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols4) return;
    const int64_t r = blockIdx.y;
    const int64_t idx = r * cols4 + c;
    const int4 gi = g[idx], ui = u[idx];
    const float4 wgv = __ldg(wg + c), wuv = __ldg(wu + c);
    const float sa = __ldg(asc + r);
    const float g0 = (float) gi.x * wgv.x * sa, u0 = (float) ui.x * wuv.x * sa;
    const float g1 = (float) gi.y * wgv.y * sa, u1 = (float) ui.y * wuv.y * sa;
    const float g2 = (float) gi.z * wgv.z * sa, u2 = (float) ui.z * wuv.z * sa;
    const float g3 = (float) gi.w * wgv.w * sa, u3 = (float) ui.w * wuv.w * sa;
    const __nv_bfloat162 a = __floats2bfloat162_rn(g0 / (1.0f + __expf(-g0)) * u0, g1 / (1.0f + __expf(-g1)) * u1);
    const __nv_bfloat162 b = __floats2bfloat162_rn(g2 / (1.0f + __expf(-g2)) * u2, g3 / (1.0f + __expf(-g3)) * u3);
    out[r * ld_out4 + c] = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}

// ---- Q4_U prompt GEMM: uniform 4-bit weights (mma.m16n8k64.s4.s4) against per-256-block 4-bit activations ----
// Activations are packed in the same 8-token fragment layout the Q4_U decode kernel uses for its one plane, with a
// per-token block scale and scaled sum for the weights' asymmetric minimum. One warp computes a 16-row weight tile
// against 64 tokens (8 groups of 8); a 256-thread block covers 128 rows x 64 tokens and stages the 8 token groups in
// shared memory once per 256-wide K block.
struct Q4ActGroup {
    int4 q[2][32];
    float4 s[4];
};
static_assert(sizeof(Q4ActGroup) == 1088, "Q4ActGroup layout");

__device__ __forceinline__ int q4_offset(int lane) {
    return (lane / 8) * 64 + ((lane / 4) % 2) * 16 + (lane % 4) * 4;
}

__device__ __forceinline__ void q4_pack_group(Q4ActGroup& y, int n, const int (&q)[8], float s, int sum, int lane) {
    uint32_t even[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = (uint32_t) q[i], hi = (uint32_t) q[i + 4];
        even[i] = (lo & 0x0F0Fu) | ((hi & 0x0F0Fu) << 4);
    }
    const int j = lane / 8, word = (lane / 4) % 2, t = lane % 4;
    reinterpret_cast<uint32_t*>(&y.q[j / 2][n * 4 + t])[2 * (j & 1) + word] =
        __byte_perm(even[0] | (even[1] << 16), even[2] | (even[3] << 16), 0x6420u);
    if (lane == 0) {
        float* s01 = reinterpret_cast<float*>(&y.s[n / 2]) + (n & 1);
        s01[0] = s;
        s01[2] = s * (float) sum;
    }
}

__device__ __forceinline__ void q4_quantize_pack(const float (&v)[8], Q4ActGroup& y, int n, int lane) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = amax / 7.0f;
    const float is = amax > 0.0f ? 7.0f / amax : 0.0f;
    int q[8];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = __float2int_rn(v[i] * is);
        sum += q[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    q4_pack_group(y, n, q, s, sum, lane);
}

__global__ void __launch_bounds__(256)
q4u_prompt_rms_inv_kernel(const float* __restrict__ x, float eps, int64_t K, float* __restrict__ inv) {
    __shared__ float red[8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4* r4 = reinterpret_cast<const float4*>(x + (int64_t) row * K);
    const int64_t K4 = K >> 2;
    float ss = 0.0f;
    for (int64_t i = tid; i < K4; i += blockDim.x) {
        const float4 v = r4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < 8 ? red[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) inv[row] = rsqrtf(t / (float) K + eps);
    }
}

__global__ void __launch_bounds__(256)
q4u_prompt_quant_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ inv,
                             int rows, int64_t K, int ngroups_pad, Q4ActGroup* __restrict__ act) {
    const int u = blockIdx.x, group = blockIdx.y, lane = threadIdx.x, n = threadIdx.y;
    Q4ActGroup& y = act[(int64_t) u * ngroups_pad + group];
    const int64_t row = (int64_t) group * 8 + n;
    float v[8] = {};
    if (row < rows) {
        const int64_t off = (int64_t) u * 256 + q4_offset(lane);
        const float4 lo = *reinterpret_cast<const float4*>(x + row * K + off);
        const float4 hi = *reinterpret_cast<const float4*>(x + row * K + off + 32);
        const float4 wlo = __ldg(reinterpret_cast<const float4*>(w + off));
        const float4 whi = __ldg(reinterpret_cast<const float4*>(w + off + 32));
        const float iv = __ldg(inv + row);
        v[0] = lo.x * iv * wlo.x; v[1] = lo.y * iv * wlo.y; v[2] = lo.z * iv * wlo.z; v[3] = lo.w * iv * wlo.w;
        v[4] = hi.x * iv * whi.x; v[5] = hi.y * iv * whi.y; v[6] = hi.z * iv * whi.z; v[7] = hi.w * iv * whi.w;
    }
    q4_quantize_pack(v, y, n, lane);
}

__global__ void __launch_bounds__(256)
q4u_prompt_rms_quant_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, int rows, int64_t K,
                                 int ngroups_pad, Q4ActGroup* __restrict__ act) {
    __shared__ float red[8];
    extern __shared__ float srow[];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool valid = row < rows;
    float ss = 0.0f;
    if (valid) {
        const float4* r4 = reinterpret_cast<const float4*>(x + (int64_t) row * K);
        float4* s4 = reinterpret_cast<float4*>(srow);
        const int64_t K4 = K >> 2;
        for (int64_t i = tid; i < K4; i += 256) {
            const float4 v = r4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            s4[i] = v;
        }
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < 8 ? red[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) red[0] = valid ? rsqrtf(t / (float) K + eps) : 0.0f;
    }
    __syncthreads();
    const float iv = red[0];
    const int group = row >> 3, n = row & 7;
    const int nu = (int) (K / 256);
    for (int u = warp; u < nu; u += 8) {
        float v[8] = {};
        if (valid) {
            const int off = u * 256 + q4_offset(lane);
            const float4 lo = *reinterpret_cast<const float4*>(srow + off);
            const float4 hi = *reinterpret_cast<const float4*>(srow + off + 32);
            const float4 wlo = __ldg(reinterpret_cast<const float4*>(w + off));
            const float4 whi = __ldg(reinterpret_cast<const float4*>(w + off + 32));
            v[0] = lo.x * iv * wlo.x; v[1] = lo.y * iv * wlo.y; v[2] = lo.z * iv * wlo.z; v[3] = lo.w * iv * wlo.w;
            v[4] = hi.x * iv * whi.x; v[5] = hi.y * iv * whi.y; v[6] = hi.z * iv * whi.z; v[7] = hi.w * iv * whi.w;
        }
        q4_quantize_pack(v, act[(int64_t) u * ngroups_pad + group], n, lane);
    }
}

__global__ void __launch_bounds__(256)
q4u_prompt_quant_bf16_kernel(const uint16_t* __restrict__ x, int rows, int64_t K, int ngroups_pad,
                             Q4ActGroup* __restrict__ act) {
    const int u = blockIdx.x, group = blockIdx.y, lane = threadIdx.x, n = threadIdx.y;
    Q4ActGroup& y = act[(int64_t) u * ngroups_pad + group];
    const int64_t row = (int64_t) group * 8 + n;
    float v[8] = {};
    if (row < rows) {
        const uint16_t* p = x + row * K + (int64_t) u * 256 + q4_offset(lane);
        const uint2 lo = *reinterpret_cast<const uint2*>(p);
        const uint2 hi = *reinterpret_cast<const uint2*>(p + 32);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.x));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi.y));
        v[0] = a0.x; v[1] = a0.y; v[2] = a1.x; v[3] = a1.y;
        v[4] = a2.x; v[5] = a2.y; v[6] = a3.x; v[7] = a3.y;
    }
    q4_quantize_pack(v, y, n, lane);
}

__device__ __forceinline__ void q4_mma(int (&c)[4], int4 a, int b0, int b1) {
    asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template <int kMode>   // 0: FP32 y; 1: SwiGLU with gate into BF16 y16
__global__ void __launch_bounds__(256)
q4u_prompt_gemm_kernel(const uint8_t* __restrict__ w, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows,
                       const Q4ActGroup* __restrict__ act, int tokens, int ngroups_pad, int ld_y, float* __restrict__ y,
                       const float* __restrict__ gate, int ld_gate, uint16_t* __restrict__ y16, int ld_y16) {
    __shared__ Q4ActGroup sh[2][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int tile = (int) (row0 / 16) + blockIdx.y * 8 + warp;
    const int tok_block = blockIdx.x;
    const int nu = (int) (K / 256);
    const int64_t total_tiles = total_rows / 16;
    const int64_t size = total_tiles * nu * 16;
    const int4* xq = reinterpret_cast<const int4*>(w);
    const uint32_t* xd = reinterpret_cast<const uint32_t*>(w + size * 128);
    const uint8_t* xm = w + size * 132;
    float acc[16][4] = {};
    constexpr int N4 = 16 * (int) sizeof(Q4ActGroup) / 16;
    const auto copy_act = [&](int u, Q4ActGroup* dstg) {
        const int4* src = reinterpret_cast<const int4*>(act + (int64_t) u * ngroups_pad + tok_block * 16);
        int4* dst = reinterpret_cast<int4*>(dstg);
        for (int i = tid; i < N4; i += 256) cp_async16_z(&dst[i], &src[i], true);
    };
    copy_act(0, sh[0]);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    for (int u = 0; u < nu; ++u) {
        const int cur = u & 1;
        if (u + 1 < nu) {
            copy_act(u + 1, sh[cur ^ 1]);
            cp_commit();
        }
        int4 x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            x[j] = xq[((int64_t) tile * nu + u) * 128 + j * 32 + lane];
        const int64_t md = (int64_t) tile * nu * 16 + u * 16;
        const uint32_t dm0 = xd[md + g], dm1 = xd[md + g + 8];
        const half2 h0 = *reinterpret_cast<const half2*>(&dm0);
        const half2 h1 = *reinterpret_cast<const half2*>(&dm1);
        const float d0 = __low2float(h0), d1 = __low2float(h1);
        const float b0 = fmaf(8.0f, d0, -__high2float(h0) * (float) xm[md + g]);
        const float b1 = fmaf(8.0f, d1, -__high2float(h1) * (float) xm[md + g + 8]);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int4 ba = sh[cur][c].q[0][lane];
            const int4 bb = sh[cur][c].q[1][lane];
            const float4 sv = sh[cur][c].s[t];
            int q[4] = {0, 0, 0, 0};
            q4_mma(q, x[0], ba.x, ba.y);
            q4_mma(q, x[1], ba.z, ba.w);
            q4_mma(q, x[2], bb.x, bb.y);
            q4_mma(q, x[3], bb.z, bb.w);
            acc[c][0] += d0 * (sv.x * (float) q[0]) + b0 * sv.z;
            acc[c][1] += d0 * (sv.y * (float) q[1]) + b0 * sv.w;
            acc[c][2] += d1 * (sv.x * (float) q[2]) + b1 * sv.z;
            acc[c][3] += d1 * (sv.y * (float) q[3]) + b1 * sv.w;
        }
        if (u + 1 < nu) {
            cp_wait<0>();
            __syncthreads();
        }
    }
    const int row_base = blockIdx.y * 128 + warp * 16 + g;
    const int tok0 = tok_block * 128;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int col0 = tok0 + c * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = row_base + 8 * (i / 2);
            const int col = col0 + (i & 1);
            if (row >= n_rows || col >= tokens) continue;
            if constexpr (kMode == 0) {
                y[(int64_t) col * ld_y + row] = acc[c][i];
            } else {
                const float gv = gate[(int64_t) col * ld_gate + row];
                const float val = gv / (1.0f + __expf(-gv)) * acc[c][i];
                y16[(int64_t) col * ld_y16 + row] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
            }
        }
    }
}

}  // namespace

void nvfp4_to_bf16_slice(const void* planes, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, uint16_t* out,
                         void* stream) {
    if (n_rows <= 0) return;
    const int64_t n = n_rows * (K / 16);
    const auto* p = static_cast<const uint8_t*>(planes);
    const auto* s = p + bk::nvfp4p::scale_offset(total_rows, K);
    nvfp4_to_bf16_slice_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        p, s, K, row0, n_rows, out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer nvfp4_to_bf16_slice: ") + cudaGetErrorString(e));
}

void nvfp4_to_f16_slice(const void* planes, const float* gs, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows,
                        uint16_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int64_t n = n_rows * (K / 16);
    const auto* p = static_cast<const uint8_t*>(planes);
    const auto* s = p + bk::nvfp4p::scale_offset(total_rows, K);
    nvfp4_to_f16_slice_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        p, s, gs, K, row0, n_rows, out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer nvfp4_to_f16_slice: ") + cudaGetErrorString(e));
}

void rms_norm_f16(const float* x, const float* w, float eps, int64_t rows, int64_t K, uint16_t* out, void* stream) {
    if (rows <= 0) return;
    rms_norm_f16_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, eps, K, out);
}

void f32_to_f16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n >> 2;
    f32_to_f16_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
}

void f16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n >> 2;
    f16_to_f32_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint2*>(src), reinterpret_cast<float4*>(dst), n4);
}

void swiglu_f16_slice(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t rows, int64_t cols, int64_t ld_out,
                      void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t cols2 = cols >> 1, n = rows * cols2;
    swiglu_f16_slice_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const half2*>(gate), reinterpret_cast<const half2*>(up),
        reinterpret_cast<half2*>(out), rows, cols2, ld_out >> 1);
}

void swiglu_bf16_slice(const float* gate, const float* up, uint16_t* out, int64_t rows, int64_t cols, int64_t ld_out,
                       void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t cols2 = cols >> 1, n = rows * cols2;
    swiglu_bf16_slice_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float2*>(gate), reinterpret_cast<const float2*>(up),
        reinterpret_cast<unsigned*>(out), rows, cols2, ld_out >> 1);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer swiglu_bf16_slice: ") + cudaGetErrorString(e));
}

void nvfp4_to_i8_slice(const void* planes, const float* gs, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows,
                       int8_t* dst_codes, float* dst_scales, void* stream) {
    if (n_rows <= 0) return;
    const auto* p = static_cast<const uint8_t*>(planes);
    const auto* s = p + bk::nvfp4p::scale_offset(total_rows, K);
    nvfp4_to_i8_slice_kernel<<<(unsigned) n_rows, 128, 0, (cudaStream_t) stream>>>(
        p, s, gs, K, row0, n_rows, dst_codes, dst_scales);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer nvfp4_to_i8_slice: ") + cudaGetErrorString(e));
}

void swiglu_bf16_in_out_slice(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t rows, int64_t cols,
                              int64_t ld_out, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t cols2 = cols >> 1, n = rows * cols2;
    swiglu_bf16_in_out_slice_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat162*>(gate), reinterpret_cast<const __nv_bfloat162*>(up),
        reinterpret_cast<__nv_bfloat162*>(out), rows, cols2, ld_out >> 1);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer swiglu_bf16_in_out_slice: ") + cudaGetErrorString(e));
}

// Single-read RMSNorm -> symmetric per-row INT8 plane using dynamic shared memory for x*w.
__global__ void rms_norm_i8_smem_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, int64_t K,
                                        int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[16];
    extern __shared__ float srow[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4* r4 = reinterpret_cast<const float4*>(x + (int64_t) blockIdx.x * K);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* s4 = reinterpret_cast<float4*>(srow);
    const int64_t K4 = K >> 2;
    float ss = 0.0f, amax = 0.0f;
    for (int64_t i = tid; i < K4; i += blockDim.x) {
        const float4 v = r4[i], gv = w4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        const float4 y = make_float4(v.x * gv.x, v.y * gv.y, v.z * gv.z, v.w * gv.w);
        s4[i] = y;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, o);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    if (lane == 0) {
        red[warp] = ss;
        red[8 + warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? red[lane] : 0.0f;
        float m = lane < (blockDim.x >> 5) ? red[8 + lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) {
            t += __shfl_xor_sync(0xffffffffu, t, o);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        const float inv = rsqrtf(t / (float) K + eps);
        const float mx = m * inv;
        red[0] = mx > 0.0f ? (127.0f / mx) * inv : 0.0f;
        if (lane == 0) scales[blockIdx.x] = mx * (1.0f / 127.0f);
    }
    __syncthreads();
    const float s = red[0];
    uint32_t* dst = reinterpret_cast<uint32_t*>(codes + (int64_t) blockIdx.x * K);
    for (int64_t i = tid; i < K4; i += blockDim.x) {
        const float4 y = s4[i];
        const int q0 = max(-127, min(127, __float2int_rn(y.x * s)));
        const int q1 = max(-127, min(127, __float2int_rn(y.y * s)));
        const int q2 = max(-127, min(127, __float2int_rn(y.z * s)));
        const int q3 = max(-127, min(127, __float2int_rn(y.w * s)));
        dst[i] = (unsigned) (q0 & 0xFF) | ((unsigned) (q1 & 0xFF) << 8) |
                 ((unsigned) (q2 & 0xFF) << 16) | ((unsigned) (q3 & 0xFF) << 24);
    }
}

void rms_norm_i8(const float* x, const float* w, float eps, int64_t rows, int64_t K,
                 int8_t* dst_codes, float* dst_scales, void* stream) {
    if (rows <= 0) return;
    if (K <= 8192 && (K & 3) == 0) {
        rms_norm_i8_smem_kernel<<<(unsigned) rows, 256, (size_t) K * sizeof(float), (cudaStream_t) stream>>>(
            x, w, eps, K, dst_codes, dst_scales);
        return;
    }
    rms_norm_i8_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, eps, K, dst_codes, dst_scales);
}

void i32_to_f32_scaled(const int32_t* src, const float* wsc, const float* asc, int64_t rows, int64_t N,
                       float* dst, void* stream) {
    if (rows <= 0 || N <= 0) return;
    const int64_t N4 = N >> 2;
    const dim3 grid((unsigned) ((N4 + 255) / 256), (unsigned) rows);
    i32_to_f32_scaled_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const int4*>(src), reinterpret_cast<const float4*>(wsc), asc, N4,
        reinterpret_cast<float4*>(dst));
}

// i32_to_f32_scaled followed by add_norm in one kernel: same per-row reduction order and rounding as add_norm.
__global__ void __launch_bounds__(256)
i32_epilogue_add_norm_kernel(const int32_t* __restrict__ src, const float* __restrict__ wsc,
                             const float* __restrict__ asc, float* __restrict__ x, const float* __restrict__ w,
                             float eps, int width) {
    __shared__ float part[8], total;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = (width - tid + 255) / 256;
    const int r = blockIdx.x;
    const int32_t* sr = src + (int64_t) r * width;
    const float sa = __ldg(asc + r);
    float yv[32];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        yv[j] = 0.f;
        if (j < n) {
            const int c = tid + j * 256;
            yv[j] = __fmul_rn(__fmul_rn((float) sr[c], __ldg(wsc + c)), sa);
            ss = __fmaf_rn(yv[j], yv[j], ss);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < 8; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(total / (float) width + eps);
    float* xr = x + (int64_t) r * width;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        if (j < n) {
            const int c = tid + j * 256;
            xr[c] = __fmaf_rn(__fmul_rn(yv[j], inv), __ldg(w + c), xr[c]);
        }
    }
}

void i32_to_f32_scaled_add_norm(const int32_t* src, const float* wsc, const float* asc, int64_t rows, int64_t N,
                                float* x, const float* w, float eps, void* stream) {
    if (rows <= 0 || N <= 0) return;
    if (N > 8192) throw std::runtime_error("museglimmer i32_epilogue_add_norm: width over 8192");
    i32_epilogue_add_norm_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(src, wsc, asc, x, w, eps, (int) N);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer i32_epilogue_add_norm: ") + cudaGetErrorString(e));
}

__global__ void swiglu_i32_bf16_slice_amax_kernel(const int4* __restrict__ g, const int4* __restrict__ u,
                                                   const float4* __restrict__ wg, const float4* __restrict__ wu,
                                                   const float* __restrict__ asc, uint2* __restrict__ out,
                                                   unsigned* __restrict__ amax_u32, int64_t cols4, int64_t ld_out4) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t r = blockIdx.y;
    float mx = 0.0f;
    if (c < cols4) {
        const int64_t idx = r * cols4 + c;
        const int4 gi = g[idx], ui = u[idx];
        const float4 wgv = __ldg(wg + c), wuv = __ldg(wu + c);
        const float sa = __ldg(asc + r);
        const float g0 = (float) gi.x * wgv.x * sa, u0 = (float) ui.x * wuv.x * sa;
        const float g1 = (float) gi.y * wgv.y * sa, u1 = (float) ui.y * wuv.y * sa;
        const float g2 = (float) gi.z * wgv.z * sa, u2 = (float) ui.z * wuv.z * sa;
        const float g3 = (float) gi.w * wgv.w * sa, u3 = (float) ui.w * wuv.w * sa;
        const float y0 = g0 / (1.0f + __expf(-g0)) * u0;
        const float y1 = g1 / (1.0f + __expf(-g1)) * u1;
        const float y2 = g2 / (1.0f + __expf(-g2)) * u2;
        const float y3 = g3 / (1.0f + __expf(-g3)) * u3;
        const __nv_bfloat162 a = __floats2bfloat162_rn(y0, y1);
        const __nv_bfloat162 b = __floats2bfloat162_rn(y2, y3);
        const float2 af = __bfloat1622float2(a), bf = __bfloat1622float2(b);
        mx = fmaxf(fmaxf(fabsf(af.x), fabsf(af.y)), fmaxf(fabsf(bf.x), fabsf(bf.y)));
        out[r * ld_out4 + c] = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0 && mx > 0.0f) atomicMax(amax_u32 + r, __float_as_uint(mx));
}

__global__ void quantize_bf16_with_amax_kernel(const uint4* __restrict__ src, const unsigned* __restrict__ amax_u32,
                                               int64_t K8, uint2* __restrict__ dst, float* __restrict__ scales) {
    const int64_t r = blockIdx.y;
    const float mx = __uint_as_float(__ldg(amax_u32 + r));
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c == 0 && blockIdx.x == 0) scales[r] = mx * (1.0f / 127.0f);
    if (c >= K8) return;
    const uint4 v = src[r * K8 + c];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    auto pack4 = [&](float a, float b, float cc, float d) -> unsigned {
        const int q0 = max(-127, min(127, __float2int_rn(a * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(b * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(cc * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(d * inv)));
        return (unsigned) (q0 & 0xFF) | ((unsigned) (q1 & 0xFF) << 8) |
               ((unsigned) (q2 & 0xFF) << 16) | ((unsigned) (q3 & 0xFF) << 24);
    };
    dst[r * K8 + c] = make_uint2(pack4(f0.x, f0.y, f1.x, f1.y), pack4(f2.x, f2.y, f3.x, f3.y));
}

void swiglu_i32_bf16_slice(const int32_t* gate, const int32_t* up, const float* wsc_g, const float* wsc_u,
                           const float* asc, uint16_t* out, int64_t rows, int64_t cols, int64_t ld_out, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t cols4 = cols >> 2;
    const dim3 grid((unsigned) ((cols4 + 255) / 256), (unsigned) rows);
    swiglu_i32_bf16_slice_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const int4*>(gate), reinterpret_cast<const int4*>(up),
        reinterpret_cast<const float4*>(wsc_g), reinterpret_cast<const float4*>(wsc_u),
        asc, reinterpret_cast<uint2*>(out), cols4, ld_out >> 2);
}

void swiglu_i32_bf16_slice_amax(const int32_t* gate, const int32_t* up, const float* wsc_g, const float* wsc_u,
                                const float* asc, uint16_t* out, unsigned* amax_u32, int64_t rows, int64_t cols,
                                int64_t ld_out, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t cols4 = cols >> 2;
    const dim3 grid((unsigned) ((cols4 + 255) / 256), (unsigned) rows);
    swiglu_i32_bf16_slice_amax_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const int4*>(gate), reinterpret_cast<const int4*>(up),
        reinterpret_cast<const float4*>(wsc_g), reinterpret_cast<const float4*>(wsc_u),
        asc, reinterpret_cast<uint2*>(out), amax_u32, cols4, ld_out >> 2);
}

void quantize_bf16_with_amax(const uint16_t* src, const unsigned* amax_u32, int64_t rows, int64_t K,
                             int8_t* dst_codes, float* dst_scales, void* stream) {
    if (rows <= 0 || K <= 0) return;
    const int64_t K8 = K >> 3;
    const dim3 grid((unsigned) ((K8 + 255) / 256), (unsigned) rows);
    quantize_bf16_with_amax_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(src), amax_u32, K8, reinterpret_cast<uint2*>(dst_codes), dst_scales);
}

int64_t q4u_prompt_act_bytes(int64_t rows, int64_t K) {
    if (rows <= 0 || K <= 0 || K % 256 != 0) return 0;
    return (K / 256) * (((rows + 127) / 128) * 16) * (int64_t) sizeof(Q4ActGroup);
}

void q4u_prompt_rms_inv(const float* x, float eps, int64_t rows, int64_t K, float* inv, void* stream) {
    if (rows <= 0) return;
    if (K <= 0 || K % 4 != 0) throw std::runtime_error("museglimmer q4u prompt rms: K must be a multiple of 4");
    q4u_prompt_rms_inv_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, eps, K, inv);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer q4u prompt rms: ") + cudaGetErrorString(e));
}

void q4u_prompt_rms_quant_norm(const float* x, const float* w, float eps, int64_t rows, int64_t K, void* act,
                               void* stream) {
    if (rows <= 0) return;
    if (K <= 0 || K % 256 != 0 || K * (int64_t) sizeof(float) > 48 * 1024)
        throw std::runtime_error("museglimmer q4u prompt rms quant norm: K must be a multiple of 256 up to 12288");
    const int ngroups = (int) (((rows + 127) / 128) * 16);
    const int padded_rows = ngroups * 8;
    q4u_prompt_rms_quant_norm_kernel<<<(unsigned) padded_rows, 256, (size_t) K * sizeof(float), (cudaStream_t) stream>>>(
        x, w, eps, (int) rows, K, ngroups, static_cast<Q4ActGroup*>(act));
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer q4u prompt rms quant norm: ") + cudaGetErrorString(e));
}

void q4u_prompt_quantize_norm(const float* x, const float* w, const float* inv, int64_t rows, int64_t K, void* act,
                              void* stream) {
    if (rows <= 0) return;
    if (K <= 0 || K % 256 != 0) throw std::runtime_error("museglimmer q4u prompt quant: K must be a multiple of 256");
    const int ngroups = (int) (((rows + 127) / 128) * 16);
    const dim3 grid((unsigned) (K / 256), (unsigned) ngroups), block(32, 8);
    q4u_prompt_quant_norm_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(
        x, w, inv, (int) rows, K, ngroups, static_cast<Q4ActGroup*>(act));
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer q4u prompt quant norm: ") + cudaGetErrorString(e));
}

void q4u_prompt_quantize_bf16(const uint16_t* x, int64_t rows, int64_t K, void* act, void* stream) {
    if (rows <= 0) return;
    if (K <= 0 || K % 256 != 0) throw std::runtime_error("museglimmer q4u prompt quant: K must be a multiple of 256");
    const int ngroups = (int) (((rows + 127) / 128) * 16);
    const dim3 grid((unsigned) (K / 256), (unsigned) ngroups), block(32, 8);
    q4u_prompt_quant_bf16_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(
        x, (int) rows, K, ngroups, static_cast<Q4ActGroup*>(act));
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer q4u prompt quant bf16: ") + cudaGetErrorString(e));
}

void q4u_prompt_gemm(const void* w, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, const void* act,
                     int tokens, int ld_y, float* y, void* stream) {
    if (tokens <= 0 || n_rows <= 0) return;
    if (K <= 0 || K % 256 != 0 || n_rows % 128 != 0 || row0 % 16 != 0 || row0 + n_rows > total_rows)
        throw std::runtime_error("museglimmer q4u prompt gemm: unsupported shape");
    const int ngroups = (int) (((tokens + 127) / 128) * 16);
    const dim3 grid((unsigned) ((tokens + 127) / 128), (unsigned) (n_rows / 128));
    q4u_prompt_gemm_kernel<0><<<grid, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(w), total_rows, K, row0, n_rows, static_cast<const Q4ActGroup*>(act), tokens,
        ngroups, ld_y, y, nullptr, 0, nullptr, 0);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer q4u prompt gemm: ") + cudaGetErrorString(e));
}

void q4u_prompt_gemm_swiglu(const void* w, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, const void* act,
                            int tokens, const float* gate, int ld_gate, uint16_t* y16, int ld_y16, void* stream) {
    if (tokens <= 0 || n_rows <= 0) return;
    if (K <= 0 || K % 256 != 0 || n_rows % 128 != 0 || row0 % 16 != 0 || row0 + n_rows > total_rows)
        throw std::runtime_error("museglimmer q4u prompt gemm swiglu: unsupported shape");
    const int ngroups = (int) (((tokens + 127) / 128) * 16);
    const dim3 grid((unsigned) ((tokens + 127) / 128), (unsigned) (n_rows / 128));
    q4u_prompt_gemm_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(w), total_rows, K, row0, n_rows, static_cast<const Q4ActGroup*>(act), tokens,
        ngroups, 0, nullptr, gate, ld_gate, y16, ld_y16);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer q4u prompt gemm swiglu: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer

