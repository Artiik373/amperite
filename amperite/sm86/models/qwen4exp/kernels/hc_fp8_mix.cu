// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read at the 2048-wide shape (hc_lr 256) on the pack's
// hc_fp8 copies (E4M3 codes, one BF16 scale a row), on CUDA cores.
//
// Three kernels, hc_fused.hpp's operations with FP32 activations and every code decoded exactly:
//   combine_norm  R' (the block output folded with 2 sigmoid(inj / 4)), written to R_out; xn = R' * w_norm * rs
//   down_inject   the w_down and w_inject dots in 8 K chunks (a warp a row and chunk, 8 tokens a CTA), then
//   down_finish   the chunks summed in order: lo = silu((w_down . xn) / 4), inject = w_inject . xn
//   up_mix        mixed[d] = mean_c xn[c, d] * sigmoid(w_up[c * H + d] . lo): a warp a feature, 8 tokens a CTA
// Each token's sums run in the same order at every window width: a token's bits do not depend on its window.
#include "basalt/log.hpp"
#include "basalt/kernels/e4m3_mma.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace {

constexpr int H = 2048, S = 4, KT = H * S, RK = 256, kMaxColumns = 512, TG = 8;
constexpr int KS = 8, KC = KT / KS, RI = RK + S;   // K chunks, their length; the down rows and the inject rows

enum class Mode { None, Block, Parts };   // R' = R; R + bo * gate; R + (sum_j w_j parts_j + shared) * gate

__device__ __forceinline__ float bf16f(unsigned h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.F / (1.F + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

constexpr int CN = 1024, CV = H / CN;   // combine_norm's threads, values a thread

template <Mode M>
__global__ __launch_bounds__(CN) void combine_norm(HcFusedArgs a, float* __restrict__ xn) {
    const int t = (int) blockIdx.x / S, c = (int) blockIdx.x % S, tid = (int) threadIdx.x;
    const std::int64_t row = (std::int64_t) t * KT + (std::int64_t) c * H;
    float gate = 0.F;
    if constexpr (M != Mode::None) gate = 2.F * sigm(a.inj_prev[t * S + c] * .25F);
    float v[CV], sum = 0.F;
#pragma unroll
    for (int i = 0; i < CV; ++i) {
        const int d = tid + i * CN;
        float x = a.R[row + d];
        if constexpr (M == Mode::Block) {
            x = fmaf(a.bo_prev[(std::int64_t) t * H + d], gate, x);
        } else if constexpr (M == Mode::Parts) {
            const float* p = a.c_parts + (std::int64_t) t * a.c_k * H + d;
            const float* w = a.c_w + t * a.c_k;
            float b = p[0] * w[0];
            for (int j = 1; j < a.c_k; ++j) b = fmaf(p[(std::int64_t) j * H], w[j], b);
            if (a.c_shared != nullptr) b += a.c_shared[(std::int64_t) t * H + d];
            x = fmaf(b, gate, x);
        }
        a.R_out[row + d] = x;
        v[i] = x;
        sum += x * x;
    }
    __shared__ float part[CN / 32];
    __shared__ float inverse;
    sum = warp_sum(sum);
    if ((tid & 31) == 0) part[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.F;
        for (int i = 0; i < CN / 32; ++i) s += part[i];
        inverse = rsqrtf(s * (1.F / H) + a.eps);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < CV; ++i) {
        const int d = tid + i * CN;
        xn[row + d] = v[i] * inverse * a.w_norm[c * H + d];
    }
}

// rows 0..RK-1: w_down; rows RK..RI-1: w_inject.  part[chunk][token][row]: the chunk's dot
// Vectorized 128-bit uint4 weight loads (16 E4M3 codes/lane/iter -> 2 iterations per KC=1024) via __ldg.
__global__ __launch_bounds__(256) void down_inject(HcFusedArgs a, const std::uint8_t* __restrict__ codes,
                                                   const float* __restrict__ xn, float* __restrict__ part) {
    const int lane = (int) threadIdx.x & 31, row = (int) blockIdx.x * 8 + ((int) threadIdx.x >> 5), z = (int) blockIdx.z;
    const int t0 = (int) blockIdx.y * TG, nt = min(TG, a.T - t0);
    const bool inj = row >= RK;
    if (row >= RK + (a.w_inject != nullptr ? S : 0)) return;
    float acc[TG] = {};
    if (!inj) {
        for (int k = z * KC + lane * 16; k < (z + 1) * KC; k += 512) {
            const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(codes + (std::int64_t) row * KT + k));
            const unsigned qw[4] = {q4.x, q4.y, q4.z, q4.w};
            float w[16];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int i = 0; i < 4; ++i) w[g * 4 + i] = e4m3_f32((qw[g] >> (8 * i)) & 0xffu);
            }
#pragma unroll
            for (int t = 0; t < TG; ++t)
                if (t < nt) {
                    const float4* xp = reinterpret_cast<const float4*>(xn + (std::int64_t) (t0 + t) * KT + k);
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float4 x = __ldg(xp + g);
                        acc[t] = fmaf(w[g * 4 + 0], x.x, fmaf(w[g * 4 + 1], x.y, fmaf(w[g * 4 + 2], x.z, fmaf(w[g * 4 + 3], x.w, acc[t]))));
                    }
                }
        }
    } else {
        for (int k = z * KC + lane * 8; k < (z + 1) * KC; k += 256) {
            const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(a.w_inject + (std::int64_t) (row - RK) * KT + k));
            const unsigned qw[4] = {q4.x, q4.y, q4.z, q4.w};
            float w[8];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                w[g * 2 + 0] = bf16f(qw[g] & 0xffffu);
                w[g * 2 + 1] = bf16f(qw[g] >> 16);
            }
#pragma unroll
            for (int t = 0; t < TG; ++t)
                if (t < nt) {
                    const float4* xp = reinterpret_cast<const float4*>(xn + (std::int64_t) (t0 + t) * KT + k);
                    const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    acc[t] = fmaf(w[0], x0.x, fmaf(w[1], x0.y, fmaf(w[2], x0.z, fmaf(w[3], x0.w, acc[t]))));
                    acc[t] = fmaf(w[4], x1.x, fmaf(w[5], x1.y, fmaf(w[6], x1.z, fmaf(w[7], x1.w, acc[t]))));
                }
        }
    }
#pragma unroll
    for (int t = 0; t < TG; ++t) acc[t] = warp_sum(acc[t]);
    if (lane >= nt) return;
    float s = acc[0];
#pragma unroll
    for (int t = 1; t < TG; ++t) if (lane == t) s = acc[t];
    part[((std::int64_t) z * kMaxColumns + t0 + lane) * RI + row] = s;
}

__global__ __launch_bounds__(256) void down_finish(HcFusedArgs a, const std::uint16_t* __restrict__ scales,
                                                   const float* __restrict__ part, float* __restrict__ lo) {
    const int i = (int) (blockIdx.x * 256 + threadIdx.x), t = i / RI, row = i % RI;
    if (t >= a.T || (row >= RK && a.w_inject == nullptr)) return;
    float s = part[(std::int64_t) t * RI + row];
#pragma unroll
    for (int z = 1; z < KS; ++z) s += part[((std::int64_t) z * kMaxColumns + t) * RI + row];
    if (row >= RK) {
        a.inject_out[t * S + row - RK] = s;
    } else {
        const float x = s * bf16f(scales[row]) * .25F;
        lo[(std::int64_t) t * RK + row] = x * sigm(x);
    }
}

__global__ __launch_bounds__(256) void up_mix(HcFusedArgs a, const std::uint8_t* __restrict__ codes,
                                              const std::uint16_t* __restrict__ scales, const float* __restrict__ xn,
                                              const float* __restrict__ lo) {
    const int lane = (int) threadIdx.x & 31, d = (int) blockIdx.x * 8 + ((int) threadIdx.x >> 5);
    const int t0 = (int) blockIdx.y * TG, nt = min(TG, a.T - t0);
    float mixed[TG] = {};
#pragma unroll
    for (int c = 0; c < S; ++c) {
        const int row = c * H + d;
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(codes + (std::int64_t) row * RK + lane * 8));
        float w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = e4m3_f32((q.x >> (8 * i)) & 0xffu);
            w[i + 4] = e4m3_f32((q.y >> (8 * i)) & 0xffu);
        }
        const float sc = bf16f(__ldg(scales + row));
#pragma unroll
        for (int t = 0; t < TG; ++t)
            if (t < nt) {
                const float* l = lo + (std::int64_t) (t0 + t) * RK + lane * 8;
                const float4 l0 = __ldg(reinterpret_cast<const float4*>(l)), l1 = __ldg(reinterpret_cast<const float4*>(l + 4));
                float p = w[0] * l0.x;
                p = fmaf(w[1], l0.y, p); p = fmaf(w[2], l0.z, p); p = fmaf(w[3], l0.w, p);
                p = fmaf(w[4], l1.x, p); p = fmaf(w[5], l1.y, p); p = fmaf(w[6], l1.z, p); p = fmaf(w[7], l1.w, p);
                p = warp_sum(p);
                mixed[t] = fmaf(xn[(std::int64_t) (t0 + t) * KT + row], sigm(p * sc), mixed[t]);
            }
    }
    if (lane < nt) {
        float m = mixed[0];
#pragma unroll
        for (int t = 1; t < TG; ++t) if (lane == t) m = mixed[t];
        a.mixed[(std::int64_t) (t0 + lane) * H + d] = m * .25F;
    }
}

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};
constexpr std::size_t kXnBytes = (std::size_t) kMaxColumns * KT * 4, kLoBytes = (std::size_t) kMaxColumns * RK * 4;
constexpr std::size_t kPartBytes = (std::size_t) KS * kMaxColumns * RI * 4;
constexpr std::size_t kSlotBytes = kXnBytes + kLoBytes + kPartBytes;
constexpr int kSlots = 2;
std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;   // by device
int g_slot = 0;

// the current device's scratch, allocated with its first copy (the reads may run inside a graph capture)
char* scratch(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate && cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess) base = nullptr;
    if (base == nullptr) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    if (allocate) return base;
    char* p = base + (std::size_t) g_slot * kSlotBytes;
    g_slot = (g_slot + 1) % kSlots;
    return p;
}

}  // namespace

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    scratch(true);
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Fp8Copy down{}, up{};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        down = d->second;
        up = u->second;
    }
    if (a.T < 1 || a.T > kMaxColumns || a.n_embd != H || (a.apply && a.inj_prev == nullptr) ||
        (a.apply && a.c_parts == nullptr && a.bo_prev == nullptr) || (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    char* s = scratch(false);
    float* xn = reinterpret_cast<float*>(s);
    float* lo = reinterpret_cast<float*>(s + kXnBytes);
    float* part = reinterpret_cast<float*>(s + kXnBytes + kLoBytes);
    const int tg = (a.T + TG - 1) / TG;
    if (!a.apply)
        combine_norm<Mode::None><<<a.T * S, CN, 0, stream>>>(a, xn);
    else if (a.c_parts != nullptr)
        combine_norm<Mode::Parts><<<a.T * S, CN, 0, stream>>>(a, xn);
    else
        combine_norm<Mode::Block><<<a.T * S, CN, 0, stream>>>(a, xn);
    down_inject<<<dim3((RI + 7) / 8, tg, KS), 256, 0, stream>>>(a, down.codes, xn, part);
    down_finish<<<(a.T * RI + 255) / 256, 256, 0, stream>>>(a, down.scales, part, lo);
    up_mix<<<dim3(H / 8, tg), 256, 0, stream>>>(a, up.codes, up.scales, xn, lo);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "hc read: %s", cudaGetErrorString(e));
        std::abort();
    }
    return true;
}

}  // namespace basalt::kernels
