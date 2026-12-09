// tests/kernels/f8b128_expert_parity.cpp - the F8_B128 grouped experts (type 47: E4M3 codes with one FP32 scale per
// 128 values, a block-scaled FP8 checkpoint's rows) at Qwen4-35B-A3B's draft-layer geometry (2048 wide, 512 inner),
// random codes and scales, several tokens over two experts:
//   (a) against a double SwiGLU expert on the decoded weights and the same q8_1 roundings the kernels apply (the
//       activation per 32 values, the SwiGLU output per 32 values, the scale as fp16): only the float sum order differs;
//   (b) against a double expert on the unrounded activations: the q8_1 roundings, about 1e-2;
//   (c) against the MXFP8 kernels (type 46) on the same codes with power-of-two scales, which both types hold
//       exactly: the same bits;
//   (d) the prompt path's dequantizer (iq_dequant_f32) against the CPU decode, exact;
// then a microbench line of the grouped call.
#include "basalt/kernels/iq_kernels.hpp"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace K = basalt::kernels;

namespace {

constexpr int64_t E = 2048, F = 512;
constexpr int T = 5;   // tokens: 3 on expert 0, 2 on expert 1

float e4m3(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp((float) m, -9);
    return s ? -v : v;
}

// one row of n values: n / 128 blocks of {scale, codes}
void put_row(uint8_t* dst, const uint8_t* codes, const float* scales, int64_t n) {
    for (int64_t b = 0; b < n / 128; ++b) {
        block_f8b128 blk;
        blk.d = scales[b];
        std::memcpy(blk.qs, codes + b * 128, 128);
        std::memcpy(dst + b * sizeof(blk), &blk, sizeof(blk));
    }
}
void put_row_mx(uint8_t* dst, const uint8_t* codes, const float* scales, int64_t n) {
    for (int64_t b = 0; b < n / 128; ++b) {
        block_mxfp8 blk;
        int ex = 0;
        std::frexp(scales[b], &ex);   // scale = 2^(ex - 1)
        for (int s = 0; s < 4; ++s) blk.d[s] = (uint8_t) (ex - 1 + 127);
        std::memcpy(blk.qs, codes + b * 128, 128);
        std::memcpy(dst + b * sizeof(blk), &blk, sizeof(blk));
    }
}

// q8_1 as the engine rounds a row: per 32 values d = amax / 127, q = round(x / d), the value q times d as fp16
std::vector<double> q8_1_round(const float* x, int64_t n) {
    std::vector<double> y((size_t) n);
    for (int64_t b = 0; b < n / 32; ++b) {
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.f, dh = __half2float(__float2half(d));
        for (int i = 0; i < 32; ++i)
            y[(size_t) (b * 32 + i)] = amax == 0.f ? 0.0 : (double) std::round(x[b * 32 + i] / d) * dh;
    }
    return y;
}

double rel(const std::vector<float>& a, const std::vector<double>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (a[i] - b[i]) * (a[i] - b[i]);
        den += b[i] * b[i];
    }
    return std::sqrt(num / (den > 0 ? den : 1));
}

struct Dev {
    uint8_t *blob = nullptr, *xq = nullptr, *scr = nullptr;
    float *x = nullptr, *out = nullptr;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *n = nullptr, *dst = nullptr, *tok = nullptr;
    ~Dev() {
        for (void* p : {(void*) blob, (void*) xq, (void*) scr, (void*) x, (void*) out, (void*) ptr, (void*) start, (void*) n,
                        (void*) dst, (void*) tok})
            cudaFree(p);
    }
};

// both experts' blobs back to back, the tokens grouped as above; out[t] = expert(t's group)(x[t])
bool run(int type, const std::vector<uint8_t>& blobs, size_t stride, const std::vector<float>& x, std::vector<float>& out,
         cudaStream_t s, double* us = nullptr) {
    const K::NativeExpertLayout L = K::native_expert_layout(type, type, E, F);
    Dev d;
    const size_t scr = K::native_expert_scratch_bytes(L, T);
    bool ok = cudaMalloc((void**) &d.blob, blobs.size()) == cudaSuccess && cudaMalloc((void**) &d.x, x.size() * 4) == cudaSuccess &&
              cudaMalloc((void**) &d.xq, (size_t) T * E / 32 * 36) == cudaSuccess && cudaMalloc((void**) &d.scr, scr) == cudaSuccess &&
              cudaMalloc((void**) &d.out, (size_t) T * E * 4) == cudaSuccess && cudaMalloc((void**) &d.ptr, 16) == cudaSuccess &&
              cudaMalloc((void**) &d.start, 12) == cudaSuccess && cudaMalloc((void**) &d.n, 4) == cudaSuccess &&
              cudaMalloc((void**) &d.dst, T * 4) == cudaSuccess && cudaMalloc((void**) &d.tok, T * 4) == cudaSuccess;
    if (!ok) return false;
    const unsigned long long p[2] = {(unsigned long long) d.blob, (unsigned long long) (d.blob + stride)};
    const int32_t st[3] = {0, 3, T}, two = 2, idx[T] = {0, 1, 2, 3, 4};
    cudaMemcpy(d.blob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d.ptr, p, 16, cudaMemcpyHostToDevice);
    cudaMemcpy(d.start, st, 12, cudaMemcpyHostToDevice);
    cudaMemcpy(d.n, &two, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d.dst, idx, T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d.tok, idx, T * 4, cudaMemcpyHostToDevice);
    cudaMemset(d.scr, 0, scr);
    K::quantize_q8_1_rows(d.x, T, E, d.xq, s);
    K::native_expert_grouped(L, d.ptr, d.start, d.n, d.dst, d.tok, 2, T, d.xq, d.scr, d.out, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) return false;
    if (us != nullptr) {
        constexpr int reps = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) K::native_expert_grouped(L, d.ptr, d.start, d.n, d.dst, d.tok, 2, T, d.xq, d.scr, d.out, s);
        cudaStreamSynchronize(s);
        *us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    }
    out.resize((size_t) T * E);
    cudaMemcpy(out.data(), d.out, out.size() * 4, cudaMemcpyDeviceToHost);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("f8b128_expert_parity: no CUDA device, skipped\n");
        return 77;
    }
    int fails = 0;
    if (!K::native_expert_supported(47, 47, E, F)) {
        std::printf("F8_B128 experts at %lldx%lld: not supported  FAIL\n", (long long) E, (long long) F);
        return 1;
    }
    const K::NativeExpertLayout L = K::native_expert_layout(47, 47, E, F);
    const size_t want = (size_t) (2 * F * (E / 128) + E * (F / 128)) * sizeof(block_f8b128);
    if (L.bytes != want || L.gu_row != (size_t) (E / 128) * 132 || L.d_row != (size_t) (F / 128) * 132) {
        std::printf("F8_B128 layout %zu B (gate row %zu, down row %zu), want %zu  FAIL\n", L.bytes, L.gu_row, L.d_row, want);
        return 1;
    }
    std::mt19937 rng(47);
    std::uniform_int_distribution<int> code(0, 255);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> us(0.5f, 2.0f);
    const size_t stride = K::native_expert_stride(47, L.bytes);
    // per expert: codes and block scales of gate, up (F x E) and down (E x F), the scales of a 128 x 128 checkpoint
    // block repeated on its rows
    struct Ex { std::vector<uint8_t> g, u, dn; std::vector<float> gs, uscale, ds; };
    auto codes = [&](size_t n) {
        std::vector<uint8_t> c(n);
        for (auto& v : c) {
            do v = (uint8_t) code(rng); while ((v & 0x7F) == 0x7F);
        }
        return c;
    };
    auto scales = [&](int64_t rows, int64_t cols, float base, bool pow2) {
        std::vector<float> sb((size_t) ((rows + 127) / 128 * (cols / 128)));
        for (auto& v : sb) v = pow2 ? std::ldexp(1.0f, (int) std::lround(std::log2(base)) + (int) (code(rng) % 3) - 1)
                                    : base * us(rng);
        std::vector<float> per((size_t) (rows * (cols / 128)));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < cols / 128; ++b) per[(size_t) (r * (cols / 128) + b)] = sb[(size_t) ((r / 128) * (cols / 128) + b)];
        return per;
    };
    std::vector<float> x((size_t) T * E);
    for (auto& v : x) v = nd(rng);
    for (const bool pow2 : {false, true}) {
        Ex ex[2];
        std::vector<uint8_t> blobs(stride * 2, 0), blobs_mx(stride * 2, 0);
        const K::NativeExpertLayout M = K::native_expert_layout(46, 46, E, F);
        for (int e = 0; e < 2; ++e) {
            ex[e].g = codes((size_t) (F * E)); ex[e].u = codes((size_t) (F * E)); ex[e].dn = codes((size_t) (E * F));
            ex[e].gs = scales(F, E, 4e-4f, pow2); ex[e].uscale = scales(F, E, 4e-4f, pow2); ex[e].ds = scales(E, F, 4e-4f, pow2);
            uint8_t* b = blobs.data() + e * stride;
            uint8_t* m = blobs_mx.data() + e * stride;
            for (int64_t r = 0; r < F; ++r) {
                put_row(b + r * L.gu_row, &ex[e].g[(size_t) (r * E)], &ex[e].gs[(size_t) (r * (E / 128))], E);
                put_row(b + L.up_off + r * L.up_row, &ex[e].u[(size_t) (r * E)], &ex[e].uscale[(size_t) (r * (E / 128))], E);
                if (pow2) {
                    put_row_mx(m + r * M.gu_row, &ex[e].g[(size_t) (r * E)], &ex[e].gs[(size_t) (r * (E / 128))], E);
                    put_row_mx(m + M.up_off + r * M.up_row, &ex[e].u[(size_t) (r * E)], &ex[e].uscale[(size_t) (r * (E / 128))], E);
                }
            }
            for (int64_t r = 0; r < E; ++r) {
                put_row(b + L.down_off + r * L.d_row, &ex[e].dn[(size_t) (r * F)], &ex[e].ds[(size_t) (r * (F / 128))], F);
                if (pow2) put_row_mx(m + M.down_off + r * M.d_row, &ex[e].dn[(size_t) (r * F)], &ex[e].ds[(size_t) (r * (F / 128))], F);
            }
        }
        // the references
        std::vector<double> ref_r((size_t) T * E), ref_u((size_t) T * E);
        for (int t = 0; t < T; ++t) {
            const Ex& w = ex[t < 3 ? 0 : 1];
            const std::vector<double> xr = q8_1_round(&x[(size_t) t * E], E);
            std::vector<float> h_r((size_t) F);
            std::vector<double> h_u((size_t) F);
            for (int64_t r = 0; r < F; ++r) {
                double gr = 0, ur = 0, gu = 0, uu = 0;
                for (int64_t i = 0; i < E; ++i) {
                    const double wg = (double) e4m3(w.g[(size_t) (r * E + i)]) * w.gs[(size_t) (r * (E / 128) + i / 128)];
                    const double wu = (double) e4m3(w.u[(size_t) (r * E + i)]) * w.uscale[(size_t) (r * (E / 128) + i / 128)];
                    gr += wg * xr[(size_t) i]; ur += wu * xr[(size_t) i];
                    gu += wg * x[(size_t) (t * E + i)]; uu += wu * x[(size_t) (t * E + i)];
                }
                h_r[(size_t) r] = (float) (gr / (1.0 + std::exp(-gr)) * ur);
                h_u[(size_t) r] = gu / (1.0 + std::exp(-gu)) * uu;
            }
            const std::vector<double> hq = q8_1_round(h_r.data(), F);
            for (int64_t r = 0; r < E; ++r) {
                double o_r = 0, o_u = 0;
                for (int64_t i = 0; i < F; ++i) {
                    const double wd = (double) e4m3(w.dn[(size_t) (r * F + i)]) * w.ds[(size_t) (r * (F / 128) + i / 128)];
                    o_r += wd * hq[(size_t) i];
                    o_u += wd * h_u[(size_t) i];
                }
                ref_r[(size_t) (t * E + r)] = o_r;
                ref_u[(size_t) (t * E + r)] = o_u;
            }
        }
        cudaStream_t s;
        cudaStreamCreate(&s);
        std::vector<float> got, got_mx;
        double t47 = 0, t46 = 0;
        if (!run(47, blobs, stride, x, got, s, pow2 ? nullptr : &t47)) {
            std::printf("F8_B128 grouped experts: CUDA error  FAIL\n");
            return 1;
        }
        const double er = rel(got, ref_r), eu = rel(got, ref_u);
        const bool ok = er < 1e-4 && eu < 3e-2;
        std::printf("F8_B128 experts %lldx%lld, %d tokens on 2 experts, %s scales: vs the rounded reference rel %.2e, "
                    "vs the unrounded one %.2e  %s\n", (long long) E, (long long) F, T, pow2 ? "power-of-two" : "FP32", er, eu,
                    ok ? "ok" : "FAIL");
        fails += !ok;
        if (pow2) {   // (c) the MXFP8 kernels on the same values
            if (!run(46, blobs_mx, stride, x, got_mx, s, &t46)) {
                std::printf("MXFP8 grouped experts: CUDA error  FAIL\n");
                return 1;
            }
            size_t diff = 0;
            for (size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&got[i], &got_mx[i], 4) != 0;
            std::printf("F8_B128 vs MXFP8 on power-of-two scales: %zu of %zu outputs differ  %s\n", diff, got.size(),
                        diff == 0 ? "ok" : "FAIL");
            fails += diff != 0;
            std::printf("microbench MXFP8 grouped, %d tokens on 2 experts: %.1f us\n", T, t46);
        } else {
            std::printf("microbench F8_B128 grouped, %d tokens on 2 experts: %.1f us\n", T, t47);
            // (d) the prompt path's dequantizer on the first expert's gate matrix
            float* dw = nullptr;
            uint8_t* db = nullptr;
            const int64_t n = F * E;
            cudaMalloc((void**) &dw, (size_t) n * 4);
            cudaMalloc((void**) &db, (size_t) F * L.gu_row);
            cudaMemcpy(db, blobs.data(), (size_t) F * L.gu_row, cudaMemcpyHostToDevice);
            K::iq_dequant_f32(47, db, n, dw, s);
            std::vector<float> w((size_t) n);
            cudaMemcpy(w.data(), dw, (size_t) n * 4, cudaMemcpyDeviceToHost);
            cudaFree(dw);
            cudaFree(db);
            size_t bad = 0;
            for (int64_t i = 0; i < n; ++i) {
                const float want_v = e4m3(ex[0].g[(size_t) i]) * ex[0].gs[(size_t) ((i / E) * (E / 128) + (i % E) / 128)];
                bad += std::memcmp(&w[(size_t) i], &want_v, 4) != 0;
            }
            std::printf("F8_B128 dequantizer: %zu of %lld values differ from the CPU decode  %s\n", bad, (long long) n,
                        bad == 0 ? "ok" : "FAIL");
            fails += bad != 0;
        }
        cudaStreamDestroy(s);
    }
    return fails ? 1 : 0;
}
