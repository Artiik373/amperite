// prefill_bf16_x16_test - Gemm::bf16_x16, the prompt product of FP16 activations and BF16 weights kept as stored:
//   1. the split is exact: every finite FP16 value through an identity W comes back as itself (non-finite ones are
//      left out: 0 x inf in the identity's other columns is NaN);
//   2. at the BF16 projections' shapes (Qwen4-35B-A3B: q 8192 x 2048, o 2048 x 4096, shared expert 512 x 2048 and
//      2048 x 512) and windows of 1 to 600 tokens (a scratch that forces token slices), against a double-precision
//      reference of the unrounded operands: |y - ref| <= K * 2^-22 * sum |x w| per value;
//   3. a token's output does not depend on how many tokens share the product (one token alone vs in the window);
//   4. beta = 1 adds to Y.
// --bench: microseconds per product, bf16_x16 against one BF16 product of the same shape (the cost of exactness).
// Exit 77 without a CUDA device.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::printf("%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
float bf(uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return f; }
uint16_t to_bf(float f) {   // nearest, ties to even (finite inputs)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::printf("no CUDA device\n"); return 77; }
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    int fail = 0;

    // 1. the split, exhaustively: X = all FP16 values (256 x 256), W = identity
    {
        constexpr int K = 256, T = 256;
        basalt::prefill::Gemm g;
        std::string err;
        if (!g.init(st, (int64_t) 2 * K * T, err)) { std::printf("init: %s\n", err.c_str()); return 2; }
        std::vector<uint16_t> x((size_t) T * K), w((size_t) K * K, 0);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (i & 0x7c00) == 0x7c00 ? 0 : (uint16_t) i;
        for (int i = 0; i < K; ++i) w[(size_t) i * K + i] = 0x3f80;   // BF16 1.0
        uint16_t *dx = dalloc<uint16_t>(x.size()), *dw = dalloc<uint16_t>(w.size());
        float* dy = dalloc<float>(x.size());
        up(dx, x); up(dw, w);
        g.bf16_x16(dx, dw, dy, T, K, K);
        const auto y = down(dy, x.size());
        size_t bad = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const float want = h2f(x[i]);   // == : a zero's sign is the sum's of zero products
            if (!(y[i] == want) && bad++ < 4) std::printf("   fp16 %04zx: %.9g, want %.9g\n", i, y[i], want);
        }
        std::printf("split: %zu of 63488 finite FP16 values differ%s\n", bad, bad ? "  FAIL" : "");
        fail += bad != 0;
        cudaFree(dx); cudaFree(dw); cudaFree(dy);
    }

    // 2-4. real shapes against a double reference; token independence; beta
    struct Shape { int N, K; const char* name; };
    const Shape shapes[] = {{8192, 2048, "attn_q"}, {2048, 4096, "attn_output"}, {512, 2048, "ffn_gate_shexp"},
                            {2048, 512, "ffn_down_shexp"}};
    const int windows[] = {1, 3, 8, 37, 600};
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const Shape& s : shapes) {
        const int TM = 600;
        basalt::prefill::Gemm g;
        std::string err;
        // room for 256 tokens' split rows: the 600-token window runs in slices
        if (!g.init(st, (int64_t) 2 * s.K * 256, err)) { std::printf("init: %s\n", err.c_str()); return 2; }
        std::vector<uint16_t> x((size_t) TM * s.K), w((size_t) s.N * s.K);
        for (size_t i = 0; i < x.size(); ++i) {   // activations with a heavy tail, tiny values and exact zeros
            const float v = nd(rng) * (i % 97 == 0 ? 300.f : i % 89 == 0 ? 1e-5f : 1.f);
            x[i] = i % 211 == 0 ? 0 : f2h(v);
        }
        for (auto& v : w) v = to_bf(0.02f * nd(rng));
        uint16_t *dx = dalloc<uint16_t>(x.size()), *dw = dalloc<uint16_t>(w.size());
        float* dy = dalloc<float>((size_t) TM * s.N);
        float* d1 = dalloc<float>((size_t) s.N);
        up(dx, x); up(dw, w);
        for (int T : windows) {
            g.bf16_x16(dx, dw, dy, T, s.N, s.K);
            const auto y = down(dy, (size_t) T * s.N);
            double worst = 0;
            size_t over = 0;
            for (int t = 0; t < T; ++t)
                for (int n = 0; n < s.N; ++n) {
                    double ref = 0, mag = 0;
                    for (int k = 0; k < s.K; ++k) {
                        const double p = (double) h2f(x[(size_t) t * s.K + k]) * bf(w[(size_t) n * s.K + k]);
                        ref += p;
                        mag += std::fabs(p);
                    }
                    const double e = std::fabs(y[(size_t) t * s.N + n] - ref), bound = s.K * std::ldexp(mag, -22);
                    over += e > bound;
                    if (mag > 0 && e / mag > worst) worst = e / mag;
                }
            // the last token alone, at another place in memory
            g.bf16_x16(dx + (size_t) (T - 1) * s.K, dw, d1, 1, s.N, s.K);
            const auto y1 = down(d1, (size_t) s.N);
            const size_t moved = (size_t) std::memcmp(y1.data(), y.data() + (size_t) (T - 1) * s.N, (size_t) s.N * 4) != 0;
            std::printf("%-15s T=%3d  worst |err| / sum|xw| %.3g  over bound %zu  alone differs %zu%s\n", s.name, T, worst,
                        over, moved, over + moved ? "  FAIL" : "");
            fail += over + moved != 0;
        }
        {   // beta = 1 adds the product to what Y holds
            const int T = 3;
            g.bf16_x16(dx, dw, dy, T, s.N, s.K);
            const auto a = down(dy, (size_t) T * s.N);
            g.bf16_x16(dx, dw, dy, T, s.N, s.K, 0, 1.0f);
            const auto b = down(dy, (size_t) T * s.N);
            size_t bad = 0;
            for (size_t i = 0; i < a.size(); ++i) bad += std::fabs(b[i] - 2.0 * a[i]) > 1e-5 * std::fabs(a[i]) + 1e-30;
            std::printf("%-15s beta=1  %zu values not doubled%s\n", s.name, bad, bad ? "  FAIL" : "");
            fail += bad != 0;
        }
        if (bench) {
            // the engine's scratch holds a whole prompt chunk's split rows: one slice, as there
            basalt::prefill::Gemm gb;
            if (!gb.init(st, (int64_t) 2 * s.K * TM, err)) { std::printf("init: %s\n", err.c_str()); return 2; }
            for (int T : {1, 8, 600}) {
                float ms[2];
                for (int v = 0; v < 2; ++v) {
                    auto run = [&] { v ? gb.bf16(dx, dw, dy, T, s.N, s.K) : gb.bf16_x16(dx, dw, dy, T, s.N, s.K); };
                    for (int i = 0; i < 5; ++i) run();
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0); cudaEventCreate(&e1);
                    cudaEventRecord(e0, st);
                    for (int i = 0; i < 50; ++i) run();
                    cudaEventRecord(e1, st);
                    ck(cudaEventSynchronize(e1), "bench");
                    cudaEventElapsedTime(&ms[v], e0, e1);
                    cudaEventDestroy(e0); cudaEventDestroy(e1);
                }
                std::printf("bench: %-15s T=%3d  bf16_x16 %.1f us  one BF16 product %.1f us\n", s.name, T,
                            1000.f * ms[0] / 50, 1000.f * ms[1] / 50);
            }
        }
        cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(d1);
    }
    std::printf("%s\n", fail ? "BF16_X16 FAILED" : "BF16_X16 OK");
    return fail ? 1 : 0;
}
