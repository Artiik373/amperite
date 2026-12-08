// tests/kernels/fp8_a8_gemm_test.cpp - fp8_a8_gemm_f32 / _bf16 (E4M3 x E4M3 on the FP16 tensor cores) against a
// double-precision CPU product on random finite codes, at the hc down shape (256 x 8192) and a small one, at token
// counts inside and across the 64-token tiles, each error against the sum of its |products| (the FP32 sum's scale); the BF16 output is the FP32 output rounded to nearest even.
//
//     build/fp8_a8_gemm_test
#include "basalt/kernels/fp8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

namespace {
double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, e - 10);
    return c & 0x80 ? -v : v;
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float bff(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template <class V>
V* upload(const std::vector<V>& v) {
    V* d = nullptr;
    CK(cudaMalloc(&d, v.size() * sizeof(V)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice));
    return d;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device\n"); return 77; }
    std::mt19937 rng(11u);
    auto codes = [&](size_t k) {
        std::vector<uint8_t> c(k);
        for (auto& b : c) b = (uint8_t) ((rng() & 0x7f) % 0x7f | ((rng() & 1) << 7));   // every finite E4M3 code
        return c;
    };
    int bad = 0;
    for (const auto [rows, k] : {std::pair<int, int>{256, 8192}, {64, 128}})
        for (const int T : {1, 37, 64, 300}) {
            const std::vector<uint8_t> x = codes((size_t) T * k), w = codes((size_t) rows * k);
            std::vector<float> xs(T);
            std::vector<uint16_t> ws(rows);
            for (auto& s : xs) s = 1e-3f * (1 + rng() % 16);
            for (auto& s : ws) s = bf16(1e-3f * (1 + rng() % 16));
            uint8_t *dx = upload(x), *dw = upload(w);
            float* dxs = upload(xs);
            uint16_t* dws = upload(ws);
            float* y = nullptr;
            uint16_t* yb = nullptr;
            CK(cudaMalloc(&y, (size_t) T * rows * 4));
            CK(cudaMalloc(&yb, (size_t) T * rows * 2));
            K::Fp8A8Gemm g;
            g.x = dx; g.x_scales = dxs; g.w = dw; g.w_scales = dws; g.rows = rows; g.k = k; g.tokens = T;
            K::fp8_a8_gemm_f32(g, y, nullptr);
            K::fp8_a8_gemm_bf16(g, yb, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<float> hy((size_t) T * rows);
            std::vector<uint16_t> hb((size_t) T * rows);
            CK(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb.data(), yb, hb.size() * 2, cudaMemcpyDeviceToHost));
            double err = 0;
            long diff_b = 0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < rows; ++r) {
                    double s = 0, mag = 0;
                    for (int j = 0; j < k; ++j) {
                        const double p = e4m3(x[(size_t) t * k + j]) * e4m3(w[(size_t) r * k + j]);
                        s += p;
                        mag += std::fabs(p);
                    }
                    const double sc = (double) xs[t] * bff(ws[r]);
                    const float got = hy[(size_t) t * rows + r];
                    if (mag > 0) err = std::max(err, std::fabs(got - s * sc) / (mag * sc));
                    diff_b += hb[(size_t) t * rows + r] != bf16(got);
                }
            const double rel = err;
            const bool ok = rel < 2e-5 && diff_b == 0;
            bad += !ok;
            std::printf("%s %d x %d, %d tokens: max error %.2e of the |products| sum, %ld BF16 outputs differ\n",
                        ok ? "ok  " : "FAIL", rows, k, T, rel, diff_b);
            CK(cudaFree(dx)); CK(cudaFree(dw)); CK(cudaFree(dxs)); CK(cudaFree(dws)); CK(cudaFree(y)); CK(cudaFree(yb));
        }
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
}
