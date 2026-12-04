// tests/models/qwen4exp/prefill/gdn_heads_parity.cpp - the prompt GDN kernels at 32 value heads against the same kernels
// at 48. Value heads are independent (head h reads key head h % 16), so a 32-head run must give, bit for bit, the first
// 32 heads of a 48-head run on the same inputs: conv rows, gates, the recurrence's output norm and the final state.
// Usage: gdn_heads_parity
#include "basalt/kernels/gdn_prompt.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int S = 128, HK = 16, T = 300;
constexpr float EPS = 1e-6f;
int C(int hv) { return 2 * HK * S + hv * S; }

template <class X> X* up(const std::vector<X>& h) {
    X* d = nullptr;
    cudaMalloc((void**) &d, h.size() * sizeof(X));
    cudaMemcpy(d, h.data(), h.size() * sizeof(X), cudaMemcpyHostToDevice);
    return d;
}
template <class X> std::vector<X> down(const X* d, size_t n) {
    std::vector<X> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(X), cudaMemcpyDeviceToHost);
    return h;
}

struct Out {
    std::vector<float> h, gate, beta, state, hist;
    std::vector<uint16_t> y16;
};

Out run(int hv, const std::vector<float>& qkv, const std::vector<float>& hist, const std::vector<float>& w,
        const std::vector<float>& ab, const std::vector<float>& dt, const std::vector<float>& a,
        const std::vector<float>& z, const std::vector<float>& state, const std::vector<float>& gamma) {
    float *dq = up(qkv), *dhist = up(hist), *dw = up(w), *dab = up(ab), *ddt = up(dt), *da = up(a), *dz = up(z),
          *dst = up(state), *dg = up(gamma), *dh, *dgate, *dbeta, *dy;
    uint16_t* dy16;
    void* work;
    cudaMalloc((void**) &dh, (size_t) T * C(hv) * 4);
    cudaMalloc((void**) &dgate, (size_t) T * hv * 4);
    cudaMalloc((void**) &dbeta, (size_t) T * hv * 4);
    cudaMalloc((void**) &dy, (size_t) T * hv * S * 4);
    cudaMalloc((void**) &dy16, (size_t) T * hv * S * 2);
    cudaMalloc(&work, basalt::kernels::gdn_work_bytes(T, hv));
    basalt::kernels::gdn_gates(dab, ddt, da, dgate, dbeta, T, nullptr, hv);
    basalt::kernels::gdn_conv(dhist, dq, dw, dh, T, nullptr, hv);
    basalt::kernels::gdn_recurrence(dst, dh, dgate, dbeta, dz, dg, EPS, work, dy, dy16, T, nullptr,
                                    basalt::kernels::GdnGate::Sigmoid, nullptr, nullptr, nullptr, hv);
    cudaDeviceSynchronize();
    Out o{down(dh, (size_t) T * C(hv)), down(dgate, (size_t) T * hv), down(dbeta, (size_t) T * hv),
          down(dst, state.size()), down(dhist, hist.size()), down(dy16, (size_t) T * hv * S)};
    for (void* p : {(void*) dq, (void*) dhist, (void*) dw, (void*) dab, (void*) ddt, (void*) da, (void*) dz, (void*) dst,
                    (void*) dg, (void*) dh, (void*) dgate, (void*) dbeta, (void*) dy, (void*) dy16, work})
        cudaFree(p);
    return o;
}

// rows of `width` values of `src` (row stride `stride`), the first `width` of each
template <class X> std::vector<X> cols(const std::vector<X>& src, size_t rows, size_t stride, size_t width) {
    std::vector<X> o(rows * width);
    for (size_t r = 0; r < rows; ++r) std::memcpy(&o[r * width], &src[r * stride], width * sizeof(X));
    return o;
}

int fails = 0;
template <class X> void same(const char* what, const std::vector<X>& a, const std::vector<X>& b) {
    const bool ok = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(X)) == 0;
    std::printf("%-6s %s (%zu values)\n", ok ? "ok" : "FAIL", what, a.size());
    fails += !ok;
}

}  // namespace

int main() {
    if (!basalt::kernels::gdn_prompt_supported(S, HK, 32, 4) || !basalt::kernels::gdn_prompt_supported(S, HK, 48, 4)) {
        std::printf("FAIL: 32 and 48 value heads must be supported\n");
        return 1;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    auto gauss = [&](size_t n, float sd) { std::vector<float> v(n); for (float& x : v) x = sd * n01(rng); return v; };
    const int H = 48, h = 32;
    const auto qkv = gauss((size_t) T * C(H), 1.0f), hist = gauss((size_t) C(H) * 3, 1.0f), w = gauss((size_t) C(H) * 4, 0.5f);
    const auto ab = gauss((size_t) T * 2 * H, 1.0f), dt = gauss(H, 0.5f), z = gauss((size_t) T * H * S, 1.0f);
    const auto state = gauss((size_t) S * H * S, 0.05f), gamma = gauss(S, 1.0f);
    std::vector<float> a(H);
    for (float& x : a) x = -std::abs(n01(rng)) - 0.1f;
    // the 32-head inputs: q, k and the first 32 value heads; alpha then beta of those heads
    std::vector<float> ab32((size_t) T * 2 * h);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < h; ++j) {
            ab32[(size_t) t * 2 * h + j] = ab[(size_t) t * 2 * H + j];
            ab32[(size_t) t * 2 * h + h + j] = ab[(size_t) t * 2 * H + H + j];
        }
    const Out big = run(H, qkv, hist, w, ab, dt, a, z, state, gamma);
    const Out small = run(h, cols(qkv, T, C(H), C(h)), std::vector<float>(hist.begin(), hist.begin() + (size_t) C(h) * 3),
                          std::vector<float>(w.begin(), w.begin() + (size_t) C(h) * 4), ab32,
                          std::vector<float>(dt.begin(), dt.begin() + h), std::vector<float>(a.begin(), a.begin() + h),
                          cols(z, T, (size_t) H * S, (size_t) h * S), cols(state, S, (size_t) H * S, (size_t) h * S), gamma);
    same("conv rows", small.h, cols(big.h, T, C(H), C(h)));
    same("conv history", small.hist, std::vector<float>(big.hist.begin(), big.hist.begin() + (size_t) C(h) * 3));
    same("gates", small.gate, cols(big.gate, T, H, h));
    same("betas", small.beta, cols(big.beta, T, H, h));
    same("normed output (fp16)", small.y16, cols(big.y16, T, (size_t) H * S, (size_t) h * S));
    same("final state", small.state, cols(big.state, S, (size_t) H * S, (size_t) h * S));
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails ? 1 : 0;
}
