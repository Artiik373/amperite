// amperite/tests/kernels/sm86_kernels_parity.cpp - GPU parity + microbench for B1 (Sage INT8 QK), B3 (transposed GDN),
// B4 (small-M BF16 GEMV), and B6 (in-register had128 + sign + f16 cast) on sm_86.
#include "basalt/kernels/sage_attn_sm86.hpp"
#include "basalt/kernels/gdn_transposed_sm86.hpp"
#include "basalt/kernels/small_m_bf16_gemv_sm86.hpp"
#include "basalt/kernels/had128_reg_sm86.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

float time_ms(auto&& fn, int iters = 20) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    fn();
    cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / (float) iters;
}

bool test_b1_sage_attn() {
    constexpr int H = 8, HKV = 2, S = 128, D = 128;
    const float scale = 1.0f / std::sqrt((float) D);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> h_q(S * H * D), h_k(S * HKV * D), h_v(S * HKV * D);
    for (auto& x : h_q) x = dist(rng);
    for (auto& x : h_k) x = dist(rng) + 1.5f;   // non-zero channel mean to exercise K-smoothing
    for (auto& x : h_v) x = dist(rng);

    // Exact FP32 CPU reference
    std::vector<float> ref(S * H * D, 0.0f);
    for (int h = 0; h < H; ++h) {
        const int kvh = h / (H / HKV);
        for (int i = 0; i < S; ++i) {
            std::vector<float> sc(i + 1);
            float mx = -1e30f;
            for (int j = 0; j <= i; ++j) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += (double) h_q[(i * H + h) * D + d] * (double) h_k[(j * HKV + kvh) * D + d];
                sc[j] = (float) (dot * scale);
                mx = std::max(mx, sc[j]);
            }
            double sum = 0.0;
            for (int j = 0; j <= i; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int j = 0; j <= i; ++j) acc += (double) sc[j] * (double) h_v[(j * HKV + kvh) * D + d];
                ref[(i * H + h) * D + d] = (float) (acc / sum);
            }
        }
    }

    float *dq, *dk, *dv, *dout;
    cudaMalloc(&dq, h_q.size() * 4);
    cudaMalloc(&dk, h_k.size() * 4);
    cudaMalloc(&dv, h_v.size() * 4);
    cudaMalloc(&dout, ref.size() * 4);
    cudaMemcpy(dq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice);

    const float ms = time_ms([&] {
        basalt::kernels::sage_prefill_attn_sm86(dq, dk, dv, dout, H, HKV, S, D, scale, true, nullptr);
    }, 10);
    std::vector<float> got(ref.size());
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);

    double max_err = 0.0, mae = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::abs((double) got[i] - (double) ref[i]);
        max_err = std::max(max_err, e);
        mae += e;
    }
    mae /= (double) ref.size();
    const bool ok = mae < 0.01 && max_err < 0.08;
    std::printf("B1 sage_prefill_attn_sm86: %s mae=%.5f max_err=%.5f time=%.3f ms\n", ok ? "PASS" : "FAIL", mae, max_err, ms);
    return ok;
}

bool test_b3_gdn_transposed() {
    constexpr int T = 4, HK = 16, HV = 32, DV = 128, DK = 128;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<uint16_t> h_s(HV * DV * DK);
    std::vector<double> ref_s(HV * DV * DK);
    for (size_t i = 0; i < h_s.size(); ++i) {
        const __half hf = __float2half(dist(rng));
        h_s[i] = *reinterpret_cast<const uint16_t*>(&hf);
        ref_s[i] = (double) __half2float(hf);
    }
    std::vector<float> h_q(T * HK * DK), h_k(T * HK * DK), h_v(T * HV * DV);
    std::vector<float> h_a(T * HV), h_b(T * HV), h_dt(HV), h_aneg(HV);
    for (auto& x : h_q) x = dist(rng);
    for (auto& x : h_k) x = dist(rng);
    for (auto& x : h_v) x = dist(rng);
    for (auto& x : h_a) x = dist(rng);
    for (auto& x : h_b) x = dist(rng);
    for (auto& x : h_dt) x = dist(rng);
    for (auto& x : h_aneg) x = -std::abs(dist(rng)) - 0.1f;

    std::vector<float> ref_o(T * HV * DV, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int hv = 0; hv < HV; ++hv) {
            const int hk = hv / (HV / HK);
            const double x = (double) h_a[t * HV + hv] + (double) h_dt[hv];
            const double sp = x > 20.0 ? x : std::log1p(std::exp(x));
            const double g = std::exp((double) h_aneg[hv] * sp);
            const double beta = 1.0 / (1.0 + std::exp(-(double) h_b[t * HV + hv]));
            for (int r = 0; r < DV; ++r) {
                double* sr = &ref_s[(hv * DV + r) * DK];
                double kv = 0.0;
                for (int c = 0; c < DK; ++c) { sr[c] *= g; kv += sr[c] * (double) h_k[(t * HK + hk) * DK + c]; }
                const double delta = ((double) h_v[(t * HV + hv) * DV + r] - kv) * beta;
                double o = 0.0;
                for (int c = 0; c < DK; ++c) {
                    sr[c] += delta * (double) h_k[(t * HK + hk) * DK + c];
                    o += sr[c] * (double) h_q[(t * HK + hk) * DK + c];
                }
                ref_o[(t * HV + hv) * DV + r] = (float) o;
            }
        }
    }

    uint16_t* ds;
    float *dq, *dk, *dv, *da, *db, *ddt, *daneg, *dout;
    cudaMalloc(&ds, h_s.size() * 2);
    cudaMalloc(&dq, h_q.size() * 4); cudaMalloc(&dk, h_k.size() * 4); cudaMalloc(&dv, h_v.size() * 4);
    cudaMalloc(&da, h_a.size() * 4); cudaMalloc(&db, h_b.size() * 4);
    cudaMalloc(&ddt, h_dt.size() * 4); cudaMalloc(&daneg, h_aneg.size() * 4);
    cudaMalloc(&dout, ref_o.size() * 4);
    cudaMemcpy(ds, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(da, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(daneg, h_aneg.data(), h_aneg.size() * 4, cudaMemcpyHostToDevice);

    basalt::kernels::gdn_decode_transposed_sm86(ds, dq, dk, dv, da, db, ddt, daneg, dout, T, HK, HV, DV, false, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> got(ref_o.size());
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);

    const float ms = time_ms([&] {
        basalt::kernels::gdn_decode_transposed_sm86(ds, dq, dk, dv, da, db, ddt, daneg, dout, T, HK, HV, DV, true, nullptr);
    }, 30);

    cudaFree(ds); cudaFree(dq); cudaFree(dk); cudaFree(dv);
    cudaFree(da); cudaFree(db); cudaFree(ddt); cudaFree(daneg); cudaFree(dout);

    double max_err = 0.0;
    for (size_t i = 0; i < ref_o.size(); ++i) max_err = std::max(max_err, std::abs((double) got[i] - (double) ref_o[i]));
    const bool ok = max_err < 1e-4;
    std::printf("B3 gdn_decode_transposed_sm86: %s max_err=%.2e time=%.3f ms\n", ok ? "PASS" : "FAIL", max_err, ms);
    return ok;
}

bool test_b4_small_m_bf16_gemv() {
    // Narrow N=512 (router/HC shape that underfills 82 SMs without split-K), K=2560, M=6
    constexpr int M = 6, N = 512, K = 2560;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> h_w(N * K), h_x(M * K);
    std::vector<float> fw(N * K), fx(M * K);
    for (size_t i = 0; i < h_w.size(); ++i) {
        __nv_bfloat16 b = __float2bfloat16(dist(rng));
        h_w[i] = *reinterpret_cast<uint16_t*>(&b);
        fw[i] = __bfloat162float(b);
    }
    for (size_t i = 0; i < h_x.size(); ++i) {
        __nv_bfloat16 b = __float2bfloat16(dist(rng));
        h_x[i] = *reinterpret_cast<uint16_t*>(&b);
        fx[i] = __bfloat162float(b);
    }

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double) fx[m * K + k] * (double) fw[n * K + k];
            ref[m * N + n] = (float) acc;
        }

    uint16_t *dw, *dx;
    float* dy;
    cudaMalloc(&dw, h_w.size() * 2);
    cudaMalloc(&dx, h_x.size() * 2);
    cudaMalloc(&dy, ref.size() * 4);
    cudaMemcpy(dw, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);

    const float ms = time_ms([&] {
        basalt::kernels::small_m_bf16_gemv_sm86(dw, dx, dy, M, N, K, nullptr);
    }, 30);
    std::vector<float> got(ref.size());
    cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);

    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::abs((double) got[i] - (double) ref[i]));
    const double gb_s = ((double) (N * K + M * K) * 2.0) / (ms * 1e6);
    const bool ok = max_err < 1e-3;
    std::printf("B4 small_m_bf16_gemv_sm86 (M=%d N=%d K=%d): %s max_err=%.2e time=%.3f ms (%.1f GB/s)\n",
                M, N, K, ok ? "PASS" : "FAIL", max_err, ms, gb_s);
    return ok;
}

bool test_b6_had128_reg() {
    constexpr int ROWS = 8, COLS = 2560;
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_x(ROWS * COLS);
    std::vector<int8_t> h_s(COLS);
    for (auto& v : h_x) v = dist(rng);
    for (int i = 0; i < COLS; ++i) h_s[i] = (i & 1) ? 1 : -1;

    // CPU reference FWHT-128 + sign + fp16 cast
    std::vector<float> ref(ROWS * COLS);
    const double inv = 1.0 / std::sqrt(128.0);
    for (int r = 0; r < ROWS; ++r) {
        for (int b = 0; b < COLS; b += 128) {
            double tmp[128];
            for (int i = 0; i < 128; ++i) tmp[i] = (double) h_x[r * COLS + b + i] * (double) h_s[b + i];
            for (int len = 1; len < 128; len <<= 1) {
                for (int i = 0; i < 128; i += len * 2) {
                    for (int j = 0; j < len; ++j) {
                        const double u = tmp[i + j], v = tmp[i + j + len];
                        tmp[i + j] = u + v;
                        tmp[i + j + len] = u - v;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) ref[r * COLS + b + i] = __half2float(__float2half((float) (tmp[i] * inv)));
        }
    }

    float* dx;
    int8_t* ds;
    uint16_t* dy;
    cudaMalloc(&dx, h_x.size() * 4);
    cudaMalloc(&ds, h_s.size());
    cudaMalloc(&dy, ref.size() * 2);
    cudaMemcpy(dx, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_s.data(), h_s.size(), cudaMemcpyHostToDevice);

    const float ms = time_ms([&] {
        basalt::kernels::had128_sign_f32_to_f16_sm86(dx, ds, dy, ROWS, COLS, nullptr);
    }, 50);
    std::vector<uint16_t> got(ref.size());
    cudaMemcpy(got.data(), dy, got.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(ds); cudaFree(dy);

    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const __half hf = *reinterpret_cast<const __half*>(&got[i]);
        max_err = std::max(max_err, std::abs((double) __half2float(hf) - (double) ref[i]));
    }
    const bool ok = max_err < 2e-3;
    std::printf("B6 had128_sign_f32_to_f16_sm86: %s max_err=%.2e time=%.4f ms\n", ok ? "PASS" : "FAIL", max_err, ms);
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_b1_sage_attn();
    ok &= test_b3_gdn_transposed();
    ok &= test_b4_small_m_bf16_gemv();
    ok &= test_b6_had128_reg();
    return ok ? 0 : 1;
}
