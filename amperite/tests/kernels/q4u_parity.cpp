// amperite/tests/kernels/q4u_parity.cpp - Parity tests (vs FP64 CPU reference) and microbench for Q4_U sm_86 kernels.
#include "basalt/kernels/q4u_sm86.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using namespace basalt::kernels;

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        cudaError_t e__ = (x);                                                                                     \
        if (e__ != cudaSuccess) {                                                                                  \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__));           \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)

uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}

float bf16_to_f32(uint16_t u) {
    __nv_bfloat16 b;
    std::memcpy(&b, &u, 2);
    return __bfloat162float(b);
}

struct Q4UHost {
    int64_t rows = 0;
    int64_t K = 0;
    std::vector<uint8_t> packed;
    std::vector<double> ref;  // [rows * K] exact dequantized FP64 weights
};

Q4UHost make_q4u(int64_t rows, int64_t K, uint32_t seed) {
    Q4UHost h;
    h.rows = rows;
    h.K = K;
    const int64_t nu = K / 256;
    const int64_t size = rows * nu;
    h.packed.assign((size_t) (size * q4u::kBlockBytes), 0);
    h.ref.assign((size_t) (rows * K), 0.0);

    uint32_t* xq = reinterpret_cast<uint32_t*>(h.packed.data());
    uint32_t* xd = reinterpret_cast<uint32_t*>(h.packed.data() + size * 128);
    uint8_t* xm = h.packed.data() + size * 132;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.002f, 0.025f);
    std::uniform_real_distribution<float> dm_dist(0.0005f, 0.005f);
    std::uniform_int_distribution<int> ms_dist(0, 63);
    std::uniform_int_distribution<int> q_dist(0, 15);

    for (int64_t r_all = 0; r_all < rows; ++r_all) {
        const int64_t ig = r_all / 16;
        const int r = (int) (r_all & 15);
        const int r_hi = r >> 3;
        const int r_lo = r & 7;
        for (int64_t u = 0; u < nu; ++u) {
            const half dh = __float2half(d_dist(rng));
            const half dmh = __float2half(dm_dist(rng));
            const uint8_t msc = (uint8_t) ms_dist(rng);
            half2 dm2 = __halves2half2(dh, dmh);
            uint32_t dm_bits;
            std::memcpy(&dm_bits, &dm2, 4);
            xd[(ig * nu + u) * 16 + r] = dm_bits;
            xm[(ig * nu + u) * 16 + r] = msc;

            const double d_val = (double) __half2float(dh);
            const double min_val = (double) __half2float(dmh) * (double) msc;

            for (int idx = 0; idx < 256; ++idx) {
                const int q = q_dist(rng);
                h.ref[(size_t) (r_all * K + u * 256 + idx)] = d_val * (double) q - min_val;

                const int j = idx >> 6;
                const int off = idx & 63;
                const int hi_nib = off >> 5;
                const int rem = off & 31;
                const int word = rem >> 4;
                const int t = (rem & 15) >> 2;
                const int b = rem & 3;
                const int shift = b * 8 + hi_nib * 4;
                const int64_t w_idx = ((ig * nu + u) * 128 + j * 32 + r_lo * 4 + t) * 4 + word * 2 + r_hi;
                const uint32_t enc = (uint32_t) (q ^ 8);
                xq[w_idx] |= (enc << shift);
            }
        }
    }
    return h;
}

struct ErrStats {
    double max_abs = 0.0;
    double rms_rel = 0.0;
};

ErrStats compare_vec(const float* got, const double* ref, size_t n) {
    double max_abs = 0.0;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = std::fabs((double) got[i] - ref[i]);
        if (e > max_abs) max_abs = e;
        sq_err += e * e;
        sq_ref += ref[i] * ref[i];
    }
    return {max_abs, sq_ref > 0.0 ? std::sqrt(sq_err / sq_ref) : 0.0};
}

bool test_gemm_case(int64_t rows, int64_t K, int T, wgemm::Epilogue epi, int n_mats, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    std::vector<uint16_t> x_h((size_t) (T * K));
    std::vector<double> x_ref((size_t) (T * K));
    for (size_t i = 0; i < x_h.size(); ++i) {
        x_h[i] = f32_to_bf16(x_dist(rng));
        x_ref[i] = (double) bf16_to_f32(x_h[i]);
    }

    uint16_t* x_d = nullptr;
    CK(cudaMalloc(&x_d, x_h.size() * sizeof(uint16_t)));
    CK(cudaMemcpy(x_d, x_h.data(), x_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    std::vector<Q4UHost> ws;
    std::vector<uint8_t*> w_d(n_mats, nullptr);
    std::vector<float*> y_d(n_mats, nullptr);
    std::vector<uint16_t*> y16_d(n_mats, nullptr);
    std::vector<std::vector<float>> y_init(n_mats);
    std::vector<std::vector<uint16_t>> y16_init(n_mats);

    wgemm::Call c{};
    c.fmt = wgemm::Format::Q4U;
    c.K = K;
    c.n = n_mats;
    c.epi = epi;

    uint16_t* swi_d = nullptr;
    if (epi == wgemm::Epilogue::SwiGLU) {
        CK(cudaMalloc(&swi_d, (size_t) (T * rows) * sizeof(uint16_t)));
        c.act_out = swi_d;
    }

    for (int m = 0; m < n_mats; ++m) {
        ws.push_back(make_q4u(rows, K, seed + 100u + (uint32_t) m));
        CK(cudaMalloc(&w_d[m], ws[m].packed.size()));
        CK(cudaMemcpy(w_d[m], ws[m].packed.data(), ws[m].packed.size(), cudaMemcpyHostToDevice));
        c.m[m].w = w_d[m];
        c.m[m].rows = rows;
        c.m[m].ld_y = rows;
        if (epi == wgemm::Epilogue::Store || epi == wgemm::Epilogue::Add) {
            y_init[m].resize((size_t) (T * rows));
            for (float& v : y_init[m]) v = (epi == wgemm::Epilogue::Add) ? x_dist(rng) : 0.0f;
            CK(cudaMalloc(&y_d[m], y_init[m].size() * sizeof(float)));
            CK(cudaMemcpy(y_d[m], y_init[m].data(), y_init[m].size() * sizeof(float), cudaMemcpyHostToDevice));
            c.m[m].y = y_d[m];
        } else if (epi == wgemm::Epilogue::AddBf16) {
            y16_init[m].resize((size_t) (T * rows));
            for (uint16_t& v : y16_init[m]) v = f32_to_bf16(x_dist(rng));
            CK(cudaMalloc(&y16_d[m], y16_init[m].size() * sizeof(uint16_t)));
            CK(cudaMemcpy(y16_d[m], y16_init[m].data(), y16_init[m].size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            c.m[m].y16 = y16_d[m];
        }
    }

    if (!q4u::gemm(c, x_d, T, nullptr)) {
        std::fprintf(stderr, "q4u::gemm returned false for rows=%lld K=%lld T=%d\n", (long long) rows, (long long) K, T);
        return false;
    }
    CK(cudaDeviceSynchronize());

    bool ok = true;
    const double tol = (epi == wgemm::Epilogue::AddBf16 || epi == wgemm::Epilogue::SwiGLU) ? 0.015 : 0.005;

    if (epi == wgemm::Epilogue::SwiGLU) {
        std::vector<uint16_t> got16((size_t) (T * rows));
        CK(cudaMemcpy(got16.data(), swi_d, got16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        std::vector<float> got((size_t) (T * rows));
        std::vector<double> ref((size_t) (T * rows));
        for (int t = 0; t < T; ++t) {
            for (int64_t r = 0; r < rows; ++r) {
                double g = 0.0, u = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const double xv = x_ref[(size_t) (t * K + k)];
                    g += ws[0].ref[(size_t) (r * K + k)] * xv;
                    u += ws[1].ref[(size_t) (r * K + k)] * xv;
                }
                const double silu = g / (1.0 + std::exp(-g));
                ref[(size_t) (t * rows + r)] = silu * u;
                got[(size_t) (t * rows + r)] = bf16_to_f32(got16[(size_t) (t * rows + r)]);
            }
        }
        auto st = compare_vec(got.data(), ref.data(), got.size());
        std::printf("  gemm SwiGLU rows=%lld K=%lld T=%2d : rms_rel=%.5f max_abs=%.4f %s\n",
                    (long long) rows, (long long) K, T, st.rms_rel, st.max_abs, st.rms_rel <= tol ? "OK" : "FAIL");
        if (st.rms_rel > tol) ok = false;
    } else {
        for (int m = 0; m < n_mats; ++m) {
            std::vector<float> got((size_t) (T * rows));
            if (epi == wgemm::Epilogue::AddBf16) {
                std::vector<uint16_t> got16((size_t) (T * rows));
                CK(cudaMemcpy(got16.data(), y16_d[m], got16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(got16[i]);
            } else {
                CK(cudaMemcpy(got.data(), y_d[m], got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            std::vector<double> ref((size_t) (T * rows));
            for (int t = 0; t < T; ++t) {
                for (int64_t r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        acc += ws[m].ref[(size_t) (r * K + k)] * x_ref[(size_t) (t * K + k)];
                    }
                    if (epi == wgemm::Epilogue::Add) acc += (double) y_init[m][(size_t) (t * rows + r)];
                    if (epi == wgemm::Epilogue::AddBf16) acc += (double) bf16_to_f32(y16_init[m][(size_t) (t * rows + r)]);
                    ref[(size_t) (t * rows + r)] = acc;
                }
            }
            auto st = compare_vec(got.data(), ref.data(), got.size());
            if (m == 0) {
                std::printf("  gemm epi=%d n=%d rows=%lld K=%lld T=%2d : rms_rel=%.5f max_abs=%.4f %s\n",
                            (int) epi, n_mats, (long long) rows, (long long) K, T,
                            st.rms_rel, st.max_abs, st.rms_rel <= tol ? "OK" : "FAIL");
            }
            if (st.rms_rel > tol) ok = false;
        }
    }

    CK(cudaFree(x_d));
    if (swi_d) CK(cudaFree(swi_d));
    for (int m = 0; m < n_mats; ++m) {
        CK(cudaFree(w_d[m]));
        if (y_d[m]) CK(cudaFree(y_d[m]));
        if (y16_d[m]) CK(cudaFree(y16_d[m]));
    }
    return ok;
}

bool test_embed_and_i8() {
    const int64_t n_rows = 64;
    const int64_t K = 1024;
    Q4UHost h = make_q4u(n_rows, K, 4242u);

    uint8_t* w_d = nullptr;
    CK(cudaMalloc(&w_d, h.packed.size()));
    CK(cudaMemcpy(w_d, h.packed.data(), h.packed.size(), cudaMemcpyHostToDevice));

    // 1. embed_rows (norm=false and norm=true)
    const std::vector<int32_t> toks = {0, 7, 15, 16, 31, 63, 2, 19};
    int32_t* tok_d = nullptr;
    float* out_d = nullptr;
    CK(cudaMalloc(&tok_d, toks.size() * sizeof(int32_t)));
    CK(cudaMemcpy(tok_d, toks.data(), toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&out_d, toks.size() * (size_t) K * sizeof(float)));

    bool ok = true;
    for (int ni = 0; ni < 2; ++ni) {
        const bool norm = (ni == 1);
        const float eps = 1e-6f;
        q4u::embed_rows(w_d, n_rows, tok_d, (int) toks.size(), (int) K, eps, out_d, norm, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> got(toks.size() * (size_t) K);
        CK(cudaMemcpy(got.data(), out_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<double> ref(got.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            const int64_t r = toks[i];
            double ss = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                double v = h.ref[(size_t) (r * K + k)];
                ref[i * (size_t) K + (size_t) k] = v;
                ss += v * v;
            }
            if (norm) {
                double inv = 1.0 / std::sqrt(ss / (double) K + (double) eps);
                for (int64_t k = 0; k < K; ++k) ref[i * (size_t) K + (size_t) k] *= inv;
            }
        }
        auto st = compare_vec(got.data(), ref.data(), got.size());
        std::printf("  embed_rows norm=%d : rms_rel=%.6f max_abs=%.6f %s\n",
                    ni, st.rms_rel, st.max_abs, st.rms_rel <= 1e-4 ? "OK" : "FAIL");
        if (st.rms_rel > 1e-4) ok = false;
    }

    // 2. to_i8_slice with non-zero row0
    const int64_t row0 = 13;
    const int64_t slice_rows = 29;
    int8_t* i8_d = nullptr;
    float* sc_d = nullptr;
    CK(cudaMalloc(&i8_d, (size_t) (slice_rows * K)));
    CK(cudaMalloc(&sc_d, (size_t) slice_rows * sizeof(float)));
    q4u::to_i8_slice(w_d, n_rows, K, row0, slice_rows, i8_d, sc_d, nullptr);
    CK(cudaDeviceSynchronize());

    std::vector<int8_t> i8_h((size_t) (slice_rows * K));
    std::vector<float> sc_h((size_t) slice_rows);
    CK(cudaMemcpy(i8_h.data(), i8_d, i8_h.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sc_h.data(), sc_d, sc_h.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> recon((size_t) (slice_rows * K));
    std::vector<double> ref_slice((size_t) (slice_rows * K));
    for (int64_t r = 0; r < slice_rows; ++r) {
        for (int64_t k = 0; k < K; ++k) {
            recon[(size_t) (r * K + k)] = (float) i8_h[(size_t) (r * K + k)] * sc_h[(size_t) r];
            ref_slice[(size_t) (r * K + k)] = h.ref[(size_t) ((row0 + r) * K + k)];
        }
    }
    auto st = compare_vec(recon.data(), ref_slice.data(), recon.size());
    std::printf("  to_i8_slice row0=%lld n=%lld : rms_rel=%.5f max_abs=%.5f %s\n",
                (long long) row0, (long long) slice_rows, st.rms_rel, st.max_abs, st.rms_rel <= 0.01 ? "OK" : "FAIL");
    if (st.rms_rel > 0.01) ok = false;

    CK(cudaFree(w_d));
    CK(cudaFree(tok_d));
    CK(cudaFree(out_d));
    CK(cudaFree(i8_d));
    CK(cudaFree(sc_d));
    return ok;
}

void bench_shape(const char* name, int64_t rows, int64_t K, wgemm::Epilogue epi, int n_mats) {
    const int64_t w_bytes = q4u::bytes(rows, K);
    std::vector<uint8_t*> w_d(n_mats, nullptr);
    std::vector<float*> y_d(n_mats, nullptr);
    uint16_t* x_d = nullptr;
    uint16_t* swi_d = nullptr;
    CK(cudaMalloc(&x_d, (size_t) (32 * K) * sizeof(uint16_t)));
    CK(cudaMemset(x_d, 0, (size_t) (32 * K) * sizeof(uint16_t)));
    if (epi == wgemm::Epilogue::SwiGLU) CK(cudaMalloc(&swi_d, (size_t) (32 * rows) * sizeof(uint16_t)));

    wgemm::Call c{};
    c.fmt = wgemm::Format::Q4U;
    c.K = K;
    c.n = n_mats;
    c.epi = epi;
    c.act_out = swi_d;
    for (int m = 0; m < n_mats; ++m) {
        CK(cudaMalloc(&w_d[m], (size_t) w_bytes));
        CK(cudaMemset(w_d[m], 0, (size_t) w_bytes));
        c.m[m].w = w_d[m];
        c.m[m].rows = rows;
        c.m[m].ld_y = rows;
        if (epi != wgemm::Epilogue::SwiGLU) {
            CK(cudaMalloc(&y_d[m], (size_t) (32 * rows) * sizeof(float)));
            c.m[m].y = y_d[m];
        }
    }

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    const int Ts[] = {1, 8, 16, 17};
    for (int T : Ts) {
        for (int i = 0; i < 10; ++i) q4u::gemm(c, x_d, T, nullptr);
        CK(cudaDeviceSynchronize());
        const int iters = 100;
        CK(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) q4u::gemm(c, x_d, T, nullptr);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        const double us = (double) ms * 1000.0 / iters;
        const double gb_s = (double) (w_bytes * n_mats) / (us * 1e3);
        std::printf("  bench %-14s [%lldx%lld x%d] T=%2d : %7.1f us (%6.1f GB/s)\n",
                    name, (long long) rows, (long long) K, n_mats, T, us, gb_s);
    }

    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(x_d));
    if (swi_d) CK(cudaFree(swi_d));
    for (int m = 0; m < n_mats; ++m) {
        CK(cudaFree(w_d[m]));
        if (y_d[m]) CK(cudaFree(y_d[m]));
    }
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("q4u_parity on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    bool ok = true;
    ok &= test_gemm_case(256, 512, 1, wgemm::Epilogue::Store, 1, 1);
    ok &= test_gemm_case(256, 512, 2, wgemm::Epilogue::Store, 1, 2);
    ok &= test_gemm_case(256, 512, 7, wgemm::Epilogue::Store, 1, 3);
    ok &= test_gemm_case(256, 512, 8, wgemm::Epilogue::Store, 1, 4);
    ok &= test_gemm_case(256, 512, 16, wgemm::Epilogue::Store, 1, 5);
    ok &= test_gemm_case(256, 512, 17, wgemm::Epilogue::Store, 1, 6);
    ok &= test_gemm_case(256, 512, 32, wgemm::Epilogue::Store, 1, 7);
    ok &= test_gemm_case(256, 512, 64, wgemm::Epilogue::Store, 1, 15);
    ok &= test_gemm_case(256, 512, 16, wgemm::Epilogue::Add, 1, 8);
    ok &= test_gemm_case(256, 512, 16, wgemm::Epilogue::AddBf16, 1, 9);
    ok &= test_gemm_case(256, 512, 16, wgemm::Epilogue::Store, 3, 10);
    ok &= test_gemm_case(256, 512, 1, wgemm::Epilogue::SwiGLU, 2, 11);
    ok &= test_gemm_case(256, 512, 16, wgemm::Epilogue::SwiGLU, 2, 12);
    ok &= test_gemm_case(256, 512, 17, wgemm::Epilogue::SwiGLU, 2, 13);
    // Real MuseGlimmer-1.5-30B geometry (smaller T for fast CPU ref)
    ok &= test_gemm_case(6656, 1024, 17, wgemm::Epilogue::Store, 1, 14);
    ok &= test_embed_and_i8();

    std::printf("microbench (MuseGlimmer-1.5-30B shapes):\n");
    bench_shape("qkv_merged", 8704, 6656, wgemm::Epilogue::Store, 1);
    bench_shape("gate_up_swi", 19968, 6656, wgemm::Epilogue::SwiGLU, 2);
    bench_shape("down", 6656, 19968, wgemm::Epilogue::Store, 1);
    {
        const int64_t rows = 6656, K = 19968;
        const size_t wb = (size_t) q4u::bytes(rows, K);
        uint8_t* w = nullptr;
        int8_t* codes = nullptr;
        float* scales = nullptr;
        CK(cudaMalloc(&w, wb));
        CK(cudaMemset(w, 0, wb));
        CK(cudaMalloc(&codes, (size_t) rows * (size_t) K));
        CK(cudaMalloc(&scales, (size_t) rows * 4));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        for (int i = 0; i < 3; ++i) q4u::to_i8_slice(w, rows, K, 0, rows, codes, scales, nullptr);
        CK(cudaDeviceSynchronize());
        const int iters = 20;
        CK(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) q4u::to_i8_slice(w, rows, K, 0, rows, codes, scales, nullptr);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        const double us = ms * 1000.0 / iters;
        std::printf("  bench to_i8_slice  [6656x19968] : %7.1f us (%.0f GB/s Q4_U read, %.0f GB/s out)\n", us,
                    (double) wb / (us * 1e-6) / 1e9, (double) rows * (double) K / (us * 1e-6) / 1e9);
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        CK(cudaFree(w));
        CK(cudaFree(codes));
        CK(cudaFree(scales));
    }

    std::printf("q4u_parity: %s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
