// amperite/tests/kernels/fitq_parity.cpp
// Conformance, CPU scalar vs AVX2, GPU dequant, GPU grouped experts, GPU MMVQ parity & microbench for FITQ (58-63).
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/fitq.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::kernels;
namespace fq = basalt::kernels::fitq;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f32_to_f16_host(float f) {
    __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32_host(uint16_t u) { return fq::f16_to_f32(u); }

void fill_random_fitq_blocks(int type, uint8_t* dst, size_t nblocks, std::mt19937& rng) {
    const int bb = fq::block_bytes(type);
    std::uniform_real_distribution<float> d_dist(0.002f, 0.02f);
    std::uniform_int_distribution<uint32_t> u_dist(0u, 0xFFFFFFFFu);
    for (size_t b = 0; b < nblocks; ++b) {
        uint8_t* p = dst + b * static_cast<size_t>(bb);
        const uint16_t dh = f32_to_f16_host(d_dist(rng));
        p[0] = static_cast<uint8_t>(dh & 0xFFu);
        p[1] = static_cast<uint8_t>(dh >> 8);
        for (int off = 2; off < bb; off += 4) {
            const uint32_t w = u_dist(rng);
            std::memcpy(p + off, &w, 4);
        }
    }
}

bool test_ring_conformance() {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<uint32_t> u_dist(0u, 0xFFFFFFFFu);
    for (int ty = fq::kFITQ_T2; ty <= fq::kFITQ_T5; ++ty) {
        const int nw = (fq::block_bytes(ty) - 2) / 4;
        std::vector<uint32_t> w(static_cast<size_t>(nw));
        uint8_t q_ref[128];
        for (int iter = 0; iter < 64; ++iter) {
            for (int i = 0; i < nw; ++i) w[static_cast<size_t>(i)] = u_dist(rng);
            fq::decode_ring_ref(ty, w.data(), 128, q_ref);
            for (int t = 0; t < 32; ++t) {
                uint32_t q = 0;
                switch (ty) {
                case fq::kFITQ_T2:   q = fq::Traits<fq::kFITQ_T2>::decode_step(w.data(), t); break;
                case fq::kFITQ_T2P5: q = fq::Traits<fq::kFITQ_T2P5>::decode_step(w.data(), t); break;
                case fq::kFITQ_T3:   q = fq::Traits<fq::kFITQ_T3>::decode_step(w.data(), t); break;
                case fq::kFITQ_T3P5: q = fq::Traits<fq::kFITQ_T3P5>::decode_step(w.data(), t); break;
                case fq::kFITQ_T4:   q = fq::Traits<fq::kFITQ_T4>::decode_step(w.data(), t); break;
                case fq::kFITQ_T5:   q = fq::Traits<fq::kFITQ_T5>::decode_step(w.data(), t); break;
                }
                for (int v = 0; v < 4; ++v) {
                    const uint8_t got = static_cast<uint8_t>((q >> (8 * v)) & 0xFFu);
                    if (got != q_ref[4 * t + v]) {
                        std::fprintf(stderr, "FAIL ring conformance type %d iter %d t=%d v=%d got=%u ref=%u\n",
                                     ty, iter, t, v, got, q_ref[4 * t + v]);
                        return false;
                    }
                }
            }
        }
    }
    std::printf("[PASS] FITQ 1.0 ring decoder conformance (types 58..63)\n");
    return true;
}

bool test_dequant_parity(cudaStream_t st) {
    std::mt19937 rng(23456);
    const int64_t n_rows = 16, n_cols = 512;
    const int64_t n_elems = n_rows * n_cols;
    for (int ty = fq::kFITQ_T2; ty <= fq::kFITQ_T5; ++ty) {
        const size_t nblocks = static_cast<size_t>(n_elems / 128);
        std::vector<uint8_t> h_src(nblocks * static_cast<size_t>(fq::block_bytes(ty)));
        fill_random_fitq_blocks(ty, h_src.data(), nblocks, rng);

        std::vector<float> h_cpu(static_cast<size_t>(n_elems));
        cpu::fitq_dequant_row(ty, h_src.data(), n_elems, h_cpu.data());

        void* d_src = nullptr;
        float* d_f32 = nullptr;
        uint16_t* d_f16 = nullptr;
        uint16_t* d_gu = nullptr;
        ck(cudaMalloc(&d_src, h_src.size()), "malloc src");
        ck(cudaMalloc(&d_f32, static_cast<size_t>(n_elems) * sizeof(float)), "malloc f32");
        ck(cudaMalloc(&d_f16, static_cast<size_t>(n_elems) * sizeof(uint16_t)), "malloc f16");
        ck(cudaMalloc(&d_gu, static_cast<size_t>(2 * n_elems) * sizeof(uint16_t)), "malloc gu");
        ck(cudaMemcpyAsync(d_src, h_src.data(), h_src.size(), cudaMemcpyHostToDevice, st), "cpy src");

        iq_dequant_f32(ty, d_src, n_elems, d_f32, st);
        iq_dequant_f16(ty, d_src, n_elems, d_f16, st);
        iq_dequant_gu_f16(ty, d_src, d_src, n_rows, n_cols, d_gu, st, nullptr, ty);

        std::vector<float> h_gpu_f32(static_cast<size_t>(n_elems));
        std::vector<uint16_t> h_gpu_f16(static_cast<size_t>(n_elems));
        std::vector<uint16_t> h_gpu_gu(static_cast<size_t>(2 * n_elems));
        ck(cudaMemcpyAsync(h_gpu_f32.data(), d_f32, h_gpu_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h f32");
        ck(cudaMemcpyAsync(h_gpu_f16.data(), d_f16, h_gpu_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st), "d2h f16");
        ck(cudaMemcpyAsync(h_gpu_gu.data(), d_gu, h_gpu_gu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st), "d2h gu");
        ck(cudaStreamSynchronize(st), "sync dequant");

        double max_err_f32 = 0.0, max_err_f16 = 0.0;
        for (int64_t i = 0; i < n_elems; ++i) {
            max_err_f32 = std::max(max_err_f32, std::fabs(static_cast<double>(h_gpu_f32[static_cast<size_t>(i)]) -
                                                          static_cast<double>(h_cpu[static_cast<size_t>(i)])));
            const float ref16 = f16_to_f32_host(f32_to_f16_host(h_cpu[static_cast<size_t>(i)]));
            const float got16 = f16_to_f32_host(h_gpu_f16[static_cast<size_t>(i)]);
            max_err_f16 = std::max(max_err_f16, std::fabs(static_cast<double>(got16) - static_cast<double>(ref16)));
        }
        // Check interleaved GU rows match d_f16 bit-for-bit.
        int gu_mismatches = 0;
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t c = 0; c < n_cols; ++c) {
                const uint16_t want = h_gpu_f16[static_cast<size_t>(r * n_cols + c)];
                if (h_gpu_gu[static_cast<size_t>((2 * r) * n_cols + c)] != want ||
                    h_gpu_gu[static_cast<size_t>((2 * r + 1) * n_cols + c)] != want) {
                    ++gu_mismatches;
                }
            }
        }
        cudaFree(d_src);
        cudaFree(d_f32);
        cudaFree(d_f16);
        cudaFree(d_gu);

        if (max_err_f32 > 1e-4 || max_err_f16 > 1e-2 || gu_mismatches > 0) {
            std::fprintf(stderr, "FAIL dequant %s: f32_err=%.3e f16_err=%.3e gu_mis=%d\n",
                         basalt::ggml_type_name(static_cast<uint32_t>(ty)), max_err_f32, max_err_f16, gu_mismatches);
            return false;
        }
        std::printf("[PASS] GPU dequant %-9s max_f32_err=%.2e max_f16_err=%.2e\n",
                    basalt::ggml_type_name(static_cast<uint32_t>(ty)), max_err_f32, max_err_f16);
    }
    return true;
}

struct PairCase {
    int gu_type;
    int up_type;
    int d_type;
    int64_t H;
    int64_t FF;
    const char* label;
};

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

bool test_cpu_and_gpu_experts(cudaStream_t st) {
    const PairCase cases[] = {
        {fq::kFITQ_T2,   fq::kFITQ_T2,   fq::kFITQ_T2,   512,  256, "T2/T2 512x256"},
        {fq::kFITQ_T2P5, fq::kFITQ_T2P5, fq::kFITQ_T2P5, 512,  256, "T2P5/T2P5 512x256"},
        {fq::kFITQ_T3,   fq::kFITQ_T3,   fq::kFITQ_T3P5, 2560, 640, "T3/T3P5 2560x640 (VX-P6)"},
        {fq::kFITQ_T3P5, fq::kFITQ_T4,   fq::kFITQ_T4,   512,  256, "T3P5+T4/T4 mixed 512x256"},
        {fq::kFITQ_T5,   fq::kFITQ_T5,   fq::kFITQ_T5,   2048, 512, "T5/T5 2048x512 (VX-Qwen4)"},
    };

    std::mt19937 rng(34567);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (const auto& c : cases) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(c.gu_type, c.d_type, c.H, c.FF, f, err, 0.0f, c.up_type)) {
            std::fprintf(stderr, "FAIL native_fmt %s: %s\n", c.label, err.c_str());
            return false;
        }
        if (!native_expert_supported(c.gu_type, c.d_type, c.H, c.FF, c.up_type)) {
            std::fprintf(stderr, "FAIL native_expert_supported %s\n", c.label);
            return false;
        }
        const NativeExpertLayout L = native_expert_layout(c.gu_type, c.d_type, c.H, c.FF, 0.0f, c.up_type);
        if (L.bytes != f.bytes || L.up_off != f.up_off || L.down_off != f.down_off) {
            std::fprintf(stderr, "FAIL layout mismatch %s\n", c.label);
            return false;
        }

        // Build 2 experts and 4 tokens (group 0 has 1 token -> nc==1 path; group 1 has 3 tokens -> multi-nc path).
        constexpr int kExp = 2;
        constexpr int kTok = 4;
        std::vector<uint8_t> blobs(static_cast<size_t>(kExp) * f.bytes);
        for (int e = 0; e < kExp; ++e) {
            uint8_t* b = blobs.data() + static_cast<size_t>(e) * f.bytes;
            fill_random_fitq_blocks(c.gu_type, b, static_cast<size_t>(c.FF * c.H / 128), rng);
            fill_random_fitq_blocks(c.up_type, b + f.up_off, static_cast<size_t>(c.FF * c.H / 128), rng);
            fill_random_fitq_blocks(c.d_type, b + f.down_off, static_cast<size_t>(c.H * c.FF / 128), rng);
        }

        std::vector<float> x(static_cast<size_t>(kTok * c.H));
        for (float& v : x) v = nd(rng);

        // CPU scalar reference & AVX2 check on expert 1 across all 4 tokens + T=1 bit-invariance.
        const float* x_ptrs[kTok];
        for (int t = 0; t < kTok; ++t) x_ptrs[t] = x.data() + static_cast<size_t>(t) * static_cast<size_t>(c.H);

        std::vector<float> ff_s(static_cast<size_t>(kTok * c.FF)), ff_a(static_cast<size_t>(kTok * c.FF)),
            ff_a1(static_cast<size_t>(c.FF));
        std::vector<float> out_s(static_cast<size_t>(kTok * c.H)), out_a(static_cast<size_t>(kTok * c.H)),
            out_a1(static_cast<size_t>(c.H));
        float* ffs_p[kTok];
        float* ffa_p[kTok];
        float* outs_p[kTok];
        float* outa_p[kTok];
        const float* hs_p[kTok];
        const float* ha_p[kTok];
        for (int t = 0; t < kTok; ++t) {
            ffs_p[t] = ff_s.data() + static_cast<size_t>(t) * static_cast<size_t>(c.FF);
            ffa_p[t] = ff_a.data() + static_cast<size_t>(t) * static_cast<size_t>(c.FF);
            hs_p[t] = ffs_p[t];
            ha_p[t] = ffa_p[t];
            outs_p[t] = out_s.data() + static_cast<size_t>(t) * static_cast<size_t>(c.H);
            outa_p[t] = out_a.data() + static_cast<size_t>(t) * static_cast<size_t>(c.H);
        }

        const uint8_t* exp1 = blobs.data() + f.bytes;
        cpu::fitq_gu_rows_scalar(f, exp1, x_ptrs, kTok, ffs_p, 0, static_cast<int>(c.FF));
        cpu::fitq_down_rows_scalar(f, exp1, hs_p, kTok, outs_p, 0, static_cast<int>(c.H));

        if (cpu::cpu_avx2_ok()) {
            cpu::fitq_gu_rows_avx2(f, exp1, x_ptrs, kTok, ffa_p, 0, static_cast<int>(c.FF));
            cpu::fitq_down_rows_avx2(f, exp1, ha_p, kTok, outa_p, 0, static_cast<int>(c.H));
            float* ff1_p[1] = {ff_a1.data()};
            const float* h1_p[1] = {ff_a1.data()};
            float* out1_p[1] = {out_a1.data()};
            cpu::fitq_gu_rows_avx2(f, exp1, x_ptrs, 1, ff1_p, 0, static_cast<int>(c.FF));
            cpu::fitq_down_rows_avx2(f, exp1, h1_p, 1, out1_p, 0, static_cast<int>(c.H));

            // The engine's path (prepared once, then row parts; VNNI where the CPU has it) is bit-equal to AVX2.
            std::vector<float> ff_p(ff_a.size()), out_p(out_a.size());
            std::vector<std::vector<uint8_t>> px(kTok, std::vector<uint8_t>(cpu::fitq_prep_bytes(c.H))),
                ph(kTok, std::vector<uint8_t>(cpu::fitq_prep_bytes(c.FF)));
            const void* pxp[kTok];
            const void* php[kTok];
            float* ffp[kTok];
            float* outp[kTok];
            for (int t = 0; t < kTok; ++t) {
                cpu::fitq_prep(x_ptrs[t], c.H, px[t].data());
                pxp[t] = px[t].data();
                php[t] = ph[t].data();
                ffp[t] = ff_p.data() + static_cast<size_t>(t * c.FF);
                outp[t] = out_p.data() + static_cast<size_t>(t * c.H);
            }
            for (int r = 0; r < c.FF; r += 13)
                cpu::fitq_gu_rows_prepped(f, exp1, pxp, kTok, ffp, r, static_cast<int>((std::min<int64_t>)(r + 13, c.FF)));
            for (int t = 0; t < kTok; ++t) cpu::fitq_prep(ffp[t], c.FF, ph[t].data());
            for (int r = 0; r < c.H; r += 97)
                cpu::fitq_down_rows_prepped(f, exp1, php, kTok, outp, r, static_cast<int>((std::min<int64_t>)(r + 97, c.H)));
            if (std::memcmp(ff_p.data(), ff_a.data(), ff_a.size() * sizeof(float)) != 0 ||
                std::memcmp(out_p.data(), out_a.data(), out_a.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL CPU prepared path %s: differs from AVX2\n", c.label);
                return false;
            }

            const double err_cpu = rel_l2(out_a, out_s);
            const bool bit_inv = (std::memcmp(out_a1.data(), out_a.data(), static_cast<size_t>(c.H) * sizeof(float)) == 0);
            if (err_cpu > 1e-4 || !bit_inv) {
                std::fprintf(stderr, "FAIL CPU AVX2 %s: rel_l2=%.3e bit_inv=%d\n", c.label, err_cpu, bit_inv ? 1 : 0);
                return false;
            }
        }

        // Compute CPU reference for group 0 (expert 0, tok 0) and group 1 (expert 1, toks 1,2,3).
        std::vector<float> ref_gpu_out(static_cast<size_t>(kTok * c.H));
        {
            std::vector<float> ff0(static_cast<size_t>(c.FF));
            float* fp0[1] = {ff0.data()};
            const float* hp0[1] = {ff0.data()};
            float* op0[1] = {ref_gpu_out.data()};
            cpu::fitq_gu_rows_scalar(f, blobs.data(), x_ptrs, 1, fp0, 0, static_cast<int>(c.FF));
            cpu::fitq_down_rows_scalar(f, blobs.data(), hp0, 1, op0, 0, static_cast<int>(c.H));
            std::memcpy(ref_gpu_out.data() + c.H, out_s.data() + c.H, static_cast<size_t>(3 * c.H) * sizeof(float));
        }

        // GPU grouped call: group 0 -> entry 0 (tok 0, dst 0), group 1 -> entries 1,2,3 (toks 1,2,3, dsts 1,2,3).
        uint8_t* d_blobs = nullptr;
        float* d_x = nullptr;
        float* d_out = nullptr;
        void* d_scr = nullptr;
        unsigned long long* d_ptr = nullptr;
        int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;

        const size_t scr_bytes = native_expert_scratch_bytes(L, kTok);
        ck(cudaMalloc(&d_blobs, blobs.size()), "malloc blobs");
        ck(cudaMalloc(&d_x, x.size() * sizeof(float)), "malloc x");
        ck(cudaMalloc(&d_out, ref_gpu_out.size() * sizeof(float)), "malloc out");
        ck(cudaMalloc(&d_scr, scr_bytes), "malloc scr");
        ck(cudaMalloc(&d_ptr, 2 * sizeof(unsigned long long)), "malloc ptr");
        ck(cudaMalloc(&d_start, 3 * sizeof(int32_t)), "malloc start");
        ck(cudaMalloc(&d_ng, sizeof(int32_t)), "malloc ng");
        ck(cudaMalloc(&d_dst, kTok * sizeof(int32_t)), "malloc dst");
        ck(cudaMalloc(&d_tok, kTok * sizeof(int32_t)), "malloc tok");

        const unsigned long long h_ptr[2] = {
            reinterpret_cast<unsigned long long>(d_blobs),
            reinterpret_cast<unsigned long long>(d_blobs + f.bytes),
        };
        const int32_t h_start[3] = {0, 1, 4};
        const int32_t h_ng = 2;
        const int32_t h_dst[kTok] = {0, 1, 2, 3};
        const int32_t h_tok[kTok] = {0, 1, 2, 3};

        ck(cudaMemcpyAsync(d_blobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice, st), "h2d blobs");
        ck(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d x");
        ck(cudaMemcpyAsync(d_ptr, h_ptr, sizeof(h_ptr), cudaMemcpyHostToDevice, st), "h2d ptr");
        ck(cudaMemcpyAsync(d_start, h_start, sizeof(h_start), cudaMemcpyHostToDevice, st), "h2d start");
        ck(cudaMemcpyAsync(d_ng, &h_ng, sizeof(h_ng), cudaMemcpyHostToDevice, st), "h2d ng");
        ck(cudaMemcpyAsync(d_dst, h_dst, sizeof(h_dst), cudaMemcpyHostToDevice, st), "h2d dst");
        ck(cudaMemcpyAsync(d_tok, h_tok, sizeof(h_tok), cudaMemcpyHostToDevice, st), "h2d tok");

        native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 2, kTok, d_x, d_scr, d_out, st, 0);

        std::vector<float> h_gpu_out(ref_gpu_out.size());
        ck(cudaMemcpyAsync(h_gpu_out.data(), d_out, h_gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h out");
        ck(cudaStreamSynchronize(st), "sync grouped");

        const double err_gpu = rel_l2(h_gpu_out, ref_gpu_out);

        cudaFree(d_blobs);
        cudaFree(d_x);
        cudaFree(d_out);
        cudaFree(d_scr);
        cudaFree(d_ptr);
        cudaFree(d_start);
        cudaFree(d_ng);
        cudaFree(d_dst);
        cudaFree(d_tok);

        if (err_gpu > 0.025) {
            std::fprintf(stderr, "FAIL GPU grouped %s: rel_l2=%.4f\n", c.label, err_gpu);
            return false;
        }
        std::printf("[PASS] CPU+GPU grouped %-28s rel_l2=%.5f\n", c.label, err_gpu);
    }
    return true;
}

bool test_mmvq_parity(cudaStream_t st) {
    std::mt19937 rng(45678);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int n_in = 1024, n_out = 256, ncols = 4;
    std::vector<float> x(static_cast<size_t>(ncols * n_in));
    for (float& v : x) v = nd(rng);

    float* d_x = nullptr;
    float* d_y = nullptr;
    ck(cudaMalloc(&d_x, x.size() * sizeof(float)), "malloc mmvq x");
    ck(cudaMalloc(&d_y, static_cast<size_t>(ncols * n_out) * sizeof(float)), "malloc mmvq y");
    ck(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d mmvq x");

    for (int ty = fq::kFITQ_T2; ty <= fq::kFITQ_T5; ++ty) {
        const size_t rb = fq::row_bytes(ty, n_in);
        std::vector<uint8_t> w(static_cast<size_t>(n_out) * rb);
        fill_random_fitq_blocks(ty, w.data(), static_cast<size_t>(n_out * (n_in / 128)), rng);

        std::vector<float> ref(static_cast<size_t>(ncols * n_out), 0.0f);
        std::vector<float> row_f(static_cast<size_t>(n_in));
        for (int r = 0; r < n_out; ++r) {
            cpu::fitq_dequant_row(ty, w.data() + static_cast<size_t>(r) * rb, n_in, row_f.data());
            for (int c = 0; c < ncols; ++c) {
                double s = 0.0;
                for (int k = 0; k < n_in; ++k)
                    s += static_cast<double>(row_f[static_cast<size_t>(k)]) *
                         static_cast<double>(x[static_cast<size_t>(c * n_in + k)]);
                ref[static_cast<size_t>(c * n_out + r)] = static_cast<float>(s);
            }
        }

        void* d_w = nullptr;
        ck(cudaMalloc(&d_w, w.size()), "malloc mmvq w");
        ck(cudaMemcpyAsync(d_w, w.data(), w.size(), cudaMemcpyHostToDevice, st), "h2d mmvq w");
        fitq_mmvq_f32(ty, d_w, d_x, d_y, n_in, n_out, ncols, st);
        std::vector<float> got(static_cast<size_t>(ncols * n_out));
        ck(cudaMemcpyAsync(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h mmvq y");
        ck(cudaStreamSynchronize(st), "sync mmvq");
        cudaFree(d_w);

        const double err = rel_l2(got, ref);
        if (err > 0.02) {
            std::fprintf(stderr, "FAIL MMVQ %s: rel_l2=%.4f\n",
                         basalt::ggml_type_name(static_cast<uint32_t>(ty)), err);
            cudaFree(d_x);
            cudaFree(d_y);
            return false;
        }
        std::printf("[PASS] GPU MMVQ %-9s (ncols=%d) rel_l2=%.5f\n",
                    basalt::ggml_type_name(static_cast<uint32_t>(ty)), ncols, err);
    }
    cudaFree(d_x);
    cudaFree(d_y);
    return true;
}

void run_microbench(cudaStream_t st) {
    struct BenchCfg {
        int gu_type, d_type;
        int64_t H, FF;
        int ng, entries, T;
        const char* name;
    };
    const BenchCfg cfgs[] = {
        {fq::kFITQ_T3, fq::kFITQ_T3P5, 2560, 640, 8,  8,  1, "VX-P6 T3/T3P5 2560x640 T1 K=8"},
        {fq::kFITQ_T5, fq::kFITQ_T5,   2048, 512, 8,  8,  1, "VX-Qwen4 T5/T5 2048x512 T1 K=8"},
        {fq::kFITQ_T5, fq::kFITQ_T5,   2048, 512, 32, 64, 8, "VX-Qwen4 T5/T5 2048x512 T8 G32"},
    };
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "ev0");
    ck(cudaEventCreate(&t1), "ev1");

    for (const auto& c : cfgs) {
        const NativeExpertLayout L = native_expert_layout(c.gu_type, c.d_type, c.H, c.FF);
        uint8_t* d_blobs = nullptr;
        float *d_x = nullptr, *d_out = nullptr;
        void* d_scr = nullptr;
        unsigned long long* d_ptr = nullptr;
        int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;

        ck(cudaMalloc(&d_blobs, static_cast<size_t>(c.ng) * L.bytes), "mb blobs");
        ck(cudaMemsetAsync(d_blobs, 0x3C, static_cast<size_t>(c.ng) * L.bytes, st), "mb set");
        ck(cudaMalloc(&d_x, static_cast<size_t>(c.T * c.H) * sizeof(float)), "mb x");
        ck(cudaMemsetAsync(d_x, 0, static_cast<size_t>(c.T * c.H) * sizeof(float), st), "mb x set");
        ck(cudaMalloc(&d_out, static_cast<size_t>(c.entries * c.H) * sizeof(float)), "mb out");
        ck(cudaMalloc(&d_scr, native_expert_scratch_bytes(L, c.entries)), "mb scr");
        ck(cudaMalloc(&d_ptr, static_cast<size_t>(c.ng) * sizeof(unsigned long long)), "mb ptr");
        ck(cudaMalloc(&d_start, static_cast<size_t>(c.ng + 1) * sizeof(int32_t)), "mb start");
        ck(cudaMalloc(&d_ng, sizeof(int32_t)), "mb ng");
        ck(cudaMalloc(&d_dst, static_cast<size_t>(c.entries) * sizeof(int32_t)), "mb dst");
        ck(cudaMalloc(&d_tok, static_cast<size_t>(c.entries) * sizeof(int32_t)), "mb tok");

        std::vector<unsigned long long> h_ptr(static_cast<size_t>(c.ng));
        std::vector<int32_t> h_start(static_cast<size_t>(c.ng + 1)), h_dst(static_cast<size_t>(c.entries)),
            h_tok(static_cast<size_t>(c.entries), 0);
        const int per_g = c.entries / c.ng;
        for (int i = 0; i < c.ng; ++i) {
            h_ptr[static_cast<size_t>(i)] = reinterpret_cast<unsigned long long>(d_blobs + static_cast<size_t>(i) * L.bytes);
            h_start[static_cast<size_t>(i)] = i * per_g;
        }
        h_start[static_cast<size_t>(c.ng)] = c.entries;
        for (int e = 0; e < c.entries; ++e) {
            h_dst[static_cast<size_t>(e)] = e;
            h_tok[static_cast<size_t>(e)] = e % c.T;
        }
        ck(cudaMemcpyAsync(d_ptr, h_ptr.data(), h_ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st), "mb cpy ptr");
        ck(cudaMemcpyAsync(d_start, h_start.data(), h_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "mb cpy start");
        ck(cudaMemcpyAsync(d_ng, &c.ng, sizeof(int32_t), cudaMemcpyHostToDevice, st), "mb cpy ng");
        ck(cudaMemcpyAsync(d_dst, h_dst.data(), h_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "mb cpy dst");
        ck(cudaMemcpyAsync(d_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "mb cpy tok");
        ck(cudaStreamSynchronize(st), "mb h2d sync");

        for (int w = 0; w < 5; ++w)
            native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, c.ng, c.entries, d_x, d_scr, d_out, st, 0);
        ck(cudaStreamSynchronize(st), "mb warm");

        constexpr int kIters = 50;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "mb cap begin");
        for (int it = 0; it < kIters; ++it)
            native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, c.ng, c.entries, d_x, d_scr, d_out, st, 0);
        ck(cudaStreamEndCapture(st, &graph), "mb cap end");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "mb graph inst");
        ck(cudaGraphLaunch(exec, st), "mb graph warm");
        ck(cudaStreamSynchronize(st), "mb graph warm sync");

        double best_us = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            ck(cudaEventRecord(t0, st), "mb t0");
            ck(cudaGraphLaunch(exec, st), "mb graph run");
            ck(cudaEventRecord(t1, st), "mb t1");
            ck(cudaStreamSynchronize(st), "mb sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, t0, t1), "mb elapsed");
            const double us = (static_cast<double>(ms) * 1000.0) / kIters;
            if (us < best_us) best_us = us;
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        const double gb = static_cast<double>(c.ng) * static_cast<double>(L.bytes) / 1e9;
        const double gbps = gb / (best_us * 1e-6);
        std::printf("[BENCH-GPU] %-32s %.1f us/layer  (%.2f MB -> %.1f GB/s effective)\n",
                    c.name, best_us, gb * 1e3, gbps);

        cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_out); cudaFree(d_scr);
        cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    }
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
}

void run_cpu_microbench() {
    struct CpuCfg { int gu, dn; int64_t H, FF; int T; const char* name; };
    const CpuCfg cfgs[] = {
        {fq::kFITQ_T3, fq::kFITQ_T3P5, 2560, 640, 1, "CPU VX-P6 T3/T3P5 2560x640 T1"},
        {fq::kFITQ_T3, fq::kFITQ_T3P5, 2560, 640, 4, "CPU VX-P6 T3/T3P5 2560x640 T4"},
        {fq::kFITQ_T5, fq::kFITQ_T5,   2048, 512, 1, "CPU VX-Qwen4 T5/T5 2048x512 T1"},
        {fq::kFITQ_T5, fq::kFITQ_T5,   2048, 512, 4, "CPU VX-Qwen4 T5/T5 2048x512 T4"},
    };
    for (const auto& c : cfgs) {
        const NativeExpertLayout L = native_expert_layout(c.gu, c.dn, c.H, c.FF);
        cpu::NativeFmt f{};
        std::string err;
        if (!cpu::native_fmt(c.gu, c.dn, c.H, c.FF, f, err)) continue;
        std::vector<uint8_t> blob(L.bytes, 0x3Cu);
        std::vector<float> x(static_cast<size_t>(c.T * c.H), 0.125f);
        std::vector<float> ff(static_cast<size_t>(c.T * c.FF), 0.0f);
        std::vector<float> out(static_cast<size_t>(c.T * c.H), 0.0f);
        std::vector<const void*> xp(static_cast<size_t>(c.T)), fcp(static_cast<size_t>(c.T));
        std::vector<float*> fp(static_cast<size_t>(c.T)), op(static_cast<size_t>(c.T));
        for (int t = 0; t < c.T; ++t) {
            xp[t] = x.data() + static_cast<size_t>(t * c.H);
            fp[t] = ff.data() + static_cast<size_t>(t * c.FF);
            fcp[t] = fp[t];
            op[t] = out.data() + static_cast<size_t>(t * c.H);
        }
        std::vector<std::vector<uint8_t>> hq(static_cast<size_t>(c.T), std::vector<uint8_t>(f.h_bytes));
        cpu::native_gu_rows(f, blob.data(), xp.data(), c.T, fp.data(), 0, static_cast<int>(c.FF));
        for (int t = 0; t < c.T; ++t) {
            cpu::native_quant_h(f, fp[t], hq[t].data());
            fcp[t] = hq[t].data();
        }
        cpu::native_down_rows(f, blob.data(), fcp.data(), c.T, op.data(), 0, static_cast<int>(c.H));
        // Whole-expert calls, then the pool's task sizes (its per-task overhead shows only here).
        for (const bool tasks : {false, true}) {
            const int gstep = static_cast<int>(tasks ? 16 : c.FF), dstep = static_cast<int>(tasks ? 96 : c.H);
            constexpr int kIters = 20;
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::vector<uint8_t>> px(static_cast<size_t>(c.T),
                                                 std::vector<uint8_t>(cpu::fitq_prep_bytes(c.H)));
            std::vector<const void*> pxp(static_cast<size_t>(c.T));
            for (int it = 0; it < kIters; ++it) {
                for (int t = 0; t < c.T; ++t) {
                    cpu::fitq_prep(static_cast<const float*>(xp[t]), c.H, px[t].data());
                    pxp[t] = px[t].data();
                }
                for (int r = 0; r < static_cast<int>(c.FF); r += gstep)
                    cpu::fitq_gu_rows_prepped(f, blob.data(), pxp.data(), c.T, fp.data(), r,
                                              std::min(r + gstep, static_cast<int>(c.FF)));
                for (int t = 0; t < c.T; ++t) cpu::native_quant_h(f, fp[t], hq[t].data());
                for (int r = 0; r < static_cast<int>(c.H); r += dstep)
                    cpu::native_down_rows(f, blob.data(), fcp.data(), c.T, op.data(), r,
                                          std::min(r + dstep, static_cast<int>(c.H)));
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
            const double gbps = (static_cast<double>(L.bytes) / 1e9) / (us * 1e-6);
            std::printf("[BENCH-CPU] %-32s %-5s %.1f us/expert (%.2f GB/s 1-thread)\n",
                        c.name, tasks ? "tasks" : "whole", us, gbps);
        }
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("No CUDA device; skipping GPU checks\n");
        return test_ring_conformance() ? 77 : 1;
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream create");

    bool ok = true;
    ok = test_ring_conformance() && ok;
    ok = test_dequant_parity(st) && ok;
    ok = test_cpu_and_gpu_experts(st) && ok;
    ok = test_mmvq_parity(st) && ok;
    if (ok) {
        run_microbench(st);
        run_cpu_microbench();
    }

    cudaStreamDestroy(st);
    return ok ? 0 : 1;
}
