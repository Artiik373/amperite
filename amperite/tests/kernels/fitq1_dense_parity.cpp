// FITQ 1.0 dense products: the GPU rotation and int8 tensor-core product against the CPU scalar rows bit for bit,
// and a microbenchmark of the engine's matrix shapes.
#include "basalt/kernels/cpu/fitq1_cpu.hpp"
#include "basalt/kernels/fitq1_gpu.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace fq = basalt::kernels::fitq1;
namespace cpu = basalt::kernels::cpu;
using basalt::kernels::Fitq1Dense;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

const char* kName[fq::kCodes + 1] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8"};

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t n_) : n(n_) { ck(cudaMalloc(&p, n * sizeof(T)), "malloc"); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "up"); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
        return v;
    }
};

struct Matrix {
    std::vector<uint16_t> s_row;
    std::vector<uint32_t> in_signs, out_signs, data;
    std::vector<int32_t> in_perm, out_perm;
    Dev<uint16_t> d_s_row;
    Dev<uint32_t> d_in, d_out, d_data;
    Dev<int32_t> d_in_perm, d_out_perm;
    Fitq1Dense m;

    static std::vector<uint32_t> words(size_t n, std::mt19937& rng) {
        std::vector<uint32_t> v(n);
        for (uint32_t& w : v) w = rng();
        return v;
    }
    static std::vector<int32_t> perm(int n, std::mt19937& rng) {
        std::vector<int32_t> v(static_cast<size_t>(n));
        std::iota(v.begin(), v.end(), 0);
        std::shuffle(v.begin(), v.end(), rng);
        return v;
    }
    static std::vector<uint16_t> scales(int n, std::mt19937& rng) {
        std::vector<uint16_t> v(static_cast<size_t>(n));
        for (uint16_t& s : v) s = static_cast<uint16_t>(0x3000 + (rng() & 0x3FF));
        return v;
    }
    Matrix(int code, int rows, int cols, int rot_in, int rot_out, std::mt19937& rng)
        : s_row(scales(rows, rng)), in_signs(words(static_cast<size_t>((cols + 31) / 32), rng)),
          out_signs(words(static_cast<size_t>((rows + 31) / 32), rng)),
          data(words(code == fq::kPlain8 ? static_cast<size_t>(rows) * cols / 4
                                         : static_cast<size_t>(rows / 16) * (cols / 16) * fq::tile_words(code), rng)),
          in_perm(perm(cols, rng)), out_perm(perm(rows, rng)), d_s_row(s_row), d_in(in_signs), d_out(out_signs),
          d_data(data), d_in_perm(in_perm), d_out_perm(out_perm) {
        m = {code, rows, cols, rot_in, rot_out, code == fq::kPlain8 ? 1.f : 0.02f, d_s_row.p, d_in.p, d_out.p, d_data.p,
             nullptr, nullptr};
    }
};

// The CPU's answer: the same permutations around fitq1_prep and the scalar rows.
std::vector<float> reference(const Matrix& x, const std::vector<float>& in, int T) {
    const Fitq1Dense& m = x.m;
    cpu::Fitq1Matrix c{m.code, m.rows, m.cols, m.rot_out, m.unit, x.s_row.data(), x.out_signs.data(), x.data.data()};
    std::vector<float> y(static_cast<size_t>(T) * m.rows), raw(y.size()), xp(static_cast<size_t>(m.cols));
    std::vector<int8_t> a(static_cast<size_t>(T) * m.cols);
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int nt = std::min(8, T - t0);
        cpu::Fitq1Act acts[8];
        float* out[8];
        for (int t = 0; t < nt; ++t) {
            const float* row = in.data() + static_cast<size_t>(t0 + t) * m.cols;
            for (int i = 0; i < m.cols; ++i) xp[static_cast<size_t>(i)] = row[m.in_perm ? x.in_perm[static_cast<size_t>(i)] : i];
            acts[t] = cpu::fitq1_prep(xp.data(), m.cols, m.rot_in, x.in_signs.data(), a.data() + static_cast<size_t>(t0 + t) * m.cols);
            out[t] = raw.data() + static_cast<size_t>(t0 + t) * m.rows;
        }
        cpu::fitq1_rows_scalar(c, acts, nt, out, 0, m.rows);
    }
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < m.rows; ++r)
            y[static_cast<size_t>(t) * m.rows + (m.out_perm ? x.out_perm[static_cast<size_t>(r)] : r)] =
                raw[static_cast<size_t>(t) * m.rows + r];
    return y;
}

bool parity(int code, int rows, int cols, int rot_in, int rot_out, int T, bool perms, std::mt19937& rng) {
    Matrix x(code, rows, cols, rot_in, rot_out, rng);
    if (perms) {
        x.m.in_perm = x.d_in_perm.p;
        x.m.out_perm = x.d_out_perm.p;
    }
    std::normal_distribution<float> nd;
    std::vector<float> in(static_cast<size_t>(T) * cols);
    for (float& v : in) v = nd(rng);
    Dev<float> d_in(in), d_y(static_cast<size_t>(T) * rows), d_scale(static_cast<size_t>(T));
    Dev<int8_t> d_a(static_cast<size_t>(T) * cols);
    Dev<int32_t> d_sum(static_cast<size_t>(T));
    basalt::kernels::fitq1_prep_gpu(x.m, d_in.p, cols, T, d_a.p, d_scale.p, d_sum.p, nullptr);
    basalt::kernels::fitq1_dense_gpu(x.m, d_a.p, d_scale.p, d_sum.p, d_y.p, rows, T, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<float> ref = reference(x, in, T), got = d_y.host();
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) bad += std::memcmp(&ref[i], &got[i], 4) != 0;
    std::printf("[%s] %-6s %5d x %4d rot %4d/%3d T %3d%s", bad ? "FAIL" : "PASS", kName[code], rows, cols, rot_in, rot_out, T,
                perms ? " permuted" : "");
    if (bad) std::printf("  (%zu of %zu values differ)", bad, ref.size());
    std::printf("\n");
    return bad == 0;
}

// The engine's path: a registered record, Q8_1 columns through native_mmvq, against the CPU on the columns' values; and
// the FP16 preparation against the FP32 one.
bool record_parity(int code, int rows, int cols, int T, std::mt19937& rng) {
    Matrix x(code, rows, cols, cols, 128, rng);
    namespace f1 = basalt::kernels::fitq1;
    const size_t bytes = f1::record_bytes(code, rows, cols, true, true);
    std::vector<uint8_t> rec(bytes, 0);
    uint32_t w[8] = {f1::kRecordMagic, static_cast<uint32_t>(code), static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                     static_cast<uint32_t>(cols), 128u, 0u, 3u};
    std::memcpy(&w[6], &x.m.unit, 4);
    std::memcpy(rec.data(), w, sizeof w);
    f1::Record r;
    f1::parse_record(w, r);
    std::memcpy(rec.data() + r.in_signs, x.in_signs.data(), 4 * x.in_signs.size());
    std::memcpy(rec.data() + r.s_row, x.s_row.data(), 2 * x.s_row.size());
    std::memcpy(rec.data() + r.out_signs, x.out_signs.data(), 4 * x.out_signs.size());
    std::memcpy(rec.data() + r.data, x.data.data(), f1::data_bytes(code, rows, cols));
    std::memcpy(rec.data() + r.in_perm, x.in_perm.data(), 4 * x.in_perm.size());
    std::memcpy(rec.data() + r.out_perm, x.out_perm.data(), 4 * x.out_perm.size());
    Dev<uint8_t> d_rec(rec);
    basalt::kernels::fitq1_register(d_rec.p, r);

    std::normal_distribution<float> nd;
    std::vector<float> in(static_cast<size_t>(T) * cols);
    std::vector<uint16_t> in16(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        const __half h = __float2half(nd(rng));
        std::memcpy(&in16[i], &h, 2);
        in[i] = __half2float(h);
    }
    const size_t q_bytes = basalt::kernels::native_q8_1_bytes(cols, T), xrow = q_bytes / T;
    Dev<float> d_in(in), d_y(static_cast<size_t>(T) * rows);
    Dev<uint8_t> d_q(q_bytes);
    cudaStream_t stream;   // the engine's products take an explicit stream
    ck(cudaStreamCreate(&stream), "stream");
    basalt::kernels::native_quantize_q8_1(d_in.p, d_q.p, cols, T, stream);
    basalt::kernels::native_mmvq(140 + code, d_rec.p, d_q.p, d_y.p, cols, rows, T, stream);
    ck(cudaDeviceSynchronize(), "sync");
    const std::vector<uint8_t> q = d_q.host();
    std::vector<float> xq(in.size());
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < cols; ++i) {
            const uint8_t* block = q.data() + static_cast<size_t>(t) * xrow + i / 32 * 36;
            __half step;
            std::memcpy(&step, block, 2);
            xq[static_cast<size_t>(t) * cols + i] = __half2float(step) * static_cast<int8_t>(block[4 + i % 32]);
        }
    x.m.in_perm = x.d_in_perm.p;
    x.m.out_perm = x.d_out_perm.p;
    const std::vector<float> ref = reference(x, xq, T), got = d_y.host();
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) bad += std::memcmp(&ref[i], &got[i], 4) != 0;

    Dev<uint16_t> d_in16(in16);
    Dev<int8_t> a32(static_cast<size_t>(T) * cols), a16(static_cast<size_t>(T) * cols);
    Dev<float> scale(static_cast<size_t>(T));
    Dev<int32_t> sum(static_cast<size_t>(T));
    basalt::kernels::fitq1_prep_gpu(x.m, d_in.p, cols, T, a32.p, scale.p, sum.p, nullptr);
    basalt::kernels::fitq1_prep_gpu(x.m, d_in16.p, cols, T, a16.p, scale.p, sum.p, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    const bool same16 = a32.host() == a16.host();
    const bool ok = bad == 0 && same16;
    std::printf("[%s] %-6s %5d x %4d T %3d record, Q8_1 input: %zu values differ; FP16 preparation %s\n", ok ? "PASS" : "FAIL",
                kName[code], rows, cols, T, bad, same16 ? "matches" : "differs");
    return ok;
}

void bench(int code, int rows, int cols, int rot_out, int T, std::mt19937& rng) {
    Matrix x(code, rows, cols, cols, rot_out, rng);
    std::vector<float> in(static_cast<size_t>(T) * cols, 0.5f);
    Dev<float> d_in(in), d_y(static_cast<size_t>(T) * rows), d_scale(static_cast<size_t>(T));
    Dev<int8_t> d_a(static_cast<size_t>(T) * cols);
    Dev<int32_t> d_sum(static_cast<size_t>(T));
    auto run = [&] {
        basalt::kernels::fitq1_prep_gpu(x.m, d_in.p, cols, T, d_a.p, d_scale.p, d_sum.p, nullptr);
        basalt::kernels::fitq1_dense_gpu(x.m, d_a.p, d_scale.p, d_sum.p, d_y.p, rows, T, nullptr);
    };
    run();
    ck(cudaDeviceSynchronize(), "sync");
    double us = 1e30;   // the best of the batches: the card may be shared
    for (int batch = 0; batch < 15; ++batch) {
        constexpr int kIters = 8;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) run();
        ck(cudaDeviceSynchronize(), "sync");
        us = std::min(us, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters);
    }
    std::printf("[BENCH-GPU] FITQ1 dense %-6s %5d x %4d T %4d  %9.1f us (%.1f TMAC/s)\n", kName[code], rows, cols, T, us,
                static_cast<double>(rows) * cols * T / us / 1e6);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    std::mt19937 rng(11);
    bool ok = true;
    for (int code = 0; code <= fq::kCodes; ++code) ok &= parity(code, 256, 512, 512, 128, 5, false, rng);
    for (const int code : {static_cast<int>(fq::kPlain8), static_cast<int>(fq::kT5), static_cast<int>(fq::kT6)}) {
        ok &= parity(code, 2048, 4096, 2048, 128, 1, true, rng);
        ok &= parity(code, 4096, 2048, 2048, 128, 77, true, rng);
    }
    ok &= parity(fq::kPlain8, 4096, 2048, 2048, 1, 3, false, rng);
    ok &= record_parity(fq::kT5, 2048, 4096, 1, rng);
    ok &= record_parity(fq::kPlain8, 4096, 2048, 77, rng);
    for (const int code : {static_cast<int>(fq::kPlain8), static_cast<int>(fq::kT5), static_cast<int>(fq::kT6)})
        for (const int T : {1, 8, 1024}) bench(code, 8192, 2048, 128, T, rng);
    bench(fq::kPlain8, 248320, 2048, 1, 1, rng);
    return ok ? 0 : 1;
}
