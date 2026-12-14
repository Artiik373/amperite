// The FITQ1 expert kernels against the CPU's rows on random records: groups of different codes and sizes, permuted
// destinations, and the one-expert FP16 entry; then a bench of a decode step's and a prompt chunk's shape.
#include "basalt/kernels/cpu/fitq1_cpu.hpp"
#include "basalt/kernels/fitq1_blob.hpp"
#include "basalt/kernels/fitq1_gpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace fq = basalt::kernels::fitq1;
namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int kEmbd = 2048, kFF = 512;
const char* const kName[] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("[FAIL] %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t n) : n(n) { ck(cudaMalloc(&p, n * sizeof(T)), "alloc"); }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { ck(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "up"); }
    ~Dev() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
        return h;
    }
};

// random words as streams; signs as the format's; row scales that keep the outputs of order one
void append_record(std::vector<uint8_t>& blob, int code, int rows, int cols, int rot_in, int rot_out, std::mt19937& rng) {
    const size_t at = blob.size();
    blob.resize(at + fq::record_bytes(code, rows, cols));
    uint8_t* p = blob.data() + at;
    const float unit = 1.f / 64.f;
    uint32_t head[8] = {fq::kRecordMagic, static_cast<uint32_t>(code), static_cast<uint32_t>(rows),
                        static_cast<uint32_t>(cols), static_cast<uint32_t>(rot_in), static_cast<uint32_t>(rot_out), 0, 0};
    std::memcpy(&head[6], &unit, 4);
    std::memcpy(p, head, 32);
    fq::Record r;
    if (!fq::read_record(p, r)) std::exit(1);
    for (size_t i = r.in_signs; i < r.s_row; ++i) p[i] = static_cast<uint8_t>(rng());
    for (int i = 0; i < rows; ++i) {
        const __half h = __float2half(0.005f * (1.f + (rng() % 100) / 100.f));
        std::memcpy(p + r.s_row + 2 * i, &h, 2);
    }
    for (size_t i = r.out_signs; i < r.bytes; ++i) p[i] = static_cast<uint8_t>(rng());
}

struct Expert {
    std::vector<uint8_t> blob;
    int code_gu, code_d;
};

Expert make_expert(int gu, int d, std::mt19937& rng) {
    Expert e{{}, gu, d};
    append_record(e.blob, gu, 2 * kFF, kEmbd, kEmbd, 128, rng);
    append_record(e.blob, d, kEmbd, kFF, 256, 128, rng);
    return e;
}

std::vector<float> reference(const Expert& e, const float* x, float limit) {
    cpu::NativeFmt f;
    f.n_embd = kEmbd;
    f.n_ff = kFF;
    f.swiglu_limit = limit;
    f.down_off = fq::record_bytes(e.code_gu, 2 * kFF, kEmbd);
    std::vector<float> h(kFF), y(kEmbd);
    const float* xs[1] = {x};
    float* hs[1] = {h.data()};
    const float* hc[1] = {h.data()};
    float* ys[1] = {y.data()};
    cpu::fitq1_gu_rows(f, e.blob.data(), xs, 1, hs, 0, kFF);
    cpu::fitq1_down_rows(f, e.blob.data(), hc, 1, ys, 0, kEmbd);
    return y;
}

double rel(const float* a, const float* b, size_t n) {
    double e = 0, s = 0;
    for (size_t i = 0; i < n; ++i) {
        e += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
        s += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(e / s);
}

// `sizes[g]` entries of group g, each a different token; the destinations in reverse order
bool parity(const std::vector<Expert>& ex, const std::vector<int>& sizes, float limit, std::mt19937& rng) {
    const int ng = static_cast<int>(sizes.size());
    std::vector<int32_t> start{0};
    for (int n : sizes) start.push_back(start.back() + n);
    const int T = start.back();
    std::vector<int32_t> tok(T), dst(T);
    for (int i = 0; i < T; ++i) {
        tok[i] = (i * 7) % T;
        dst[i] = T - 1 - i;
    }
    std::vector<float> x(static_cast<size_t>(T) * kEmbd);
    std::normal_distribution<float> nd;
    for (float& v : x) v = nd(rng);

    std::vector<std::unique_ptr<Dev<uint8_t>>> blobs;
    std::vector<unsigned long long> ptr;
    for (const Expert& e : ex) {
        blobs.push_back(std::make_unique<Dev<uint8_t>>(e.blob));
        ptr.push_back(reinterpret_cast<unsigned long long>(blobs.back()->p));
    }
    Dev<unsigned long long> d_ptr(ptr);
    Dev<int32_t> d_start(start), d_ng(std::vector<int32_t>{ng}), d_dst(dst), d_tok(tok);
    Dev<float> d_x(x), d_y(static_cast<size_t>(T) * kEmbd);
    Dev<uint8_t> scratch(basalt::kernels::fitq1_expert_scratch_bytes(T, kEmbd, kFF));
    basalt::kernels::fitq1_expert_grouped(kEmbd, kFF, limit, d_ptr.p, d_start.p, d_ng.p, d_dst.p, d_tok.p, ng, T, d_x.p,
                                          scratch.p, d_y.p, nullptr, 0);
    ck(cudaDeviceSynchronize(), "grouped");
    const std::vector<float> y = d_y.host();
    double worst = 0;
    for (int g = 0; g < ng; ++g)
        for (int e = start[g]; e < start[g + 1]; ++e) {
            const std::vector<float> ref = reference(ex[g], x.data() + static_cast<size_t>(tok[e]) * kEmbd, limit);
            worst = std::max(worst, rel(y.data() + static_cast<size_t>(dst[e]) * kEmbd, ref.data(), kEmbd));
        }

    // the one-expert entry over FP16 rows: group 0's blob, every token
    std::vector<uint16_t> x16(x.size());
    std::vector<float> xr(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const __half h = __float2half(x[i]);
        std::memcpy(&x16[i], &h, 2);
        xr[i] = __half2float(h);
    }
    Dev<uint16_t> d_x16(x16);
    Dev<float> gu(static_cast<size_t>(T) * 2 * kFF), out(static_cast<size_t>(T) * kEmbd);
    Dev<uint8_t> act(static_cast<size_t>(T) * (kEmbd + 8)), h(static_cast<size_t>(T) * (kFF + 8));
    const void* one = blobs[0]->p;
    basalt::kernels::fitq1_expert_rows(&one, &T, 1, kEmbd, kFF, limit, d_x16.p, gu.p, act.p, h.p, out.p, nullptr);
    ck(cudaDeviceSynchronize(), "rows");
    const std::vector<float> yr = out.host(), gur = gu.host();
    size_t gu_bad = 0;   // the gate and up rows themselves: the same bits
    for (int t = 0; t < T; ++t) {
        cpu::NativeFmt f;
        const float* xs[1] = {xr.data() + static_cast<size_t>(t) * kEmbd};
        std::vector<int8_t> a(kEmbd);
        std::vector<float> ref(2 * kFF);
        fq::Record r;
        const uint8_t* p = ex[0].blob.data();
        fq::read_record(p, r);
        const auto act = cpu::fitq1_prep(xs[0], kEmbd, r.rot_in, reinterpret_cast<const uint32_t*>(p + r.in_signs), a.data());
        const cpu::Fitq1Matrix m{r.code, r.rows, r.cols, r.rot_out, r.unit, reinterpret_cast<const uint16_t*>(p + r.s_row),
                                 reinterpret_cast<const uint32_t*>(p + r.out_signs),
                                 reinterpret_cast<const uint32_t*>(p + r.data)};
        float* out1[1] = {ref.data()};
        cpu::fitq1_rows(m, &act, 1, out1, 0, 2 * kFF);
        gu_bad += std::memcmp(ref.data(), gur.data() + static_cast<size_t>(t) * 2 * kFF, ref.size() * 4) != 0;
    }
    double worst_r = 0;
    for (int t = 0; t < T; ++t) {
        const std::vector<float> ref = reference(ex[0], xr.data() + static_cast<size_t>(t) * kEmbd, limit);
        worst_r = std::max(worst_r, rel(yr.data() + static_cast<size_t>(t) * kEmbd, ref.data(), kEmbd));
    }
    // the SwiGLU's exponential differs by an ulp between the two, which can move an int8 activation by one step
    const bool ok = gu_bad == 0 && worst < 5e-3 && worst_r < 5e-3;
    std::printf("[%s] %d groups, %3d entries, limit %g, codes", ok ? "PASS" : "FAIL", ng, T, limit);
    for (const Expert& e : ex) std::printf(" %s/%s", kName[e.code_gu], kName[e.code_d]);
    std::printf(": grouped %.1e, fp16 rows %.1e, gate/up rows differing %zu\n", worst, worst_r, gu_bad);
    return ok;
}

void bench(int code, int ng, int per_group, std::mt19937& rng) {
    std::vector<std::unique_ptr<Dev<uint8_t>>> blobs;
    std::vector<unsigned long long> ptr;
    for (int g = 0; g < ng; ++g) {
        blobs.push_back(std::make_unique<Dev<uint8_t>>(make_expert(code, code, rng).blob));
        ptr.push_back(reinterpret_cast<unsigned long long>(blobs.back()->p));
    }
    const int T = ng * per_group;
    std::vector<int32_t> start{0}, tok(T), dst(T);
    for (int g = 0; g < ng; ++g) start.push_back(start.back() + per_group);
    for (int i = 0; i < T; ++i) tok[i] = dst[i] = i;
    Dev<unsigned long long> d_ptr(ptr);
    Dev<int32_t> d_start(start), d_ng(std::vector<int32_t>{ng}), d_dst(dst), d_tok(tok);
    Dev<float> d_x(std::vector<float>(static_cast<size_t>(T) * kEmbd, 0.5f)), d_y(static_cast<size_t>(T) * kEmbd);
    Dev<uint8_t> scratch(basalt::kernels::fitq1_expert_scratch_bytes(T, kEmbd, kFF));
    auto run = [&] {
        basalt::kernels::fitq1_expert_grouped(kEmbd, kFF, 0.f, d_ptr.p, d_start.p, d_ng.p, d_dst.p, d_tok.p, ng, T,
                                              d_x.p, scratch.p, d_y.p, nullptr, 0);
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
    std::printf("[BENCH-GPU] FITQ1 experts %-4s %3d groups x %3d entries  %9.1f us\n", kName[code], ng, per_group, us);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    std::mt19937 rng(5);
    bool ok = true;
    for (int code = 0; code < fq::kCodes; ++code) ok &= parity({make_expert(code, code, rng)}, {3}, 0.f, rng);
    std::vector<Expert> mix{make_expert(fq::kT6, fq::kT5, rng), make_expert(fq::kT3, fq::kT4, rng),
                            make_expert(fq::kT3P5, fq::kT3P5, rng)};
    ok &= parity(mix, {1, 1, 1}, 0.f, rng);
    ok &= parity(mix, {8, 9, 40}, 0.f, rng);
    ok &= parity(mix, {2, 0, 3}, 7.f, rng);
    for (const int code : {static_cast<int>(fq::kT3P5), static_cast<int>(fq::kT5), static_cast<int>(fq::kT6)}) {
        bench(code, 8, 1, rng);       // a decode step: a token's 8 experts
        bench(code, 64, 8, rng);      // a prompt chunk's share
        bench(code, 1, 64, rng);      // one busy expert
    }
    return ok ? 0 : 1;
}
