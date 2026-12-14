// FITQ 1.0 CPU kernels: the tile decode against the specification's test vectors (section 6.8, CC BY 4.0, Copyright
// 2026 Morrowmake), the activation rotation against a matrix product, AVX2 and VNNI rows against the scalar rows bit for
// bit, and a microbenchmark of one Qwen4 expert.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/fitq1_cpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace fq = basalt::kernels::fitq1;
namespace cpu = basalt::kernels::cpu;

namespace {

const char* kName[fq::kCodes] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};

int check_vectors() {
    const uint32_t sum[fq::kCodes] = {32953, 31815, 33981, 5395, 7444, 29464, 29236};
    const uint32_t chk[fq::kCodes] = {0x0043D88E, 0x003F11F1, 0x0040FF36, 0x000A6906, 0x000E8E63, 0x00395CEA, 0x0038D490};
    int bad = 0;
    for (int code = 0; code < fq::kCodes; ++code) {
        std::vector<uint32_t> w(static_cast<size_t>(fq::tile_words(code)));
        uint32_t x = 0x12345678u;
        for (uint32_t& v : w) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            v = x;
        }
        uint8_t q[256];
        fq::decode_tile(w.data(), code, q);
        uint32_t s = 0, c = 0;
        for (int p = 0; p < 256; ++p) {
            s += q[p];
            c += static_cast<uint32_t>(p + 1) * q[p];
        }
        const bool ok = s == sum[code] && c == chk[code];
        bad += !ok;
        std::printf("[%s] spec vector %s\n", ok ? "PASS" : "FAIL", kName[code]);
    }
    return bad;
}

int check_prep() {
    constexpr int n = 512, block = 256;
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    std::vector<float> x(n), y(n);
    std::vector<uint32_t> signs(n / 32);
    for (float& v : x) v = nd(rng);
    for (uint32_t& v : signs) v = rng();
    float amax = 0.f;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < block; ++j) {
            const int k = i / block * block + j;
            const double xs = (signs[static_cast<size_t>(k / 32)] >> (k % 32)) & 1u ? -x[k] : x[k];
            int bits = (i % block) & j, parity = 0;
            for (; bits; bits >>= 1) parity ^= bits & 1;
            s += parity ? -xs : xs;
        }
        y[i] = static_cast<float>(s / std::sqrt(static_cast<double>(block)));
        amax = std::max(amax, std::fabs(y[i]));
    }
    std::vector<int8_t> a(n);
    const cpu::Fitq1Act act = cpu::fitq1_prep(x.data(), n, block, signs.data(), a.data());
    int off = 0;
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) {
        off += std::abs(a[i] - static_cast<int>(std::nearbyintf(y[i] * (127.f / amax)))) > 1;
        sum += a[i];
    }
    const bool ok = off == 0 && sum == act.sum && std::fabs(act.scale * 127.f - amax) <= 1e-5f * amax;
    std::printf("[%s] activation rotation\n", ok ? "PASS" : "FAIL");
    return !ok;
}

struct Case {
    cpu::Fitq1Matrix m;
    std::vector<uint16_t> s_row;
    std::vector<uint32_t> signs, streams;
    std::vector<std::vector<int8_t>> a;
    cpu::Fitq1Act acts[8];

    Case(int code, int rows, int cols, int rot_out, int nt, std::mt19937& rng)
        : s_row(static_cast<size_t>(rows)), signs(static_cast<size_t>((rows + 31) / 32)),
          streams(static_cast<size_t>(rows / 16) * (cols / 16) * fq::tile_words(code)) {
        for (uint16_t& v : s_row) v = static_cast<uint16_t>(0x3000 + (rng() & 0x3FF));
        for (uint32_t& v : signs) v = rng();
        for (uint32_t& v : streams) v = rng();
        std::normal_distribution<float> nd;
        for (int t = 0; t < nt; ++t) {
            std::vector<float> x(static_cast<size_t>(cols));
            for (float& v : x) v = nd(rng);
            a.emplace_back(static_cast<size_t>(cols));
            acts[t] = cpu::fitq1_prep(x.data(), cols, 1, nullptr, a.back().data());
        }
        m = {code, rows, cols, rot_out, 0.02f, s_row.data(), signs.data(), streams.data()};
    }
};

using Rows = void (*)(const cpu::Fitq1Matrix&, const cpu::Fitq1Act*, int, float* const*, int, int);

std::vector<float> run(Rows f, const Case& c, int nt, int step) {
    std::vector<float> y(static_cast<size_t>(nt) * c.m.rows);
    float* out[8];
    for (int t = 0; t < nt; ++t) out[t] = y.data() + static_cast<size_t>(t) * c.m.rows;
    for (int r = 0; r < c.m.rows; r += step) f(c.m, c.acts, nt, out, r, std::min(r + step, c.m.rows));
    return y;
}

int check_rows() {
    int bad = 0;
    std::mt19937 rng(2);
    for (int code = 0; code < fq::kCodes; ++code) {
        bool ok = true;
        for (const int nt : {1, 3, 8}) {
            const Case c(code, 384, 512, 128, nt, rng);
            const std::vector<float> ref = run(cpu::fitq1_rows_scalar, c, nt, c.m.rows);
            auto same = [&](const std::vector<float>& y) {
                return std::memcmp(y.data(), ref.data(), ref.size() * sizeof(float)) == 0;
            };
            if (cpu::cpu_avx2_ok()) ok = ok && same(run(cpu::fitq1_rows_avx2, c, nt, 128));
            if (cpu::cpu_avxvnni_ok()) ok = ok && same(run(cpu::fitq1_rows_avx2_vnni, c, nt, c.m.rows));
            ok = ok && same(run(cpu::fitq1_rows, c, nt, 256));
        }
        bad += !ok;
        std::printf("[%s] rows %s against scalar\n", ok ? "PASS" : "FAIL", kName[code]);
    }
    return bad;
}

// One Qwen4 expert (gate_up 1024 x 2048, down 2048 x 512) on one thread.
void bench() {
    std::mt19937 rng(3);
    for (int code = 0; code < fq::kCodes; ++code) {
        for (const int nt : {1, 4}) {
            const Case gu(code, 1024, 2048, 128, nt, rng), down(code, 2048, 512, 128, nt, rng);
            run(cpu::fitq1_rows, gu, nt, 128);
            constexpr int kIters = 10;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                run(cpu::fitq1_rows, gu, nt, 128);
                run(cpu::fitq1_rows, down, nt, 128);
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
            const double mb = (gu.streams.size() + down.streams.size()) * 4 / 1e6;
            std::printf("[BENCH-CPU] FITQ1 %-4s 2048x512 T%d  %.1f us/expert (%.2f GB/s 1-thread)\n", kName[code], nt, us,
                        mb / us * 1e3);
        }
    }
}

}  // namespace

int main() {
    const int bad = check_vectors() + check_prep() + check_rows();
    bench();
    return bad != 0;
}
