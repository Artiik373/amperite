// Converted FITQ1 experts through the engine's native expert path against the Python reference decode: the pack's
// experts.layout parses, and gate_up / SwiGLU / down agree with the file of (types, blob, x, h, y) records.
//   fitq1_expert_check EXPERTS.bin     (EXPERTS.bin.layout beside it)
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: fitq1_expert_check EXPERTS.bin\n");
        return 2;
    }
    std::ifstream lf(std::string(argv[1]) + ".layout", std::ios::binary);
    const std::string layout((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
    std::string err;
    if (!cpu::expert_layout_load_text(layout, 40, 256, err, 2048, 512)) {
        std::printf("[FAIL] layout: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] layout: %llu bytes, widest blob %llu\n", static_cast<unsigned long long>(cpu::expert_layout().total),
                static_cast<unsigned long long>(cpu::expert_layout().max_blob));
    std::ifstream in(argv[1], std::ios::binary);
    int bad = 0, n = 0;
    for (;;) {
        char head[64];
        if (!in.read(head, 64)) break;
        int gu = 0, d = 0;
        unsigned long long bytes = 0;
        if (std::sscanf(head, "%d %d %llu", &gu, &d, &bytes) != 3) return 2;
        std::vector<uint8_t> blob(bytes);
        std::vector<float> x(2048), h_ref(512), y_ref(2048), h(512), y(2048);
        in.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(bytes));
        in.read(reinterpret_cast<char*>(x.data()), 2048 * 4);
        in.read(reinterpret_cast<char*>(h_ref.data()), 512 * 4);
        in.read(reinterpret_cast<char*>(y_ref.data()), 2048 * 4);
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gu, d, 2048, 512, f, err) || f.bytes != bytes) {
            std::printf("[FAIL] expert %d: %s (%zu B)\n", n, err.c_str(), f.bytes);
            return 1;
        }
        const void* act[1] = {x.data()};
        const void* hq[1] = {h.data()};
        float* ff[1] = {h.data()};
        float* out[1] = {y.data()};
        cpu::native_gu_rows(f, blob.data(), act, 1, ff, 0, 200);   // uneven parts, as the pool splits rows
        cpu::native_gu_rows(f, blob.data(), act, 1, ff, 200, 512);
        cpu::native_down_rows(f, blob.data(), hq, 1, out, 0, 1000);
        cpu::native_down_rows(f, blob.data(), hq, 1, out, 1000, 2048);
        auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
            double e = 0, s = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                e += (a[i] - b[i]) * static_cast<double>(a[i] - b[i]);
                s += b[i] * static_cast<double>(b[i]);
            }
            return std::sqrt(e / s);
        };
        const double eh = rel(h, h_ref), ey = rel(y, y_ref);
        const bool ok = eh < 1e-5 && ey < 1e-5;
        bad += !ok;
        std::printf("[%s] expert %d types %d/%d: gate_up rel %.2e, down rel %.2e\n", ok ? "PASS" : "FAIL", n, gu, d, eh, ey);
        ++n;
    }
    return bad != 0 || n == 0;
}
