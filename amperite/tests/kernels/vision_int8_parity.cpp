// The vision tower on int8 linear weights with row scales against the same weights as bf16, on the CPU and the CUDA
// encoder.  With power-of-two scales both hold the same values, so each encoder gives the same bits; the two encoders
// agree within their product precision.  The files: vision_int8_mmproj.py.
//   vision_int8_parity DIR
#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: vision_int8_parity DIR\n");
        return 2;
    }
    const vision::Size canvas{128, 96};
    std::vector<float> patches(static_cast<size_t>(canvas.w / 16) * (canvas.h / 16) * 768);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (float& v : patches) v = u(rng);

    std::vector<float> cpu[2], gpu[2];
    const char* const files[2] = {"/int8.gguf", "/bf16.gguf"};
    std::string err;
    for (int i = 0; i < 2; ++i) {
        vision::Mmproj mp;
        if (!mp.open(core::FileRange(std::string(argv[1]) + files[i]), err)) { std::printf("[FAIL] %s\n", err.c_str()); return 1; }
        vision::CpuEncoder ce;
        if (!ce.init(mp, 0, false, false, err) || !ce.encode(patches, canvas, cpu[i])) {
            std::printf("[FAIL] cpu encoder: %s\n", err.c_str());
            return 1;
        }
        vision::CudaEncoder ge;
        if (!ge.init(mp, 16, err) || !ge.encode(patches, canvas, gpu[i])) {
            std::printf("[FAIL] cuda encoder: %s %s\n", err.c_str(), ge.last_error().c_str());
            return 1;
        }
    }
    int bad = 0;
    auto same = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b) {
        const bool ok = !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        std::printf("[%s] %s: int8 rows and bf16 give the same bits (%zu values)\n", ok ? "PASS" : "FAIL", what, a.size());
        bad += !ok;
    };
    same("cpu", cpu[0], cpu[1]);
    same("cuda", gpu[0], gpu[1]);
    double e = 0, s = 0;
    for (size_t i = 0; i < cpu[0].size() && i < gpu[0].size(); ++i) {
        e += static_cast<double>(cpu[0][i] - gpu[0][i]) * (cpu[0][i] - gpu[0][i]);
        s += static_cast<double>(cpu[0][i]) * cpu[0][i];
    }
    const double rel = std::sqrt(e / s);
    const bool ok = rel < 0.02;
    std::printf("[%s] cpu against cuda: relative error %.2e\n", ok ? "PASS" : "FAIL", rel);
    bad += !ok;
    return bad != 0;
}
