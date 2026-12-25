// Parity for Mistral 5's native-IQ expert path and the two new Mistral 5 kernels:
//   * every unique (up_type, down_type) pair in a native-IQ pack: CPU native expert, GPU native_expert_grouped and a
//     double float reference over ggml's dequantized rows;
//   * fp32_to_bf16 and experts_weight_bf16 against host references.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {
namespace K = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

constexpr int64_t kH = 768, kFF = 4096;
constexpr int kTokens = 3;

double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += std::fabs((double) a[i] - b[i]);
        d += std::fabs((double) b[i]);
    }
    return n / (d + 1e-30);
}

float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

struct Layout {
    struct Layer {
        int gu, dn, up;
        uint64_t off, blob;
    };
    uint64_t experts_off = 0;
    std::map<int, Layer> layers;  // -1 = the non-numeric mtp0 line
};

bool read_layout(const std::string& path, Layout& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8] = {};
    in.read(magic, 8);
    if (std::memcmp(magic, "BASALTMF", 8) != 0) return false;
    uint32_t ver = 0, n = 0;
    in.read((char*) &ver, 4);
    in.read((char*) &n, 4);
    std::string text;
    for (uint32_t i = 0; i < n; ++i) {
        char ent[128];
        in.seekg(64 + (std::streamoff) i * 128);
        in.read(ent, 128);
        uint64_t off, size;
        std::memcpy(&off, ent + 64, 8);
        std::memcpy(&size, ent + 72, 8);
        if (std::strncmp(ent, "experts", 64) == 0) out.experts_off = off;
        if (std::strncmp(ent, "experts.layout", 64) == 0) {
            text.resize(size);
            in.seekg((std::streamoff) off);
            in.read(text.data(), (std::streamsize) size);
        }
    }
    if (out.experts_off == 0 || text.empty()) return false;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string label;
        long long gu = -1, dn = -1, up = -1;
        unsigned long long off = 0, blob = 0;
        if (!(ss >> label >> gu >> dn >> off >> blob)) continue;
        ss >> up;
        if (up < 0) up = gu;
        const int key = label == "mtp0" ? -1 : std::atoi(label.c_str());
        out.layers[key] = {int(gu), int(dn), int(up), off, blob};
    }
    return true;
}

bool read_blob(const std::string& path, const Layout& L, int layer, int e, std::vector<uint8_t>& blob) {
    auto it = L.layers.find(layer);
    if (it == L.layers.end()) return false;
    const Layout::Layer& ly = it->second;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    blob.resize((size_t) ly.blob);
    in.seekg((std::streamoff) (L.experts_off + ly.off + (uint64_t) e * ly.blob));
    in.read((char*) blob.data(), (std::streamsize) blob.size());
    return (size_t) in.gcount() == blob.size();
}

int check_pair(const std::string& path, const Layout& lay, int layer, const Layout::Layer& ly, cudaStream_t s) {
    const int gu = ly.gu, dn = ly.dn;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, dn, kH, kFF, f, err) || !K::native_expert_supported(gu, dn, kH, kFF)) {
        std::printf("layer %d (%d/%d): %s\n", layer, gu, dn, err.empty() ? "unsupported" : err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, 16.f);
    K::NativeExpertLayout L = K::native_expert_layout(gu, dn, kH, kFF);
    K::native_expert_gateless(L, 16.f);
    if (f.bytes != ly.blob || L.bytes != ly.blob) {
        std::printf("layer %d (%d/%d): layout %llu / cpu %zu / gpu %zu\n", layer, gu, dn,
                    (unsigned long long) ly.blob, f.bytes, L.bytes);
        return 1;
    }
    std::vector<uint8_t> blob;
    if (!read_blob(path, lay, layer, 0, blob)) {
        std::printf("layer %d: cannot read expert 0\n", layer);
        return 1;
    }
    const auto* tu = ggml_get_type_traits((ggml_type) gu);
    const auto* td = ggml_get_type_traits((ggml_type) dn);
    if (!tu || !tu->to_float || !td || !td->to_float) {
        std::printf("layer %d: no dequantizer for %d/%d\n", layer, gu, dn);
        return 1;
    }
    std::vector<float> U((size_t) kFF * kH), D((size_t) kH * kFF);
    for (int64_t r = 0; r < kFF; ++r) tu->to_float(blob.data() + (size_t) r * L.up_row, U.data() + (size_t) r * kH, kH);
    for (int64_t r = 0; r < kH; ++r) td->to_float(blob.data() + L.down_off + (size_t) r * L.d_row, D.data() + (size_t) r * kFF, kFF);

    std::mt19937 rng(19 + layer);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) kTokens * kH);
    for (auto& v : x) v = nd(rng);
    // float reference
    std::vector<float> ref((size_t) kTokens * kH);
    for (int t = 0; t < kTokens; ++t) {
        std::vector<double> h(kFF);
        for (int64_t r = 0; r < kFF; ++r) {
            double u = 0;
            for (int64_t i = 0; i < kH; ++i) u += (double) U[(size_t) r * kH + i] * x[(size_t) t * kH + i];
            const double v = std::max(16.0 * std::tanh(u / 16.0), 0.0);
            h[(size_t) r] = v * v;
        }
        for (int64_t r = 0; r < kH; ++r) {
            double o = 0;
            for (int64_t i = 0; i < kFF; ++i) o += (double) D[(size_t) r * kFF + i] * h[(size_t) i];
            ref[(size_t) t * kH + r] = (float) o;
        }
    }
    // CPU
    std::vector<float> got_c((size_t) kTokens * kH);
    {
        std::vector<std::vector<uint8_t>> act(kTokens, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(kTokens, std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<std::vector<float>> ff(kTokens, std::vector<float>(kFF));
        const void* ap[kTokens];
        float* fp[kTokens];
        const void* hp[kTokens];
        float* op[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            cpu::native_quant_act(f, x.data() + (size_t) t * kH, act[t].data());
            ap[t] = act[t].data();
            fp[t] = ff[t].data();
            op[t] = got_c.data() + (size_t) t * kH;
        }
        cpu::native_gu_rows(f, blob.data(), ap, kTokens, fp, 0, (int) kFF);
        for (int t = 0; t < kTokens; ++t) {
            cpu::native_quant_h(f, ff[t].data(), hq[t].data());
            hp[t] = hq[t].data();
        }
        cpu::native_down_rows(f, blob.data(), hp, kTokens, op, 0, (int) kH);
    }
    // GPU
    std::vector<float> got_g((size_t) kTokens * kH);
    {
        uint8_t *dblob = nullptr, *dxq = nullptr, *dscr = nullptr;
        float *dx = nullptr, *dout = nullptr;
        unsigned long long* dptr = nullptr;
        int32_t *dstart = nullptr, *dng = nullptr, *ddst = nullptr, *dtok = nullptr;
        auto ck = [](cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "cuda: %s\n", cudaGetErrorString(e)); std::exit(2); } };
        ck(cudaMalloc(&dblob, blob.size()));
        ck(cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice));
        ck(cudaMalloc(&dx, x.size() * sizeof(float)));
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMalloc(&dxq, (size_t) kTokens * (kH / 32) * 36));
        const size_t scr = K::native_expert_scratch_bytes(L, kTokens);
        ck(cudaMalloc(&dscr, std::max<size_t>(scr, 1)));
        ck(cudaMalloc(&dout, got_g.size() * sizeof(float)));
        ck(cudaMalloc(&dptr, sizeof(uint64_t)));
        const uint64_t p = (uint64_t) (uintptr_t) dblob;
        ck(cudaMemcpy(dptr, &p, sizeof(p), cudaMemcpyHostToDevice));
        const int32_t st[2] = {0, kTokens}, one = 1, dst[kTokens] = {0, 1, 2}, tok[kTokens] = {0, 1, 2};
        ck(cudaMalloc(&dstart, sizeof(st)));
        ck(cudaMalloc(&dng, sizeof(one)));
        ck(cudaMalloc(&ddst, sizeof(dst)));
        ck(cudaMalloc(&dtok, sizeof(tok)));
        ck(cudaMemcpy(dstart, st, sizeof(st), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dng, &one, sizeof(one), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(ddst, dst, sizeof(dst), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dtok, tok, sizeof(tok), cudaMemcpyHostToDevice));
        K::quantize_q8_1_rows(dx, kTokens, kH, dxq, s, false);
        K::native_expert_grouped(L, dptr, dstart, dng, ddst, dtok, 1, kTokens, dxq, dscr, dout, s, 0);
        ck(cudaStreamSynchronize(s));
        ck(cudaMemcpy(got_g.data(), dout, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (void* q : {(void*) dblob, (void*) dx, (void*) dxq, (void*) dscr, (void*) dout, (void*) dptr,
                        (void*) dstart, (void*) dng, (void*) ddst, (void*) dtok})
            cudaFree(q);
    }
    const double rc = rel(got_c, ref), rg = rel(got_g, ref), rcg = rel(got_c, got_g);
    const bool ok = std::isfinite(rc) && std::isfinite(rg) && std::isfinite(rcg) && rc < 3e-2 && rg < 3e-2 && rcg < 3e-2;
    std::printf("layer %d (%d/%d) cpu %.2e gpu %.2e cpu-gpu %.2e %s\n", layer, gu, dn, rc, rg, rcg, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

int check_m5_kernels(cudaStream_t s) {
    int failures = 0;
    {
        const int n = 4097;
        std::vector<float> x(n);
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.f, 3.f);
        for (int i = 0; i < n; ++i) {
            x[i] = nd(rng);
            if (i == 0) x[i] = 0.f;
            if (i == 1) x[i] = 1.f + 1.f / 256.f;  // tie to even
            if (i == 2) x[i] = 1.f + 3.f / 256.f;  // tie upward
        }
        float* dx = nullptr;
        uint16_t* dout = nullptr;
        cudaMalloc(&dx, (size_t) n * sizeof(float));
        cudaMalloc(&dout, (size_t) n * sizeof(uint16_t));
        cudaMemcpy(dx, x.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
        basalt::models::mistral5::fp32_to_bf16(dx, dout, n, s);
        cudaStreamSynchronize(s);
        std::vector<uint16_t> got(n);
        cudaMemcpy(got.data(), dout, (size_t) n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        size_t bad = 0;
        for (int i = 0; i < n; ++i) bad += got[(size_t) i] != __bfloat16_as_ushort(__float2bfloat16_rn(x[(size_t) i]));
        std::printf("fp32_to_bf16: %zu of %d differ\n", bad, n);
        failures += bad != 0;
        cudaFree(dx);
        cudaFree(dout);
    }
    {
        constexpr int np = 5, latent = 6;
        std::vector<float> y((size_t) np * latent), w(np), ref;
        std::vector<uint8_t> mask(np, 1);
        for (int p = 0; p < np; ++p) {
            w[(size_t) p] = 0.125f * (float) (p + 1);
            for (int i = 0; i < latent; ++i) y[(size_t) p * latent + i] = 0.5f * (float) (p - 2) + 0.25f * (float) i;
        }
        mask[2] = 0;
        ref = y;
        for (int p = 0; p < np; ++p)
            if (mask[(size_t) p])
                for (int i = 0; i < latent; ++i) ref[(size_t) p * latent + i] = bf16r(y[(size_t) p * latent + i] * w[(size_t) p]);
        float *dy = nullptr, *dw = nullptr;
        uint8_t* dm = nullptr;
        cudaMalloc(&dy, y.size() * sizeof(float));
        cudaMalloc(&dw, w.size() * sizeof(float));
        cudaMalloc(&dm, mask.size());
        cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dm, mask.data(), mask.size(), cudaMemcpyHostToDevice);
        basalt::models::mistral5::ExpertDims ed;
        ed.latent = latent;
        ed.ffn = 8;
        ed.top_k = 1;
        ed.n_expert = 1;
        basalt::models::mistral5::experts_weight_bf16(ed, dy, dw, dm, np, s);
        cudaStreamSynchronize(s);
        std::vector<float> got(y.size());
        cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const bool eq = std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
        std::printf("experts_weight_bf16: %s\n", eq ? "bitwise ok" : "FAIL");
        failures += !eq;
        cudaFree(dy);
        cudaFree(dw);
        cudaFree(dm);
    }
    return failures;
}
}  // namespace

int main(int argc, char** argv) {
    int failures = 0;
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) {
        std::printf("mistral5_iq_test: no CUDA device\n");
        return 77;
    }
    failures += check_m5_kernels(s);
    if (argc < 2) {
        std::printf("mistral5_iq_test: %d failures (no pack argument; pack parity skipped)\n", failures);
        return failures ? 1 : 0;
    }
    Layout lay;
    if (!read_layout(argv[1], lay)) {
        std::printf("mistral5_iq_test: cannot read %s layout\n", argv[1]);
        return 1;
    }
    std::map<std::pair<int, int>, std::pair<int, Layout::Layer>> uniq;
    for (const auto& [key, ly] : lay.layers) {
        if (key < 0) continue;
        uniq.emplace(std::make_pair(ly.gu, ly.dn), std::make_pair(key, ly));
    }
    for (const auto& [types, item] : uniq) failures += check_pair(argv[1], lay, item.first, item.second, s);
    cudaStreamDestroy(s);
    std::printf("mistral5_iq_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
