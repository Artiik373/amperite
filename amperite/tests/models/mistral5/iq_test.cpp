// Parity for Mistral 5's native-IQ expert and dense paths:
//   * every unique (up_type, down_type) pair in a native-IQ pack: CPU native expert, GPU native_expert_grouped and a
//     double float reference over ggml's dequantized rows;
//   * native dense projection types through iq_mmvq (decode) and MMQ (prompt, including strided output);
//   * experts_weight_bf16 and bf16_linear_strided against host/contiguous references.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {
namespace K = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace mmq = basalt::prefill::mmq;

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

std::vector<uint8_t> dense_random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    auto block_values = [](int ty) {
        return ty == 8 ? 32 : ty == 42 ? 64 : 256;
    };
    const size_t rb = K::iq_row_bytes(t, n);
    const size_t bs = K::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : w) v = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 29) {
            const uint8_t nib = (uint8_t) (((byte(rng) & 1) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else if (t == 14) {
            const uint16_t h = (uint16_t) (((byte(rng) & 1) << 15) | ((2 + byte(rng) % 4) << 10) | (byte(rng) & 1023));
            std::memcpy(&w[o + 208], &h, 2);
        } else {
            const uint16_t h = (uint16_t) (((byte(rng) & 1) << 15) | ((2 + byte(rng) % 4) << 10) | (byte(rng) & 1023));
            std::memcpy(&w[o], &h, 2);
        }
    }
    return w;
}

double rms_rel(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e9;
        const double d = (double) got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

int check_dense_paths(cudaStream_t s) {
    int failures = 0;
    const int types[] = {16, 17, 18, 19, 21, 22, 29, 8, 14};
    const int64_t cols = 3072;
    const int rows = 128;
    const int t_dec = 5, t_prompt = 33;
    std::mt19937 rng(20261225);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int ty : types) {
        const auto* tr = ggml_get_type_traits((ggml_type) ty);
        if (!tr || !tr->to_float || !K::iq_supported(ty)) {
            std::printf("dense type %d: no reference/kernel\n", ty);
            ++failures;
            continue;
        }
        const std::vector<uint8_t> w = dense_random_rows(ty, rows, cols, rng);
        std::vector<float> wf((size_t) rows * cols);
        const size_t rb = K::iq_row_bytes(ty, cols);
        for (int r = 0; r < rows; ++r) tr->to_float(w.data() + (size_t) r * rb, wf.data() + (size_t) r * cols, cols);

        std::vector<float> x((size_t) t_prompt * cols);
        for (float& v : x) v = nd(rng);
        std::vector<double> ref_dec((size_t) t_dec * rows), ref_prompt((size_t) t_prompt * rows);
        for (int t = 0; t < t_prompt; ++t)
            for (int r = 0; r < rows; ++r) {
                double sum = 0.0;
                for (int64_t i = 0; i < cols; ++i) sum += (double) wf[(size_t) r * cols + (size_t) i] * x[(size_t) t * cols + (size_t) i];
                ref_prompt[(size_t) t * rows + r] = sum;
                if (t < t_dec) ref_dec[(size_t) t * rows + r] = sum;
            }

        uint8_t* dw = nullptr;
        float* dx = nullptr;
        uint8_t* dxq = nullptr;
        float* dy = nullptr;
        if (cudaMalloc(&dw, w.size()) != cudaSuccess || cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMalloc(&dx, x.size() * 4) != cudaSuccess || cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::printf("dense type %d: allocation failed\n", ty);
            ++failures;
            return failures;
        }
        // Decode path: q8_1 activation + iq_mmvq (the engine's multi-column decode dispatch).
        const size_t q8_col = (size_t) (cols / 32) * 36;
        cudaMalloc(&dxq, (size_t) t_dec * q8_col);
        cudaMalloc(&dy, (size_t) t_dec * rows * 4);
        K::quantize_q8_1_rows(dx, t_dec, cols, dxq, s, false);
        if (ty == 14)
            K::native_mmvq(ty, dw, dxq, dy, (int) cols, rows, t_dec, s);
        else
            K::iq_mmvq(ty, dw, dxq, dy, (int) cols, rows, t_dec, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            std::printf("dense type %d: decode launch failed\n", ty);
            ++failures;
        } else {
            std::vector<float> got((size_t) t_dec * rows);
            cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
            const double e = rms_rel(got, ref_dec);
            const bool ok = e < 2e-2;
            std::printf("dense decode type %2d: rms %.2e %s\n", ty, e, ok ? "ok" : "FAIL");
            failures += !ok;
            if (ty != 14) {   // the decode-once Split kernels must be bitwise the old per-column dot
                K::iq_set_old_kernels(true);
                cudaMemset(dy, 0, (size_t) t_dec * rows * 4);
                K::iq_mmvq(ty, dw, dxq, dy, (int) cols, rows, t_dec, s);
                cudaStreamSynchronize(s);
                std::vector<float> oldv((size_t) t_dec * rows);
                cudaMemcpy(oldv.data(), dy, oldv.size() * 4, cudaMemcpyDeviceToHost);
                K::iq_set_old_kernels(false);
                const bool bits = std::memcmp(got.data(), oldv.data(), got.size() * 4) == 0;
                if (!bits) {
                    std::printf("dense decode type %2d: old kernels differ\n", ty);
                    ++failures;
                }
                for (int nc : {1, 2, 4}) {
                    cudaMemset(dy, 0, (size_t) t_dec * rows * 4);
                    K::iq_mmvq(ty, dw, dxq, dy, (int) cols, rows, nc, s);
                    cudaStreamSynchronize(s);
                    std::vector<float> col((size_t) nc * rows);
                    cudaMemcpy(col.data(), dy, col.size() * 4, cudaMemcpyDeviceToHost);
                    if (std::memcmp(col.data(), got.data(), col.size() * 4) != 0) {
                        std::printf("dense decode type %2d: ncols=%d differs from %d\n", ty, nc, t_dec);
                        ++failures;
                    }
                }
            }
        }
        cudaFree(dxq);
        cudaFree(dy);

        // Prompt path: MMQ product, including the strided row layout a joined projection part writes into.
        if (!mmq::built() || !mmq::supported(ty) || !mmq::fits(ty, rows)) {
            std::printf("dense type %2d: MMQ does not fit %d rows\n", ty, rows);
            ++failures;
        } else {
            const size_t xqbytes = mmq::q8_bytes(t_prompt, cols);
            uint8_t* mxq = nullptr;
            int32_t *bounds = nullptr, *ident = nullptr;
            float *my = nullptr, *my_str = nullptr;
            const int ld = rows + 9, off = 3;
            cudaMalloc(&mxq, xqbytes);
            cudaMalloc(&bounds, 2 * sizeof(int32_t));
            cudaMalloc(&ident, (size_t) t_prompt * sizeof(int32_t));
            cudaMalloc(&my, (size_t) t_prompt * rows * 4);
            cudaMalloc(&my_str, (size_t) t_prompt * ld * 4);
            const int32_t bhost[2] = {0, t_prompt};
            std::vector<float> sentinel((size_t) t_prompt * ld, 123.25f);
            cudaMemcpy(bounds, bhost, sizeof(bhost), cudaMemcpyHostToDevice);
            mmq::iota(ident, t_prompt, s);
            mmq::quantize(dx, nullptr, mxq, ty, cols, cols, t_prompt, s);
            mmq::load(ty, rows, false);
            mmq::Context ctx;
            mmq::Product p;
            p.w = w.empty() ? nullptr : dw;
            p.type = ty;
            p.w_rows = rows;
            p.w_cols = cols;
            p.expert_bytes = mmq::matrix_bytes(ty, rows, cols);
            p.n = 1;
            p.xq = mxq;
            p.bounds = bounds;
            p.ids = ident;
            p.total_rows = t_prompt;
            p.max_rows = t_prompt;
            p.opt_rows = t_prompt;
            p.dst = my;
            p.ld_dst = rows;
            ctx.run(p, s);
            cudaMemcpy(my_str, sentinel.data(), sentinel.size() * 4, cudaMemcpyHostToDevice);
            p.dst = my_str + off;
            p.ld_dst = ld;
            ctx.run(p, s);
            if (cudaStreamSynchronize(s) != cudaSuccess) {
                std::printf("dense type %d: prompt launch failed\n", ty);
                ++failures;
            } else {
                std::vector<float> got((size_t) t_prompt * rows), gs((size_t) t_prompt * ld);
                cudaMemcpy(got.data(), my, got.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(gs.data(), my_str, gs.size() * 4, cudaMemcpyDeviceToHost);
                const double e = rms_rel(got, ref_prompt);
                bool stride_ok = true;
                for (int t = 0; t < t_prompt && stride_ok; ++t) {
                    for (int r = 0; r < rows; ++r)
                        if (std::memcmp(&gs[(size_t) t * ld + off + r], &got[(size_t) t * rows + r], 4) != 0) {
                            stride_ok = false;
                            break;
                        }
                    for (int r = 0; r < off; ++r)
                        stride_ok = stride_ok && gs[(size_t) t * ld + r] == 123.25f;
                    for (int r = off + rows; r < ld; ++r)
                        stride_ok = stride_ok && gs[(size_t) t * ld + r] == 123.25f;
                }
                const bool ok = e < 2e-2 && stride_ok;
                std::printf("dense prompt type %2d: rms %.2e strided %s %s\n", ty, e, stride_ok ? "ok" : "FAIL",
                            ok ? "ok" : "FAIL");
                failures += !ok;
            }
            cudaFree(mxq);
            cudaFree(bounds);
            cudaFree(ident);
            cudaFree(my);
            cudaFree(my_str);
        }
        cudaFree(dw);
        cudaFree(dx);
    }
    // BF16 strided linear: with a row stride and column offset, every guarded cell stays untouched.
    {
        const int T = 17, Kd = 3072, N = 128, ld = N + 11, off = 5;
        std::vector<uint16_t> wb((size_t) N * Kd);
        std::uniform_real_distribution<float> u(-0.02f, 0.02f);
        for (auto& v : wb) {
            const float f = u(rng);
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            v = (uint16_t) (bits >> 16);
        }
        std::vector<float> x((size_t) T * Kd);
        for (auto& v : x) v = nd(rng);
        uint16_t* dwb = nullptr;
        float *dxp = nullptr, *dy0 = nullptr, *dys = nullptr;
        cudaMalloc(&dwb, wb.size() * 2);
        cudaMalloc(&dxp, x.size() * 4);
        cudaMalloc(&dy0, (size_t) T * N * 4);
        cudaMalloc(&dys, (size_t) T * ld * 4);
        cudaMemcpy(dwb, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dxp, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        const std::vector<float> sentinel((size_t) T * ld, -77.5f);
        cudaMemcpy(dys, sentinel.data(), sentinel.size() * 4, cudaMemcpyHostToDevice);
        basalt::models::mistral5::bf16_linear(dxp, dwb, dy0, T, Kd, N, false, s);
        basalt::models::mistral5::bf16_linear_strided(dxp, dwb, dys + off, T, Kd, N, ld, false, s);
        cudaStreamSynchronize(s);
        std::vector<float> y0((size_t) T * N), ys((size_t) T * ld);
        cudaMemcpy(y0.data(), dy0, y0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ys.data(), dys, ys.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int t = 0; t < T && ok; ++t) {
            for (int r = 0; r < N; ++r)
                if (std::memcmp(&ys[(size_t) t * ld + off + r], &y0[(size_t) t * N + r], 4) != 0) {
                    ok = false;
                    break;
                }
            for (int r = 0; r < off; ++r) ok = ok && ys[(size_t) t * ld + r] == -77.5f;
            for (int r = off + N; r < ld; ++r) ok = ok && ys[(size_t) t * ld + r] == -77.5f;
        }
        std::printf("bf16_linear_strided: %s\n", ok ? "ok" : "FAIL");
        failures += !ok;
        cudaFree(dwb);
        cudaFree(dxp);
        cudaFree(dy0);
        cudaFree(dys);
    }
    return failures;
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
    {
        constexpr int np = 7, entries = 4, latent = 8;
        std::vector<float> y((size_t) entries * latent), w(np, 0.f);
        std::vector<int32_t> pairs = {5, 1, 6, 2};
        std::vector<uint16_t> ref((size_t) np * latent, 0), got(ref.size(), 0);
        for (int e = 0; e < entries; ++e) {
            const float we = 0.125f * (float) (e + 1);
            w[(size_t) pairs[(size_t) e]] = we;
            for (int i = 0; i < latent; ++i) {
                const float v = 0.75f * (float) (e - 1) + 0.125f * (float) i;
                y[(size_t) e * latent + i] = v;
                ref[(size_t) pairs[(size_t) e] * latent + i] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(bf16r(v * we)));
            }
        }
        float* dy = nullptr;
        float* dw = nullptr;
        int32_t* dp = nullptr;
        uint16_t* dout = nullptr;
        cudaMalloc(&dy, y.size() * sizeof(float));
        cudaMalloc(&dw, w.size() * sizeof(float));
        cudaMalloc(&dp, pairs.size() * sizeof(int32_t));
        cudaMalloc(&dout, ref.size() * sizeof(uint16_t));
        cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pairs.data(), pairs.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(dout, 0, ref.size() * sizeof(uint16_t));
        basalt::models::mistral5::ExpertDims ed;
        ed.latent = latent;
        ed.ffn = 8;
        ed.top_k = 1;
        ed.n_expert = 1;
        basalt::models::mistral5::experts_weight_bf16_scatter(ed, dy, dw, dp, dout, entries, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), dout, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        const bool eq = got == ref;
        std::printf("experts_weight_bf16_scatter: %s\n", eq ? "bitwise ok" : "FAIL");
        failures += !eq;
        cudaFree(dy);
        cudaFree(dw);
        cudaFree(dp);
        cudaFree(dout);
    }
    return failures;
}

template <typename Fn>
double time_us(Fn&& fn, cudaStream_t s, int iters = 20) {
    for (int i = 0; i < 3; ++i) fn();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int rounds = iters >= 10 ? 5 : 3;
    double best = 1e30;
    for (int r = 0; r < rounds; ++r) {
        cudaEventRecord(a, s);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms * 1000.0 / iters);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}

double time_batch(const std::function<void()>& fn, cudaStream_t s, int iters, double& best) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    const double us = ms * 1000.0 / iters;
    best = std::min(best, us);
    return us;
}

void bench_dense(cudaStream_t s) {
    K::iq_set_mmvq_mma(true);
    const long mma0 = K::iq_mmvq_mma_launches();
    struct Shape { int ty, rows, cols; const char* tag; };
    const Shape shapes[] = {
        {16, 3072, 3072, "gdp_wq"}, {17, 3072, 3072, "gdp_wq"}, {18, 9216, 3072, "gdp_wk"},
        {21, 4608, 3072, "gdp_wv"}, {21, 1536, 3072, "gdp_wog"}, {21, 3072, 1536, "gdp_wo"},
        {21, 4096, 3072, "sh_w1"}, {18, 3072, 4096, "sh_w2"}, {16, 4096, 3072, "sh_w1"},
        {21, 262144, 3072, "head"}, {8, 4096, 3072, "att_wq_q8"}, {8, 3072, 4096, "att_wo_q8"},
        {8, 12288, 3072, "dense_w1_q8"}, {8, 3072, 12288, "dense_w2_q8"},
        {19, 3072, 3072, "gdp_wq"}, {22, 9216, 3072, "gdp_wk"}, {29, 3072, 3072, "gdp_wq"},
        {29, 9216, 3072, "gdp_wk"},
    };
    std::mt19937 rng(1234);
    for (const Shape& sh : shapes) {
        const int ty = sh.ty, rows = sh.rows, cols = sh.cols;
        if (!K::iq_supported(ty)) continue;
        const std::vector<uint8_t> w = dense_random_rows(ty, rows, cols, rng);
        std::vector<float> x((size_t) 2 * cols, 0.25f);
        void *dw = nullptr, *dxq = nullptr;
        float *dx = nullptr, *dy = nullptr;
        cudaMalloc(&dw, w.size());
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) 2 * (cols / 32) * 36);
        cudaMalloc(&dy, (size_t) 2 * rows * 4);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        K::quantize_q8_1_rows(dx, 2, cols, dxq, s, false);
        for (int nc : {1, 2}) {
            const double us = time_us([&] { K::iq_mmvq(ty, dw, dxq, dy, cols, rows, nc, s); }, s, 20);
            std::printf("bench dense-dec ty=%2d %-11s N=%d K=%d->%d %8.2f us %6.1f GB/s\n", ty, sh.tag, nc, cols, rows, us,
                        w.size() / (us * 1e-6) / 1e9);
        }
        for (int nt : {9, 19}) {
            uint8_t* mxq = nullptr;
            float* my = nullptr;
            std::vector<float> xm((size_t) nt * cols, 0.25f);
            cudaMalloc(&mxq, (size_t) nt * (cols / 32) * 36);
            cudaMalloc(&my, (size_t) nt * rows * 4);
            float* dxm = nullptr;
            cudaMalloc(&dxm, xm.size() * 4);
            cudaMemcpy(dxm, xm.data(), xm.size() * 4, cudaMemcpyHostToDevice);
            K::quantize_q8_1_rows(dxm, nt, cols, mxq, s, false);
            const double usm = time_us([&] { K::iq_mmvq(ty, dw, mxq, my, cols, rows, nt, s); }, s, 10);
            std::printf("bench dense-dec-multi ty=%2d %-11s N=%d K=%d->%d %8.2f us %6.1f GB/s\n", ty, sh.tag, nt, cols,
                        rows, usm, w.size() / (usm * 1e-6) / 1e9);
            cudaFree(dxm); cudaFree(mxq); cudaFree(my);
        }

        // Prompt MMQ at 19 and 149 rows.
        for (int nt : {19, 149}) {
            if (ty == 8 || !mmq::built() || !mmq::supported(ty) || !mmq::fits(ty, rows)) continue;
            const size_t xqb = mmq::q8_bytes(nt, cols);
            void* mxq = nullptr;
            int32_t *bounds = nullptr, *ident = nullptr;
            float* my = nullptr;
            cudaMalloc(&mxq, xqb);
            cudaMalloc(&bounds, 2 * sizeof(int32_t));
            cudaMalloc(&ident, (size_t) nt * sizeof(int32_t));
            cudaMalloc(&my, (size_t) nt * rows * 4);
            std::vector<float> xp((size_t) nt * cols, 0.125f);
            float* dxp = nullptr;
            cudaMalloc(&dxp, xp.size() * 4);
            cudaMemcpy(dxp, xp.data(), xp.size() * 4, cudaMemcpyHostToDevice);
            const int32_t bh[2] = {0, nt};
            cudaMemcpy(bounds, bh, sizeof(bh), cudaMemcpyHostToDevice);
            mmq::iota(ident, nt, s);
            mmq::load(ty, rows, false);
            mmq::Context ctx;
            mmq::Product p;
            p.w = dw; p.type = ty; p.w_rows = rows; p.w_cols = cols;
            p.expert_bytes = mmq::matrix_bytes(ty, rows, cols);
            p.n = 1; p.xq = mxq; p.bounds = bounds; p.ids = ident;
            p.total_rows = nt; p.max_rows = nt; p.opt_rows = nt;
            p.dst = my; p.ld_dst = rows;
            const double usq = time_us([&] { mmq::quantize(dxp, nullptr, mxq, ty, cols, cols, nt, s); }, s, 10);
            const double usm = time_us([&] { ctx.run(p, s); }, s, 10);
            std::printf("bench dense-prm ty=%2d %-11s N=%3d K=%d->%d q %7.2f us mmq %8.2f us %6.1f GB/s\n", ty, sh.tag,
                        nt, cols, rows, usq, usm, w.size() / (usm * 1e-6) / 1e9);
            cudaFree(dxp); cudaFree(mxq); cudaFree(bounds); cudaFree(ident); cudaFree(my);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy);
    }
    std::printf("bench dense-dec mma launches: %ld\n", K::iq_mmvq_mma_launches() - mma0);
    K::iq_set_mmvq_mma(false);
}

int check_fused_scratch() {
    int failures = 0;
    const int pairs[2][2] = {{16, 16}, {39, 39}};
    const int64_t cap = 64;
    for (const auto& p : pairs) {
        K::NativeExpertLayout L = K::native_expert_layout(p[0], p[1], kH, kFF);
        K::native_expert_gateless(L, 16.f);
        const size_t full = K::native_expert_scratch_bytes(L, cap);
        const bool iq = p[0] != 39;
        const bool prev = iq ? K::native_grouped_set_iq_sub8(true) : K::native_grouped_set_relu2_fused(true);
        const size_t fused = K::native_expert_fused_scratch_bytes(L, cap);
        if (!(fused < full)) {
            std::printf("fused scratch (%d/%d): %zu is not below the full %zu\n", p[0], p[1], fused, full);
            ++failures;
        }
        if (iq) K::native_grouped_set_iq_sub8(false);
        else K::native_grouped_set_relu2_fused(false);
        const size_t fallback = K::native_expert_fused_scratch_bytes(L, cap);
        if (fallback != full) {
            std::printf("fused scratch (%d/%d): a disabled fused kernel needs %zu, got %zu\n", p[0], p[1], full, fallback);
            ++failures;
        }
        if (iq) K::native_grouped_set_iq_sub8(prev);
        else K::native_grouped_set_relu2_fused(prev);
        K::NativeExpertLayout L0 = L;
        L0.relu2_cap = 0.0f;
        if (K::native_expert_fused_scratch_bytes(L0, cap) != K::native_expert_scratch_bytes(L0, cap)) {
            std::printf("fused scratch (%d/%d): a plain layout needs the full scratch\n", p[0], p[1]);
            ++failures;
        }
    }
    return failures;
}

int bench_experts(cudaStream_t s) {
    int failures = 0;
    struct Pair { int up, dn; };
    const Pair pairs[] = {{16, 16}, {17, 16}, {17, 29}, {18, 16}, {18, 29}, {22, 17}, {29, 19}, {39, 39}};
    const int G = 24, Tmax = 32;
    std::mt19937 rng(99);
    for (const Pair& pr : pairs) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(pr.up, pr.dn, kH, kFF, f, err)) continue;
        if (!K::native_expert_supported(pr.up, pr.dn, kH, kFF)) continue;
        K::NativeExpertLayout L = K::native_expert_layout(pr.up, pr.dn, kH, kFF);
        K::native_expert_gateless(L, 16.f);
        std::vector<uint8_t> blob;
        {
            const std::vector<uint8_t> up = dense_random_rows(pr.up, (int) kFF, kH, rng);
            const std::vector<uint8_t> dn = dense_random_rows(pr.dn, (int) kH, kFF, rng);
            blob.resize(up.size() + dn.size());
            std::memcpy(blob.data(), up.data(), up.size());
            std::memcpy(blob.data() + up.size(), dn.data(), dn.size());
        }
        if (blob.size() != L.bytes) {
            std::printf("bench experts (%d/%d): blob %zu layout %zu SKIP\n", pr.up, pr.dn, blob.size(), L.bytes);
            continue;
        }
        std::vector<uint8_t> big((size_t) G * blob.size());
        for (int g = 0; g < G; ++g) std::memcpy(big.data() + (size_t) g * blob.size(), blob.data(), blob.size());
        std::vector<float> x((size_t) Tmax * kH, 0.25f);
        uint8_t *dbig = nullptr, *dxq = nullptr, *dscr = nullptr;
        float *dx = nullptr, *dout = nullptr;
        unsigned long long* dptr = nullptr;
        int32_t *dstart = nullptr, *dng = nullptr, *ddst = nullptr, *dtok = nullptr;
        const int NE = G * Tmax;
        cudaMalloc(&dbig, big.size());
        cudaMemcpy(dbig, big.data(), big.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dx, x.size() * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dxq, (size_t) Tmax * (kH / 32) * 36);
        cudaMalloc(&dscr, K::native_expert_scratch_bytes(L, NE));
        cudaMalloc(&dout, (size_t) NE * kH * 4);
        cudaMalloc(&dptr, (size_t) G * 8);
        cudaMalloc(&dstart, (size_t) (G + 1) * 4);
        cudaMalloc(&dng, 4);
        cudaMalloc(&ddst, (size_t) NE * 4);
        cudaMalloc(&dtok, (size_t) NE * 4);
        std::vector<unsigned long long> ptr(G);
        std::vector<int32_t> gs(G + 1);
        for (int g = 0; g < G; ++g) ptr[g] = (unsigned long long) (dbig + (size_t) g * blob.size());
        cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice);
        const int32_t ng = G;
        cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice);
        K::quantize_q8_1_rows(dx, Tmax, kH, dxq, s, false);
        std::vector<float> ref_T[33];
        for (int T : {1, 2, 4, 8, 16, 32}) {
            std::vector<int32_t> dst(NE), tok(NE);
            for (int g = 0; g <= G; ++g) gs[(size_t) g] = g * T;
            for (int g = 0; g < G; ++g)
                for (int t = 0; t < T; ++t) {
                    dst[(size_t) g * T + t] = g * T + t;
                    tok[(size_t) g * T + t] = t;
                }
            cudaMemcpy(dstart, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
            auto run_once = [&] {
                K::native_expert_grouped(L, dptr, dstart, dng, ddst, dtok, G, G * T, dxq, dscr, dout, s, 0);
            };
            K::native_expert_set_mode(-1, 0);
            K::native_grouped_set_iq_sub8(true);
            cudaMemsetAsync(dout, 0xff, (size_t) NE * kH * 4, s);
            run_once();
            cudaStreamSynchronize(s);
            std::vector<float> got((size_t) NE * kH);
            cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
            K::native_grouped_set_iq_sub8(false);
            cudaMemsetAsync(dout, 0xff, (size_t) NE * kH * 4, s);
            run_once();
            cudaStreamSynchronize(s);
            std::vector<float> ref((size_t) NE * kH);
            cudaMemcpy(ref.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost);
            size_t ndiff = 0;
            for (size_t i = 0; i < got.size(); ++i)
                if (std::memcmp(&got[i], &ref[i], 4) != 0) ++ndiff;
            ref_T[T] = got;
            double best_new = 1e30, best_old = 1e30;
            for (int r = 0; r < 8; ++r) {
                K::native_grouped_set_iq_sub8(true);
                time_batch(run_once, s, 5, best_new);
                K::native_grouped_set_iq_sub8(false);
                time_batch(run_once, s, 5, best_old);
            }
            K::native_grouped_set_iq_sub8(true);
            std::printf("bench experts (%2d/%2d) G=%d T=%d blob=%zu: sub8 %8.2f us %6.1f GB/s | base %8.2f us %6.1f GB/s | %.2fx %s\n",
                        pr.up, pr.dn, G, T, blob.size(), best_new,
                        (double) G * blob.size() / (best_new * 1e-6) / 1e9, best_old,
                        (double) G * blob.size() / (best_old * 1e-6) / 1e9, best_old / best_new,
                        ndiff ? "DIFF" : "bitwise");
        }
        for (int T : {2, 4, 8, 16, 32}) {
            size_t wdiff = 0;
            for (int g = 0; g < G; ++g)
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < kH; ++r)
                        if (std::memcmp(&ref_T[T][((size_t) g * T + t) * kH + r], &ref_T[1][(size_t) g * kH + r], 4) != 0)
                            ++wdiff;
            if (wdiff) {
                std::printf("FAIL experts (%d/%d): window T=%d differs from T=1 in %zu values\n", pr.up, pr.dn, T, wdiff);
                ++failures;
            }
        }
        cudaFree(dbig); cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout);
        cudaFree(dptr); cudaFree(dstart); cudaFree(dng); cudaFree(ddst); cudaFree(dtok);
    }
    {
        constexpr int entries = 128, np = 4096, latent = 768;
        std::vector<float> y((size_t) entries * latent, 0.25f), w(np, 1.0f);
        std::vector<int32_t> pairs(entries);
        for (int e = 0; e < entries; ++e) pairs[(size_t) e] = (e * 31) % np;
        float* dy = nullptr;
        float* dw = nullptr;
        int32_t* dp = nullptr;
        uint16_t* dout = nullptr;
        cudaMalloc(&dy, y.size() * 4);
        cudaMalloc(&dw, w.size() * 4);
        cudaMalloc(&dp, pairs.size() * 4);
        cudaMalloc(&dout, (size_t) np * latent * 2);
        cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pairs.data(), pairs.size() * 4, cudaMemcpyHostToDevice);
        basalt::models::mistral5::ExpertDims ed;
        ed.latent = latent;
        ed.ffn = 4096;
        const double us = time_us(
            [&] { basalt::models::mistral5::experts_weight_bf16_scatter(ed, dy, dw, dp, dout, entries, s); }, s, 20);
        std::printf("bench experts_weight_bf16_scatter %d rows x %d: %8.2f us %6.1f GB/s\n", entries, latent, us,
                    (double) entries * latent * 6.0 / (us * 1e-6) / 1e9);
        cudaFree(dy);
        cudaFree(dw);
        cudaFree(dp);
        cudaFree(dout);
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
    failures += check_dense_paths(s);
    failures += check_fused_scratch();
    bench_dense(s);
    failures += bench_experts(s);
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
