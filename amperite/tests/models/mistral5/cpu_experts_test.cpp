// Parity and microbench for the AVX2+FMA CPU planar MXFP4 expert engine against ref::expert_one.
#include "basalt/models/mistral5/cpu_experts.hpp"
#include "basalt/models/mistral5/cpu_experts_vnni.hpp"
#include "basalt/models/mistral5/reference.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::mistral5;

static bool check_parity(const char* label, const std::vector<float>& got, const std::vector<float>& want) {
    double ss = 0;
    for (float v : want) ss += (double) v * v;
    const double floor_ = 0.01 * std::sqrt(ss / want.size()) + 1e-30;
    double max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double a = std::fabs((double) got[i] - want[i]);
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, a / std::max((double) std::fabs(want[i]), floor_));
    }
    std::printf("%-44s max_abs %.3e  max_rel %.3e\n", label, max_abs, max_rel);
    // bf16 rounding of the intermediates can move a value by a step; allow for rounding-boundary flips.
    return max_rel <= 3e-2;
}

int main() {
    ExpertDims d;
    const size_t blob = expert_blob_bytes(d);
    const int n_exp = 10, T = 4;
    std::printf("cpu_experts_vnni: %s\n", cpu_experts_vnni_ok() ? "on" : "off");
    std::mt19937_64 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.1f, 0.6f);

    std::vector<uint8_t> blobs((size_t) n_exp * blob);
    for (auto& b : blobs) b = (uint8_t) (rng() & 0xFF);
    const size_t sc1 = (size_t) d.ffn * (d.latent / 2), sc1n = (size_t) d.ffn * (d.latent / 32);
    const size_t sc2 = sc1 + sc1n + (size_t) d.latent * (d.ffn / 2), sc2n = (size_t) d.latent * (d.ffn / 32);
    for (int e = 0; e < n_exp; ++e) {
        for (size_t i = 0; i < sc1n; ++i) blobs[e * blob + sc1 + i] = (uint8_t) (120 + rng() % 6);
        for (size_t i = 0; i < sc2n; ++i) blobs[e * blob + sc2 + i] = (uint8_t) (120 + rng() % 6);
    }

    CpuExpertPool pool;
    std::vector<float> x((size_t) T * d.latent);
    for (auto& v : x) v = bf16r(nd(rng));

    // 1. Parity for T in {1, 2, 4}.
    for (int nt : {1, 2, 4}) {
        std::vector<CpuExpertJob> jobs(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            jobs[e].blob = blobs.data() + (size_t) e * blob;
            jobs[e].n = nt;
            for (int t = 0; t < nt; ++t) {
                jobs[e].tok[t] = t;
                jobs[e].weight[t] = bf16r(ud(rng));
            }
        }
        std::vector<float> want((size_t) nt * d.latent, 0.f);
        for (int e = 0; e < n_exp; ++e) {
            for (int t = 0; t < nt; ++t) {
                std::vector<float> y;
                ref::expert_one(d, jobs[e].blob, x.data() + (size_t) t * d.latent, jobs[e].weight[t], y);
                for (int i = 0; i < d.latent; ++i) want[(size_t) t * d.latent + i] += y[i];
            }
        }
        std::vector<float> got((size_t) nt * d.latent, 0.f);
        pool.run(d, jobs.data(), n_exp, x.data(), nt, got.data());
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "cpu_experts (%dT, T=%d)", pool.threads(), nt);
        if (!check_parity(lbl, got, want)) return 1;
    }

    // 2. Microbench over 4 blobs (typical decode layer) and 24 blobs (~80 MB, exceeds L3).
    const int n_max = 24;
    std::vector<uint8_t> big((size_t) n_max * blob);
    std::vector<float> x_pos((size_t) T * d.latent, 1.0f);
    for (int e = 0; e < n_max; ++e) {
        uint8_t* bp = big.data() + (size_t) e * blob;
        for (int r = 0; r < d.ffn; ++r) {
            const uint8_t fill = (r % 9 < 2) ? 0x22 : 0xAA;
            std::memset(bp + (size_t) r * (d.latent / 2), fill, d.latent / 2);
            std::memset(bp + sc1 + (size_t) r * (d.latent / 32), 122, d.latent / 32);
        }
        std::memset(bp + sc1 + sc1n, 0x35, (size_t) d.latent * (d.ffn / 2));
        std::memset(bp + sc2, 122, sc2n);
    }

    std::vector<float> got((size_t) T * d.latent, 0.f);
    for (int nb : {4, 24}) {
        for (int nt : {1, 2, 4}) {
            std::vector<CpuExpertJob> jobs(nb);
            for (int e = 0; e < nb; ++e) {
                jobs[e].blob = big.data() + (size_t) e * blob;
                jobs[e].n = nt;
                for (int t = 0; t < nt; ++t) {
                    jobs[e].tok[t] = t;
                    jobs[e].weight[t] = 0.25f;
                }
            }
            const int iters = nb == 4 ? 40 : 12;
            const double bytes = (double) nb * blob;
            pool.run(d, jobs.data(), nb, x_pos.data(), nt, got.data());
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) pool.run(d, jobs.data(), nb, x_pos.data(), nt, got.data());
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            std::printf("bench %2dx T=%d (%dT): %8.2f us (%5.1f GB/s)\n", nb, nt, pool.threads(), us,
                        bytes / (us * 1e-6) / 1e9);
        }
    }
    std::printf("cpu_experts_test: PASS\n");
    return 0;
}
