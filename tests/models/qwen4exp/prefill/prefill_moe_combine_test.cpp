// prefill_moe_combine_test - the prompt path's routed + shared combine against a host reference, at each model width
// and its experts per token (2048 with 8, 2560 with 10), on random expert rows reached through a shuffled slot map.
// Exit 77 without a CUDA device.
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;
    for (const auto& [n, k] : {std::pair{2048, 8}, std::pair{2560, 10}}) {
        if (!basalt::kernels::ple_set_dims(n)) return 1;
        for (int T : {1, 3, 37}) {
            const int rows = T * k;
            std::vector<float> dm((size_t) rows * n), w((size_t) rows), shared((size_t) T * n), sg(T);
            for (auto* v : {&dm, &w, &shared, &sg})
                for (float& x : *v) x = nd(rng);
            std::vector<int32_t> slot(rows);
            std::iota(slot.begin(), slot.end(), 0);
            std::shuffle(slot.begin(), slot.end(), rng);
            float *d_dm, *d_w, *d_sh, *d_sg, *d_bo;
            int32_t* d_slot;
            cudaMalloc((void**) &d_dm, dm.size() * 4);
            cudaMalloc((void**) &d_w, w.size() * 4);
            cudaMalloc((void**) &d_sh, shared.size() * 4);
            cudaMalloc((void**) &d_sg, sg.size() * 4);
            cudaMalloc((void**) &d_bo, shared.size() * 4);
            cudaMalloc((void**) &d_slot, slot.size() * 4);
            cudaMemcpy(d_dm, dm.data(), dm.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_sh, shared.data(), shared.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_sg, sg.data(), sg.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_slot, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice);
            basalt::prefill::moe_combine(d_dm, d_slot, d_w, d_sh, d_sg, d_bo, T, k, nullptr);
            std::vector<float> got(shared.size());
            const cudaError_t e = cudaMemcpy(got.data(), d_bo, got.size() * 4, cudaMemcpyDeviceToHost);
            double max_err = 0.0;
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < n; ++d) {
                    double s = 0.0;
                    for (int j = 0; j < k; ++j) s += (double) w[(size_t) t * k + j] * dm[(size_t) slot[(size_t) t * k + j] * n + d];
                    const double want = s + shared[(size_t) t * n + d] / (1.0 + std::exp(-(double) sg[t]));
                    max_err = std::max(max_err, std::fabs(want - got[(size_t) t * n + d]));
                }
            const bool ok = e == cudaSuccess && max_err <= 1e-4;
            std::printf("moe_combine n=%d k=%d T=%d: max abs err %.3g %s\n", n, k, T, max_err, ok ? "ok" : "FAIL");
            bad += !ok;
            for (void* p : {(void*) d_dm, (void*) d_w, (void*) d_sh, (void*) d_sg, (void*) d_bo, (void*) d_slot}) cudaFree(p);
        }
    }
    std::printf("%s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
