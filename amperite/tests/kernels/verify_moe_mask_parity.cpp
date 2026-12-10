// amperite/tests/kernels/verify_moe_mask_parity.cpp - A2: GPU parity + unique-expert reduction check.
#include "basalt/kernels/verify_moe_mask.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <set>
#include <vector>

int main() {
    constexpr int T = 8;
    constexpr int K = 10;
    const float tau = 0.12f;
    // Cumulative probs: r0=1.0, r1=0.8, r2=0.4, r3=0.16, r4=0.048 (<0.12 -> cut from row 4 onward!)
    const std::vector<float> h_probs = {1.0f, 0.8f, 0.5f, 0.4f, 0.3f, 0.5f, 0.5f, 0.5f};
    std::vector<int32_t> h_ids(T * K);
    for (int r = 0; r < T; ++r)
        for (int k = 0; k < K; ++k) h_ids[r * K + k] = r * 20 + k;

    float* d_probs = nullptr;
    int32_t* d_ids = nullptr;
    int32_t* d_active = nullptr;
    if (cudaMalloc(&d_probs, T * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ids, T * K * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_active, sizeof(int32_t)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        return 1;
    }
    cudaMemcpy(d_probs, h_probs.data(), T * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), T * K * sizeof(int32_t), cudaMemcpyHostToDevice);

    basalt::kernels::verify_moe_mask_routes(d_probs, T, K, tau, d_ids, d_active, nullptr);
    cudaDeviceSynchronize();

    int32_t h_active = 0;
    std::vector<int32_t> h_out(T * K);
    cudaMemcpy(&h_active, d_active, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.data(), d_ids, T * K * sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_probs);
    cudaFree(d_ids);
    cudaFree(d_active);

    if (h_active != 4) {
        std::fprintf(stderr, "expected active=4, got %d\n", h_active);
        return 1;
    }
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < K; ++k)
            if (h_out[r * K + k] != h_ids[r * K + k]) { std::fprintf(stderr, "active row %d altered\n", r); return 1; }
    for (int r = 4; r < T; ++r)
        for (int k = 0; k < K; ++k)
            if (h_out[r * K + k] != h_ids[3 * K + k]) { std::fprintf(stderr, "cut row %d not masked\n", r); return 1; }

    std::set<int32_t> uniq(h_out.begin(), h_out.end());
    std::printf("verify_moe_mask_parity: PASS active=%d/%d unique_experts=%zu (was %d)\n",
                h_active, T, uniq.size(), T * K);
    return 0;
}
