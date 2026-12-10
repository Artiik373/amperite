// amperite/tests/core/offload_overlays_test.cpp - GPU+CPU parity & microbench for C1 (wc_handoff), C2 (miss_burst_budget),
// C3 (uva_embedding), and C4 (page_cache_prewarm).
#include "basalt/core/wc_handoff.hpp"
#include "basalt/core/miss_burst_budget.hpp"
#include "basalt/core/uva_embedding.hpp"
#include "basalt/core/page_cache_prewarm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

bool test_c1_wc_handoff() {
    basalt::core::WcHandoffChannel ch;
    constexpr size_t kBytes = 4096;   // 1024 fp32 activations (typical 1-token hop)
    if (!ch.alloc(kBytes, 4)) { std::fprintf(stderr, "C1 alloc failed\n"); return false; }

    std::vector<float> h_src(kBytes / 4);
    for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = (float) i * 0.25f - 10.0f;
    float* d_src = nullptr;
    cudaMalloc(&d_src, kBytes);
    cudaMemcpy(d_src, h_src.data(), kBytes, cudaMemcpyHostToDevice);

    cudaStream_t s_prod = nullptr, s_cons = nullptr;
    cudaStreamCreate(&s_prod);
    cudaStreamCreate(&s_cons);

    // Test GPU -> WC host -> host ack -> GPU stream wait (CUDA-graph-capturable round-trip)
    std::thread worker([&] {
        ch.host_wait_flag(0, 1);
        ch.host_signal_flag(1, 1);
    });
    const auto t0 = std::chrono::steady_clock::now();
    ch.publish_from_device(d_src, kBytes, 0, 1, s_prod);
    ch.wait_on_stream(1, 1, s_cons);
    cudaStreamSynchronize(s_cons);
    const auto t1 = std::chrono::steady_clock::now();
    worker.join();

    // Verify payload bytes in write-combined host memory
    bool ok = true;
    const float* got = static_cast<const float*>(ch.host_payload());
    for (size_t i = 0; i < h_src.size(); ++i) {
        if (got[i] != h_src[i]) { ok = false; break; }
    }

    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    cudaStreamDestroy(s_prod);
    cudaStreamDestroy(s_cons);
    cudaFree(d_src);
    std::printf("C1 wc_handoff (4KB GPU->CPU->GPU): %s rtt=%.1f us\n", ok ? "PASS" : "FAIL", us);
    return ok;
}

bool test_c2_miss_burst() {
    basalt::core::MissBurstBudget b(8, 24, 64);
    b.observe(10.0f);   // cold start -> burst
    if (!b.in_burst() || b.decode_cap() != 24) { std::fprintf(stderr, "C2 cold burst failed\n"); return false; }
    // Steady low misses -> exits burst
    for (int i = 0; i < 60; ++i) b.observe(2.0f);
    if (b.in_burst() || b.decode_cap() != 8) { std::fprintf(stderr, "C2 steady settle failed\n"); return false; }
    // Topic shift spike -> re-enters burst
    for (int i = 0; i < 4; ++i) b.observe(12.0f);
    if (!b.in_burst() || b.decode_cap() != 24 || b.prefill_cap() != 64) {
        std::fprintf(stderr, "C2 topic-shift burst failed\n");
        return false;
    }
    std::printf("C2 miss_burst_budget: PASS fast=%.2f slow=%.2f cap=%zu\n", b.fast_ema(), b.slow_ema(), b.decode_cap());
    return true;
}

bool test_c3_uva_embedding() {
    constexpr int64_t V = 4096, D = 2560;
    constexpr int T = 4;
    basalt::core::UvaEmbeddingTable tbl;
    if (!tbl.alloc(V, D, basalt::core::UvaEmbedDtype::BF16)) { std::fprintf(stderr, "C3 alloc failed\n"); return false; }

    auto* h_tbl = static_cast<uint16_t*>(tbl.host_data());
    for (int64_t r = 0; r < V; ++r) {
        for (int64_t c = 0; c < D; ++c) {
            const float val = (float) ((r % 37) - 18) * 0.1f + (float) (c % 13) * 0.01f;
            __nv_bfloat16 b = __float2bfloat16(val);
            h_tbl[r * D + c] = *reinterpret_cast<const uint16_t*>(&b);
        }
    }

    const int32_t h_toks[T] = {0, 17, 1023, 4095};
    int32_t* d_toks = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMalloc(&d_out, (size_t) T * D * sizeof(float));
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);

    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    tbl.gather_f32(d_toks, T, d_out, nullptr);
    cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i = 0; i < 50; ++i) tbl.gather_f32(d_toks, T, d_out, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);

    std::vector<float> got((size_t) T * D);
    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_toks); cudaFree(d_out);

    bool ok = true;
    for (int t = 0; t < T && ok; ++t) {
        for (int64_t c = 0; c < D; ++c) {
            const uint16_t bits = h_tbl[(size_t) h_toks[t] * D + c];
            const float exp = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
            if (got[(size_t) t * D + c] != exp) { ok = false; break; }
        }
    }
    std::printf("C3 uva_embedding (T=%d D=%lld, 0 MiB VRAM): %s time=%.1f us\n",
                T, (long long) D, ok ? "PASS" : "FAIL", (ms / 50.0f) * 1000.0f);
    return ok;
}

bool test_c4_prewarm() {
    std::vector<uint8_t> buf(8u << 20, 0x5A);
    basalt::core::PageCachePrewarmer pw;
    pw.start(buf.data(), buf.size(), 4096);
    while (!pw.done()) std::this_thread::yield();
    const bool ok = pw.touched_bytes() == buf.size();
    std::printf("C4 page_cache_prewarm (8 MiB): %s touched=%zu\n", ok ? "PASS" : "FAIL", pw.touched_bytes());
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_c1_wc_handoff();
    ok &= test_c2_miss_burst();
    ok &= test_c3_uva_embedding();
    ok &= test_c4_prewarm();
    return ok ? 0 : 1;
}
