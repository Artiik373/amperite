// basalt/models/mistral5/cpu_experts.hpp - multi-threaded AVX2+FMA CPU runner for Mistral 5's non-gated planar MXFP4 experts.
//
// Evaluates a batch of (expert blob, up to kExpertGroupRows pairs) jobs directly from host RAM with exact bf16 rounding
// points matching ref::expert_one, while the GPU runs resident VRAM experts and the shared expert in parallel.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <memory>

namespace basalt::models::mistral5 {

struct CpuExpertJob {
    const uint8_t* blob = nullptr;
    int n = 0;                                 ///< number of (token, slot) pairs, 1 .. kExpertGroupRows
    int32_t tok[kExpertGroupRows] = {};        ///< token index in [0, n_tokens)
    float weight[kExpertGroupRows] = {};       ///< router weight for each pair
};

/// Low-latency spin-wait hint for host polling loops.
void cpu_pause_hint();

class CpuExpertPool {
public:
    explicit CpuExpertPool(int n_threads = 0);
    ~CpuExpertPool();
    CpuExpertPool(const CpuExpertPool&) = delete;
    CpuExpertPool& operator=(const CpuExpertPool&) = delete;

    int threads() const;

    /// Start evaluating `n_jobs` jobs asynchronously on the pool.
    /// x_lat: [n_tokens][latent] fp32 (bf16-valued).
    /// out_accum: [n_tokens][latent] fp32; cleared to 0 by start() and receives the sum of weighted expert outputs for
    /// all jobs in this batch (each individual expert output is rounded to bf16 before summing, matching experts_forward).
    /// All input pointers and `jobs` must stay valid until wait() returns.
    void start(const ExpertDims& d, const CpuExpertJob* jobs, int n_jobs, const float* x_lat, int n_tokens, float* out_accum);

    /// Start evaluating `n_jobs` native-IQ jobs (GGUF raw slices, gateless squared-ReLU) asynchronously on the pool.
    void start_native(const kernels::cpu::NativeFmt& fmt, const CpuExpertJob* jobs, int n_jobs, const float* x_lat,
                      int n_tokens, float* out_accum);
    /// Wait for the in-flight batch (joining the drain on the calling thread too) and return once out_accum is ready.
    void wait();

    /// Synchronous convenience wrapper: start() + wait().
    void run(const ExpertDims& d, const CpuExpertJob* jobs, int n_jobs, const float* x_lat, int n_tokens, float* out_accum) {
        start(d, jobs, n_jobs, x_lat, n_tokens, out_accum);
        wait();
    }

    /// Parallel memcpy of `count` equal-sized blobs using the pool's worker threads (for async VRAM cache promotion).
    void copy_blobs(uint8_t* const* dsts, const uint8_t* const* srcs, int count, size_t bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

}  // namespace basalt::models::mistral5
