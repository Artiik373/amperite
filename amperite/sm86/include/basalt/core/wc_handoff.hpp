// amperite/sm86/include/basalt/core/wc_handoff.hpp - C1: lock-free cross-GPU / CPU handoff via write-combined mapped host memory.
//
// Allocates pinned, write-combined, device-mapped host memory (cudaHostAllocWriteCombined | cudaHostAllocMapped |
// cudaHostAllocPortable) for payload + sequence flags. Producers write coalesced 128-byte bursts and signal via
// cuStreamWriteValue32 (or in-graph fenced store fallback); consumers wait via cuStreamWaitValue32 (or in-graph spin
// kernel) without host sync or cudaMemcpy, staying CUDA-graph compatible on no-P2P consumer PCIe boards.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::core {

class WcHandoffChannel {
public:
    WcHandoffChannel() = default;
    ~WcHandoffChannel();
    WcHandoffChannel(const WcHandoffChannel&) = delete;
    WcHandoffChannel& operator=(const WcHandoffChannel&) = delete;

    bool alloc(size_t payload_bytes, int num_flags = 4);
    void release();
    bool valid() const { return host_base_ != nullptr; }

    void* host_payload() const { return host_base_; }
    void* dev_payload() const { return dev_base_; }
    volatile uint32_t* host_flag(int idx) const { return host_flags_ + idx; }
    uint32_t* dev_flag(int idx) const { return dev_flags_ + idx; }

    // Coalesced 128-byte warp store from device buffer into write-combined mapped host memory + fenced signal.
    void publish_from_device(const void* d_src, size_t bytes, int flag_idx, uint32_t seq, void* stream) const;
    // Wait on stream until flag[flag_idx] >= seq (cuStreamWaitValue32 when supported, else in-graph spin kernel).
    void wait_on_stream(int flag_idx, uint32_t seq, void* stream) const;
    // Signal flag[flag_idx] = seq from stream (cuStreamWriteValue32 when supported, else 1-thread fenced store).
    void signal_on_stream(int flag_idx, uint32_t seq, void* stream) const;

    // Host-side helpers for CPU expert workers.
    void host_wait_flag(int flag_idx, uint32_t seq) const;
    void host_signal_flag(int flag_idx, uint32_t seq) const;

private:
    uint8_t* host_base_ = nullptr;
    uint8_t* dev_base_ = nullptr;
    volatile uint32_t* host_flags_ = nullptr;
    uint32_t* dev_flags_ = nullptr;
    size_t payload_bytes_ = 0;
    int num_flags_ = 0;
};

}  // namespace basalt::core
