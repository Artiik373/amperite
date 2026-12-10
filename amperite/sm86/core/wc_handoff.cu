// amperite/sm86/core/wc_handoff.cu - C1: write-combined mapped host memory handoff with cuStreamWaitValue32/WriteValue32.
#include "basalt/core/wc_handoff.hpp"

#include <atomic>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thread>

namespace basalt::core {
namespace {

using WriteValFn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
using WaitValFn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);

WriteValFn get_write_val_fn() {
    static const WriteValFn fn = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &p, 11070, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (WriteValFn) nullptr;
        }
        return reinterpret_cast<WriteValFn>(p);
    }();
    return fn;
}

WaitValFn get_wait_val_fn() {
    static const WaitValFn fn = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &p, 11070, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (WaitValFn) nullptr;
        }
        return reinterpret_cast<WaitValFn>(p);
    }();
    return fn;
}

// Coalesced 128-byte-per-warp burst copy into write-combined host memory (16-byte uint4 stores per lane,
// 32 lanes x 16 B = 512 B per iteration -> full PCIe write-combining bursts).
__global__ void wc_burst_copy_and_signal_kernel(const uint4* __restrict__ src,
                                                uint4* __restrict__ dst_wc,
                                                size_t n_u4,
                                                volatile uint32_t* flag,
                                                uint32_t seq) {
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_u4; i += stride) {
        dst_wc[i] = src[i];
    }
    if (flag != nullptr && gridDim.x == 1) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            *flag = seq;
        }
    }
}

__global__ void signal_flag_kernel(volatile uint32_t* flag, uint32_t seq) {
    __threadfence_system();
    *flag = seq;
}

__global__ void spin_wait_flag_kernel(volatile uint32_t* flag, uint32_t seq) {
    while (*flag < seq) {
        // spin until producer writes seq
    }
    __threadfence_system();
}

}  // namespace

WcHandoffChannel::~WcHandoffChannel() { release(); }

bool WcHandoffChannel::alloc(size_t payload_bytes, int num_flags) {
    release();
    const size_t aligned_payload = (payload_bytes + 127u) & ~size_t(127u);
    const size_t flags_bytes = ((size_t) num_flags * sizeof(uint32_t) + 127u) & ~size_t(127u);
    void* h_payload = nullptr;
    void* h_flags = nullptr;
    const unsigned wc_flags = cudaHostAllocWriteCombined | cudaHostAllocMapped | cudaHostAllocPortable;
    const unsigned flag_alloc = cudaHostAllocMapped | cudaHostAllocPortable;
    if (cudaHostAlloc(&h_payload, aligned_payload, wc_flags) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (cudaHostAlloc(&h_flags, flags_bytes, flag_alloc) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h_payload);
        return false;
    }
    std::memset(h_flags, 0, flags_bytes);
    void* d_payload = nullptr;
    void* d_flags = nullptr;
    if (cudaHostGetDevicePointer(&d_payload, h_payload, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_flags, h_flags, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h_flags);
        cudaFreeHost(h_payload);
        return false;
    }
    host_base_ = static_cast<uint8_t*>(h_payload);
    dev_base_ = static_cast<uint8_t*>(d_payload);
    host_flags_ = static_cast<volatile uint32_t*>(h_flags);
    dev_flags_ = static_cast<uint32_t*>(d_flags);
    payload_bytes_ = aligned_payload;
    num_flags_ = num_flags;
    return true;
}

void WcHandoffChannel::release() {
    if (host_flags_ != nullptr) { cudaFreeHost(const_cast<uint32_t*>(host_flags_)); host_flags_ = nullptr; dev_flags_ = nullptr; }
    if (host_base_ != nullptr) { cudaFreeHost(host_base_); host_base_ = nullptr; dev_base_ = nullptr; }
    payload_bytes_ = 0;
    num_flags_ = 0;
}

void WcHandoffChannel::publish_from_device(const void* d_src, size_t bytes, int flag_idx, uint32_t seq, void* stream) const {
    if (!valid() || bytes > payload_bytes_) return;
    const size_t n_u4 = (bytes + 15u) >> 4;
    cudaStream_t cs = (cudaStream_t) stream;
    if (n_u4 <= 1024) {
        // Single-CTA path fuses the coalesced WC burst copy and fenced flag write into 1 launch
        wc_burst_copy_and_signal_kernel<<<1, 256, 0, cs>>>(
            static_cast<const uint4*>(d_src), reinterpret_cast<uint4*>(dev_base_), n_u4,
            flag_idx >= 0 ? dev_flags_ + flag_idx : nullptr, seq);
    } else {
        const unsigned blocks = (unsigned) ((n_u4 + 255) / 256);
        wc_burst_copy_and_signal_kernel<<<blocks > 64u ? 64u : blocks, 256, 0, cs>>>(
            static_cast<const uint4*>(d_src), reinterpret_cast<uint4*>(dev_base_), n_u4, nullptr, 0);
        if (flag_idx >= 0) signal_on_stream(flag_idx, seq, stream);
    }
}

void WcHandoffChannel::signal_on_stream(int flag_idx, uint32_t seq, void* stream) const {
    if (!valid() || flag_idx < 0 || flag_idx >= num_flags_) return;
    if (WriteValFn fn = get_write_val_fn()) {
        if (fn((CUstream) stream, (CUdeviceptr) (dev_flags_ + flag_idx), seq, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS) {
            return;
        }
    }
    signal_flag_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(dev_flags_ + flag_idx, seq);
}

void WcHandoffChannel::wait_on_stream(int flag_idx, uint32_t seq, void* stream) const {
    if (!valid() || flag_idx < 0 || flag_idx >= num_flags_) return;
    if (WaitValFn fn = get_wait_val_fn()) {
        if (fn((CUstream) stream, (CUdeviceptr) (dev_flags_ + flag_idx), seq, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS) {
            return;
        }
    }
    spin_wait_flag_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(dev_flags_ + flag_idx, seq);
}

void WcHandoffChannel::host_wait_flag(int flag_idx, uint32_t seq) const {
    if (!valid() || flag_idx < 0 || flag_idx >= num_flags_) return;
    const auto* p = reinterpret_cast<const std::atomic<uint32_t>*>(const_cast<uint32_t*>(host_flags_ + flag_idx));
    uint32_t spins = 0;
    while (p->load(std::memory_order_acquire) < seq) {
        if ((++spins & 4095u) == 0) std::this_thread::yield();
    }
}

void WcHandoffChannel::host_signal_flag(int flag_idx, uint32_t seq) const {
    if (!valid() || flag_idx < 0 || flag_idx >= num_flags_) return;
    auto* p = reinterpret_cast<std::atomic<uint32_t>*>(const_cast<uint32_t*>(host_flags_ + flag_idx));
    p->store(seq, std::memory_order_release);
}

}  // namespace basalt::core
