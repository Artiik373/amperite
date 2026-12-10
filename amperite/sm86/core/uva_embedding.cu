// amperite/sm86/core/uva_embedding.cu - C3: pinned host UVA token embedding table and coalesced gather kernel.
#include "basalt/core/uva_embedding.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::core {
namespace {

__global__ void uva_gather_f16_kernel(const uint16_t* __restrict__ table, int64_t n_vocab, int64_t n_embd,
                                      const int32_t* __restrict__ tokens, int T, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int64_t tok = tokens[t];
    if (tok < 0 || tok >= n_vocab) return;
    const uint16_t* src = table + (size_t) tok * (size_t) n_embd;
    float* dst = out + (size_t) t * (size_t) n_embd;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const __half h = *reinterpret_cast<const __half*>(src + i);
        dst[i] = __half2float(h);
    }
}

__global__ void uva_gather_bf16_kernel(const uint16_t* __restrict__ table, int64_t n_vocab, int64_t n_embd,
                                       const int32_t* __restrict__ tokens, int T, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int64_t tok = tokens[t];
    if (tok < 0 || tok >= n_vocab) return;
    const uint16_t* src = table + (size_t) tok * (size_t) n_embd;
    float* dst = out + (size_t) t * (size_t) n_embd;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(src + i);
        dst[i] = __bfloat162float(b);
    }
}

__global__ void uva_gather_f32_kernel(const float* __restrict__ table, int64_t n_vocab, int64_t n_embd,
                                      const int32_t* __restrict__ tokens, int T, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int64_t tok = tokens[t];
    if (tok < 0 || tok >= n_vocab) return;
    const float* src = table + (size_t) tok * (size_t) n_embd;
    float* dst = out + (size_t) t * (size_t) n_embd;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dst[i] = src[i];
    }
}

}  // namespace

UvaEmbeddingTable::~UvaEmbeddingTable() { release(); }

bool UvaEmbeddingTable::alloc(int64_t n_vocab, int64_t n_embd, UvaEmbedDtype dtype) {
    release();
    if (n_vocab <= 0 || n_embd <= 0) return false;
    const size_t elem_bytes = dtype == UvaEmbedDtype::F32 ? 4u : 2u;
    const size_t total = (size_t) n_vocab * (size_t) n_embd * elem_bytes;
    void* h = nullptr;
    if (cudaHostAlloc(&h, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h);
        return false;
    }
    host_ = h;
    dev_ = d;
    n_vocab_ = n_vocab;
    n_embd_ = n_embd;
    dtype_ = dtype;
    bytes_ = total;
    return true;
}

void UvaEmbeddingTable::release() {
    if (host_ != nullptr) { cudaFreeHost(host_); host_ = nullptr; dev_ = nullptr; }
    n_vocab_ = n_embd_ = 0;
    bytes_ = 0;
}

void UvaEmbeddingTable::gather_f32(const int32_t* d_tokens, int T, float* d_out_f32, void* stream) const {
    if (!valid() || T <= 0 || d_tokens == nullptr || d_out_f32 == nullptr) return;
    cudaStream_t cs = (cudaStream_t) stream;
    constexpr int kThreads = 256;
    if (dtype_ == UvaEmbedDtype::F16) {
        uva_gather_f16_kernel<<<(unsigned) T, kThreads, 0, cs>>>(
            static_cast<const uint16_t*>(dev_), n_vocab_, n_embd_, d_tokens, T, d_out_f32);
    } else if (dtype_ == UvaEmbedDtype::BF16) {
        uva_gather_bf16_kernel<<<(unsigned) T, kThreads, 0, cs>>>(
            static_cast<const uint16_t*>(dev_), n_vocab_, n_embd_, d_tokens, T, d_out_f32);
    } else {
        uva_gather_f32_kernel<<<(unsigned) T, kThreads, 0, cs>>>(
            static_cast<const float*>(dev_), n_vocab_, n_embd_, d_tokens, T, d_out_f32);
    }
}

}  // namespace basalt::core
