// amperite/sm86/include/basalt/core/uva_embedding.hpp - C3: token embedding table in pinned host RAM via UVA.
//
// Keeps untied token embeddings in device-mapped pinned host RAM (0 MiB VRAM), freeing 0.7-2.5 GB for hot experts
// or KV cache. Decode gathers only T=1..8 rows per step over PCIe with coalesced warp-per-row reads.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::core {

enum class UvaEmbedDtype : int { F16 = 0, BF16 = 1, F32 = 2 };

class UvaEmbeddingTable {
public:
    UvaEmbeddingTable() = default;
    ~UvaEmbeddingTable();
    UvaEmbeddingTable(const UvaEmbeddingTable&) = delete;
    UvaEmbeddingTable& operator=(const UvaEmbeddingTable&) = delete;

    bool alloc(int64_t n_vocab, int64_t n_embd, UvaEmbedDtype dtype);
    void release();
    bool valid() const { return host_ != nullptr; }

    void* host_data() const { return host_; }
    int64_t n_vocab() const { return n_vocab_; }
    int64_t n_embd() const { return n_embd_; }
    size_t bytes() const { return bytes_; }

    // Gather `T` token rows (device-resident `d_tokens`) over UVA directly into device `d_out_f32` [T, n_embd].
    void gather_f32(const int32_t* d_tokens, int T, float* d_out_f32, void* stream) const;

private:
    void* host_ = nullptr;
    void* dev_ = nullptr;
    int64_t n_vocab_ = 0;
    int64_t n_embd_ = 0;
    UvaEmbedDtype dtype_ = UvaEmbedDtype::BF16;
    size_t bytes_ = 0;
};

}  // namespace basalt::core
