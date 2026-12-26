// basalt/models/mistral5/engine.hpp - the Mistral 5 Nano runtime: the pack's trunk in VRAM, the routed experts in pinned host
// memory with as many as fit in VRAM slots, the state of one sequence (GDP, KV, indexer keys), the MTP drafter and a forward
// of any number of rows.
#pragma once

#include "basalt/models/mistral5/geometry.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
struct RunningState;
}

namespace basalt::models::mistral5 {

inline constexpr const char* kArch = "mistral5";
inline constexpr int kMaxWindow = 8;   ///< rows of one decode window: the most the GEMV path reads weights once for

struct EngineOptions {
    std::string pack;
    int max_ctx = 32768;
    size_t vram_reserve = 1024ull << 20;   ///< VRAM left free after the expert slots
    std::string profile;                   ///< expert profile (the engine's profile format) that ranks the VRAM slots; empty: spread evenly
    std::string profile_save;              ///< where the learned ranking is written at the end; empty: the router is not counted
    std::string draft_vocab;               ///< MTP draft-vocabulary list (empty: installed list; "none": full head)
    int spec = 0;                          ///< verify window (0 or 1: no drafter, 2..8: MTP drafts spec - 1 tokens)
    int pool_workers = 0;                  ///< CPU expert pool threads, the caller's included (0: the engine's pick)
    int adapt_every = -1;                  ///< decode windows between promotion rounds after warm-up (0: off, -1: default)
    float adapt_decay = -1.f;              ///< factor on the routing counts each round (-1: default)
    bool resident_experts = false;         ///< RAM copy of the blocks that fit, the rest read through a file view
    bool kv_int8 = false;                  ///< K/V as int8 codes with an fp16 scale per 64 channels (default bf16)
    int prefill_rows = 0;                  ///< rows of one prompt part (0: auto; under 512: 320-row chunks only)
    bool vision = false;                   ///< stage the image encoder (the pack's `vision` section)
};

class Engine {
public:
    Engine();
    ~Engine();
    bool load(const EngineOptions& o, std::string& err);

    /// Reads tokens[0 .. n) at positions pos .. pos + n - 1 (any n); no logits.
    bool prefill(const int32_t* tokens, int n, int64_t pos, std::string& err);
    /// A picture file's prompt block rows [n_rows][hidden]: the [IMG] rows the encoder's, the breaks and end the tokens'.
    bool encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err);
    /// prefill, with these rows in place of token embeddings.
    bool prefill_embeddings(const float* rows, int n, int64_t pos, std::string& err);
    /// A decode window of 1 .. kMaxWindow rows: logits of every row, GDP state saved so decode_kept can roll it back.
    bool decode(const int32_t* tokens, int n, int64_t pos, std::string& err);
    /// Of the last window's rows only the first `keep` stay: the GDP state is brought to that row.
    bool keep(int keep, std::string& err);
    /// MTP drafts: `n` tokens after `anchor` at `pos`, started now and read by draft_end.
    bool draft_begin(int32_t anchor, int64_t pos, int n, std::string& err);
    bool draft_end(int32_t* ids, float* conf, int max_n, int& n, const std::function<bool(const float*, int, int)>& need,
                   std::string& err);

    const float* logits() const;   ///< device [kMaxWindow][vocab]
    void reset();
    void sync() const;
    const Geometry& geometry() const;
    int max_ctx() const;
    int chunk_rows() const;
    bool mtp_active() const;
    bool vision_active() const;
    int cached_experts() const;
    int64_t cached_expert_bytes() const;
    int total_experts() const;
    int64_t kv_bytes() const;
    void expert_stats(uint64_t& lookups, uint64_t& host) const;
    void* cuda_stream() const;

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

}  // namespace basalt::models::mistral5
