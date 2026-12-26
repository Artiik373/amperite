// basalt/models/mistral5/slot_plan.hpp - compact expert slot packing shared by the Mistral 5 engine and its CPU tests.
// Every resident expert occupies its own aligned span of the slot arena; there is no uniform worst-case stride.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

inline constexpr size_t kExpertSlotAlign = 256;

inline size_t expert_slot_bytes(size_t raw) { return (raw + kExpertSlotAlign - 1) & ~(kExpertSlotAlign - 1); }

/// The placement order of every (layer, expert): profile pairs first within each layer in the order they name them
/// (a profile may rank every layer or only its hottest prefix), each layer's fallback order next, then the remaining
/// experts in index order; the rank passes are interleaved across layers so every layer's hottest experts are placed
/// before any layer's deeper ranks.
inline std::vector<int> plan_expert_order(int n_layers, int n_expert, const std::vector<std::pair<int32_t, int32_t>>& profile,
                                          const std::vector<std::vector<int>>& fallback) {
    std::vector<int> out;
    if (n_layers <= 0 || n_expert <= 0) return out;
    const size_t total = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> used(total, 0);
    std::vector<std::vector<int>> per_layer((size_t) n_layers);
    auto push = [&](int l, int e) {
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) return;
        uint8_t& u = used[(size_t) l * (size_t) n_expert + (size_t) e];
        if (u) return;
        u = 1;
        per_layer[(size_t) l].push_back(e);
    };
    for (const auto& [l, e] : profile) push(l, e);
    for (int l = 0; l < n_layers; ++l)
        if ((size_t) l < fallback.size())
            for (int e : fallback[(size_t) l]) push(l, e);
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_expert; ++e) push(l, e);
    out.reserve(total);
    for (int r = 0; r < n_expert; ++r)
        for (int l = 0; l < n_layers; ++l)
            out.push_back(l * n_expert + per_layer[(size_t) l][(size_t) r]);
    return out;
}

/// One packed slot arena: the chosen expert ids in placement order, each slot's byte offset and capacity, and the
/// total bytes used. A candidate whose size does not fit the remaining budget is skipped so a later smaller one may.
struct CompactSlots {
    std::vector<int> ids;
    std::vector<size_t> off;
    std::vector<size_t> cap;
    size_t total = 0;
};

inline CompactSlots plan_compact_slots(const std::vector<int>& candidates, const std::vector<size_t>& raw_bytes,
                                       size_t budget) {
    CompactSlots p;
    size_t used = 0;
    for (int id : candidates) {
        if (id < 0 || (size_t) id >= raw_bytes.size()) continue;
        const size_t cap = expert_slot_bytes(raw_bytes[(size_t) id]);
        if (used > budget || cap > budget - used) continue;
        p.ids.push_back(id);
        p.off.push_back(used);
        p.cap.push_back(cap);
        used += cap;
    }
    p.total = used;
    return p;
}

/// First slot index a workspace of `need_bytes` evicts from a packed slot arena: the largest base slot whose tail in the
/// allocation is large enough, `n_slots` when free tail slack holds it, or -1 when it does not fit at all.
inline int part_workspace_base(int n_slots, size_t slot_bytes, size_t alloc_bytes, const std::vector<size_t>& slot_off,
                               size_t need_bytes) {
    for (int cand = n_slots; cand >= 0; --cand) {
        const size_t start = cand == n_slots ? slot_bytes : slot_off[(size_t) cand];
        if (start <= alloc_bytes && alloc_bytes - start >= need_bytes) return cand;
    }
    return -1;
}

}  // namespace basalt::models::mistral5
