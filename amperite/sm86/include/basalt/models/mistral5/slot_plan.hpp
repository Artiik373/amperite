// basalt/models/mistral5/slot_plan.hpp - compact expert slot packing shared by the Mistral 5 engine and its CPU tests.
// Every resident expert occupies its own aligned span of the slot arena; there is no uniform worst-case stride.
#pragma once

#include <cstddef>
#include <vector>

namespace basalt::models::mistral5 {

inline constexpr size_t kExpertSlotAlign = 256;

inline size_t expert_slot_bytes(size_t raw) { return (raw + kExpertSlotAlign - 1) & ~(kExpertSlotAlign - 1); }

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

}  // namespace basalt::models::mistral5
