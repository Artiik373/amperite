// CPU checks for the compact expert slot plan shared by the Mistral 5 engine: aligned per-expert spans, greedy budget
// filling, and no uniform MTP stride padding trunk slots.
#include "basalt/models/mistral5/slot_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

}  // namespace

int main() {
    using namespace basalt::models::mistral5;

    check(expert_slot_bytes(0) == 0, "align zero");
    check(expert_slot_bytes(1) == kExpertSlotAlign, "align small");
    check(expert_slot_bytes(kExpertSlotAlign) == kExpertSlotAlign, "align exact");
    check(expert_slot_bytes(kExpertSlotAlign + 1) == 2 * kExpertSlotAlign, "align round up");

    {
        // Greedy: big first fits, small fits, middle skipped when only too little remains.
        std::vector<size_t> bytes = {600, 100, 300};
        const CompactSlots p = plan_compact_slots({0, 1, 2}, bytes, 1100);
        check(p.ids == std::vector<int>({0, 1}), "greedy ids");
        check(p.off == std::vector<size_t>({0, 768}), "greedy offsets");
        check(p.cap == std::vector<size_t>({768, 256}), "greedy caps");
        check(p.total == 1024, "greedy total");
    }
    {
        // An oversized candidate is skipped so a later smaller one still uses the remaining budget.
        const std::vector<size_t> bytes = {2000, 300, 1000};
        const CompactSlots p = plan_compact_slots({0, 1, 2}, bytes, 2800);
        check(p.ids == std::vector<int>({0, 1}), "skip oversized ids");
        check(p.total == 2048 + 512, "skip oversized total");
        check(p.total <= 2800, "skip oversized budget");
    }
    {
        // Placement: per-layer profile rankings interleaved across layers, then fallback order, then the rest.
        const std::vector<std::pair<int32_t, int32_t>> profile = {{0, 2}, {0, 0}, {1, 1}};
        const std::vector<std::vector<int>> fallback = {{1, 2, 0}, {2, 0, 1}, {0, 2, 1}};
        const std::vector<int> order = plan_expert_order(3, 3, profile, fallback);
        check(order == std::vector<int>({0 * 3 + 2, 1 * 3 + 1, 2 * 3 + 0, 0 * 3 + 0, 1 * 3 + 2, 2 * 3 + 2,
                                         0 * 3 + 1, 1 * 3 + 0, 2 * 3 + 1}),
              "profile placement interleaves per-layer ranks before fallback");
        const std::vector<int> no_profile = plan_expert_order(3, 3, {}, fallback);
        check(no_profile == std::vector<int>({0 * 3 + 1, 1 * 3 + 2, 2 * 3 + 0, 0 * 3 + 2, 1 * 3 + 0, 2 * 3 + 2,
                                              0 * 3 + 0, 1 * 3 + 1, 2 * 3 + 1}),
              "fallback placement interleaves per-layer ranks");
    }
    {
        // The part workspace evicts only the smallest slot suffix that holds it (or none when the allocation has slack).
        const std::vector<size_t> off = {0, 1024, 2048, 3072};
        check(part_workspace_base(4, 4096, 4096, off, 1024) == 3, "small workspace evicts only the last slot");
        check(part_workspace_base(4, 4096, 4096, off, 1025) == 2, "workspace over one slot evicts two slots");
        check(part_workspace_base(4, 4096, 4096, off, 4096) == 0, "full workspace evicts every slot");
        check(part_workspace_base(4, 4096, 4096, off, 4097) == -1, "oversized workspace does not fit");
        check(part_workspace_base(4, 4096, 4608, off, 512) == 4, "allocation slack holds a task with no eviction");
    }
    {
        // The 29 blocks of the native NemoChonk pack (28 MoE blocks, then mtp0). Every block has 512 experts.
        const uint32_t blocks[29] = {
            1499136, 1376256, 1302528, 1597440, 1720320, 1376256, 1818624, 1916928, 1720320, 1818624,
            1720320, 1720320, 1818624, 1818624, 1916928, 1720320, 1818624, 1916928, 1597440, 1720320,
            1622016, 1720320, 1818624, 1499136, 1425408, 1523712, 2015232, 1720320, 3342336};
        constexpr int kExpertsPerBlock = 512;
        const size_t total_exp = 29 * kExpertsPerBlock;
        std::vector<size_t> raw(total_exp);
        std::vector<int> candidates;
        candidates.reserve(total_exp);
        uint32_t max_moe = 0;
        for (int b = 0; b < 29; ++b) {
            if (b < 28) max_moe = std::max(max_moe, blocks[b]);
            for (int e = 0; e < kExpertsPerBlock; ++e) {
                const int id = b * kExpertsPerBlock + e;
                raw[(size_t) id] = blocks[b];
                candidates.push_back(id);
            }
        }
        const size_t max_all = blocks[28];
        const size_t budget = 512ull << 20;
        const CompactSlots p = plan_compact_slots(candidates, raw, budget);
        check(!p.ids.empty(), "pack slots nonempty");
        check(p.total <= budget, "pack slots budget");
        check(p.off.size() == p.ids.size() && p.cap.size() == p.ids.size(), "pack slots sizes");
        size_t sum = 0;
        bool offsets_ok = true, caps_ok = true, aligned_ok = true, ids_unique = true, mtp_exact = true, trunk_compact = true;
        std::set<int> seen;
        for (size_t i = 0; i < p.ids.size(); ++i) {
            const int id = p.ids[i];
            const size_t want = expert_slot_bytes(raw[(size_t) id]);
            offsets_ok = offsets_ok && p.off[i] == sum;
            caps_ok = caps_ok && p.cap[i] == want;
            aligned_ok = aligned_ok && p.off[i] % kExpertSlotAlign == 0 && p.cap[i] % kExpertSlotAlign == 0;
            ids_unique = ids_unique && seen.insert(id).second;
            if (id / kExpertsPerBlock == 28) mtp_exact = mtp_exact && p.cap[i] == expert_slot_bytes(max_all);
            else {
                trunk_compact = trunk_compact && p.cap[i] <= expert_slot_bytes(max_moe);
                if (blocks[id / kExpertsPerBlock] < max_all) trunk_compact = trunk_compact && p.cap[i] < max_all;
            }
            sum += p.cap[i];
        }
        check(sum == p.total, "pack slots sum");
        check(offsets_ok && caps_ok && aligned_ok && ids_unique, "pack slots geometry");
        check(mtp_exact, "pack slots mtp exact");
        check(trunk_compact, "pack slots trunk compact");
        const size_t old_count = budget / max_all;
        check(p.ids.size() > old_count + old_count / 2, "compact slots beat uniform max stride");
        check(p.ids.size() < total_exp, "pack slots budget-constrained");
    }

    if (failures == 0) std::printf("mistral5_compact_memory_test: ok\n");
    return failures ? 1 : 0;
}
