// amperite/sm86/include/basalt/core/miss_burst_budget.hpp - C2: miss-burst adaptive expert swap budget.
//
// Tracks a fast EMA (alpha=0.25) and slow EMA (alpha=0.03) of uncached/CPU-served expert picks. Holds steady-state
// swaps at a low cap (default 8) and opens a burst budget (default 24 decode / 64 prefill) when fast_ema > 1.25 * slow_ema
// (cold start or topic shift).
#pragma once

#include <algorithm>
#include <cstddef>

namespace basalt::core {

class MissBurstBudget {
public:
    explicit MissBurstBudget(size_t steady_cap = 8, size_t burst_cap = 24, size_t prefill_burst_cap = 64)
        : steady_(steady_cap), burst_(burst_cap), prefill_burst_(prefill_burst_cap) {}

    void observe(float miss_count) {
        if (!seeded_) {
            fast_ema_ = miss_count;
            slow_ema_ = miss_count * 0.5f;   // cold start immediately triggers burst until warm
            seeded_ = true;
            return;
        }
        fast_ema_ = 0.25f * miss_count + 0.75f * fast_ema_;
        slow_ema_ = 0.03f * miss_count + 0.97f * slow_ema_;
    }

    bool in_burst() const { return seeded_ && fast_ema_ > 1.25f * slow_ema_ && fast_ema_ > 0.5f; }
    size_t decode_cap() const { return in_burst() ? burst_ : steady_; }
    size_t prefill_cap() const { return in_burst() ? prefill_burst_ : std::max(steady_, burst_); }
    float fast_ema() const { return fast_ema_; }
    float slow_ema() const { return slow_ema_; }

private:
    size_t steady_, burst_, prefill_burst_;
    float fast_ema_ = 0.0f;
    float slow_ema_ = 0.0f;
    bool seeded_ = false;
};

}  // namespace basalt::core
