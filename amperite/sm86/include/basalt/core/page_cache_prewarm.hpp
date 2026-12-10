// amperite/sm86/include/basalt/core/page_cache_prewarm.hpp - C4: background sequential page-cache pre-warm for mmapped tables.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>

namespace basalt::core {

class PageCachePrewarmer {
public:
    PageCachePrewarmer() = default;
    ~PageCachePrewarmer() { stop(); }
    PageCachePrewarmer(const PageCachePrewarmer&) = delete;
    PageCachePrewarmer& operator=(const PageCachePrewarmer&) = delete;

    void start(const uint8_t* base, size_t bytes, size_t page_stride = 4096) {
        stop();
        if (base == nullptr || bytes == 0 || page_stride == 0) return;
        stop_.store(false, std::memory_order_release);
        done_.store(false, std::memory_order_release);
        touched_bytes_.store(0, std::memory_order_release);
        worker_ = std::thread([this, base, bytes, page_stride] {
            volatile uint64_t sink = 0;
            size_t off = 0;
            for (; off < bytes && !stop_.load(std::memory_order_acquire); off += page_stride) {
                sink += base[off];
                if ((off & ((1u << 22) - 1u)) == 0) {
                    touched_bytes_.store(off, std::memory_order_relaxed);
                }
            }
            (void) sink;
            touched_bytes_.store(off > bytes ? bytes : off, std::memory_order_release);
            done_.store(true, std::memory_order_release);
        });
    }

    void stop() {
        stop_.store(true, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
    }

    bool done() const { return done_.load(std::memory_order_acquire); }
    size_t touched_bytes() const { return touched_bytes_.load(std::memory_order_acquire); }

private:
    std::atomic<bool> stop_{false};
    std::atomic<bool> done_{false};
    std::atomic<size_t> touched_bytes_{0};
    std::thread worker_;
};

}  // namespace basalt::core
