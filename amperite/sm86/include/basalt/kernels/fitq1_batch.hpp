// The FITQ1 experts of a prompt chunk waiting for one launch: rows [o0, end) of the chunk, their blobs on the device
// and the ring slots to release after it.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::kernels {

struct Fitq1Batch {
    std::vector<const void*> blob;
    std::vector<int> rows, slot;
    int64_t o0 = 0, end = 0;
};

}  // namespace basalt::kernels
