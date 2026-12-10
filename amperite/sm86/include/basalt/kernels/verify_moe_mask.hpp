// amperite/sm86/include/basalt/kernels/verify_moe_mask.hpp - A2: in-graph verify truncation via MoE routing masking.
//
// Inside a fixed-width speculative verify CUDA graph, compute on the GPU how many leading draft rows keep cumulative
// probability >= tau (always at least 2 rows: anchor + first draft), and copy the last active row's routed expert IDs
// into every truncated row so MoE dedup skips loading their extra experts without recapturing the graph.
#pragma once

#include <cstdint>

namespace basalt::kernels {

void verify_moe_mask_routes(const float* draft_probs, int T, int K, float tau,
                            int32_t* expert_ids, int32_t* active_rows_out, void* stream);

}  // namespace basalt::kernels
