// amperite/sm86/kernels/cuda/verify_moe_mask.cu - A2: in-graph verify truncation via MoE routing masking.
#include "basalt/kernels/verify_moe_mask.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

__global__ void verify_moe_mask_kernel(const float* __restrict__ draft_probs, int T, int K, float tau,
                                       int32_t* __restrict__ expert_ids, int32_t* __restrict__ active_rows_out) {
    __shared__ int s_active;
    if (threadIdx.x == 0) {
        int active = T < 2 ? T : 2;   // anchor (row 0) + first draft (row 1) always kept
        float cum = 1.0f;
        for (int r = 1; r < T; ++r) {
            cum *= draft_probs[r];
            if (cum >= tau) {
                active = r + 1;
            } else {
                break;
            }
        }
        s_active = active;
        if (active_rows_out != nullptr) *active_rows_out = active;
    }
    __syncthreads();
    const int active = s_active;
    if (active >= T || active <= 0) return;
    const int src_row = active - 1;
    const int total = (T - active) * K;
    for (int idx = (int) threadIdx.x; idx < total; idx += (int) blockDim.x) {
        const int r = active + idx / K;
        const int k = idx % K;
        expert_ids[r * K + k] = expert_ids[src_row * K + k];
    }
}

}  // namespace

void verify_moe_mask_routes(const float* draft_probs, int T, int K, float tau,
                            int32_t* expert_ids, int32_t* active_rows_out, void* stream) {
    if (T <= 1 || K <= 0 || draft_probs == nullptr || expert_ids == nullptr) return;
    verify_moe_mask_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(draft_probs, T, K, tau, expert_ids, active_rows_out);
}

}  // namespace basalt::kernels
