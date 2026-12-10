// amperite/sm86/include/basalt/kernels/gdn_transposed_sm86.hpp - B3: zero-smem, zero-barrier GDN decode on sm_86.
//
// Transposed FP16 recurrent state S[hv][dv][dk] with dk = 128 (4 contiguous fp16 per warp lane = half4 = 64-bit load),
// FP32 delta-rule update, warp-shuffle reductions (zero shared memory, zero __syncthreads), lane-0 hoisted FP64 decay,
// and streaming stores (st.global.cs) so state writes do not evict L2 lines.
#pragma once

#include <cstdint>

namespace basalt::kernels {

void gdn_decode_transposed_sm86(uint16_t* state_f16,       // [n_v_heads, dv, 128] fp16 (in/out)
                                const float* q,            // [T, n_k_heads, 128]
                                const float* k,            // [T, n_k_heads, 128]
                                const float* v,            // [T, n_v_heads, dv]
                                const float* a_raw,        // [T, n_v_heads] (pre-softplus alpha)
                                const float* b_raw,        // [T, n_v_heads] (pre-sigmoid beta)
                                const float* dt_bias,      // [n_v_heads]
                                const float* a_neg_exp,    // [n_v_heads] = -exp(A_log)
                                float* out,                // [T, n_v_heads, dv]
                                int T, int n_k_heads, int n_v_heads, int dv,
                                bool write_state, void* stream);

}  // namespace basalt::kernels
