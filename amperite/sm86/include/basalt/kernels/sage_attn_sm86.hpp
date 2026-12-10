// amperite/sm86/include/basalt/kernels/sage_attn_sm86.hpp - B1: SageAttention-style INT8 QK prefill attention on sm_86.
//
// Smooths K by its per-head channel mean (softmax-invariant), quantizes Q and smoothed K per row to INT8, runs QK^T
// on sm_86 INT8 tensor cores (mma.sync.m16n8k32.s8, 2x FP16 MMA rate on Ampere), applies causal online softmax in FP32,
// and computes PV in FP32.
#pragma once

#include <cstdint>

namespace basalt::kernels {

void sage_prefill_attn_sm86(const float* q, const float* k, const float* v, float* out,
                            int n_heads, int n_kv_heads, int seq_len, int head_dim,
                            float sm_scale, bool causal, void* stream);

}  // namespace basalt::kernels
