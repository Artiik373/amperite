#pragma once
// Amperite: the verify window's BF16 (type 30) dense and head reads, beside common.hpp's declarations.
#include "common.hpp"

namespace basalt::core::verify_detail {

// dense_proj with xf, the fp32 rows xq was quantized from, read by a BF16 matrix
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s,
                bool allow_dtc, const float* xf);
// the head's input rows as the split head hands them to the peer: fp32 for a BF16 head, else q8_1
size_t head_input_bytes(int type, int n_embd, int T);

}  // namespace basalt::core::verify_detail
