// The mean of a layer's hyper-connection streams.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// out[t * ld + c] = the mean over k < hc of R[t * hc * N + k * N + c]  (a layer's output over its streams); FP32 or
/// BF16 rows.
void hc_mean(const float* R, int hc, int64_t N, int64_t T, float* out, int64_t ld, void* stream);
void hc_mean(const uint16_t* R, int hc, int64_t N, int64_t T, float* out, int64_t ld, void* stream);

}  // namespace basalt::kernels
