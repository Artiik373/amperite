#include "basalt/kernels/hc_mean.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ float hc_value(float v) { return v; }
__device__ __forceinline__ float hc_value(__nv_bfloat16 v) { return __bfloat162float(v); }
// R is read after an earlier kernel wrote it: stream order, a plain launch
template <class V>
__global__ void hc_mean_kernel(const V* R, int hc, int64_t N, float* out, int64_t ld) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= N) return;
    float s = 0.0f;
    for (int k = 0; k < hc; ++k) s += hc_value(R[(t * hc + k) * N + c]);
    out[t * ld + c] = s / (float) hc;
}
}  // namespace

void hc_mean(const float* R, int hc, int64_t N, int64_t T, float* out, int64_t ld, void* stream) {
    if (T <= 0) return;
    hc_mean_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(R, hc, N, out, ld);
}

void hc_mean(const uint16_t* R, int hc, int64_t N, int64_t T, float* out, int64_t ld, void* stream) {
    if (T <= 0) return;
    hc_mean_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(R), hc, N, out, ld);
}

}  // namespace basalt::kernels
