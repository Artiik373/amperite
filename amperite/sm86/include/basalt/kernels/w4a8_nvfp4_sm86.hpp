// amperite/sm86/include/basalt/kernels/w4a8_nvfp4_sm86.hpp - exact per-16 W4A8 NVFP4 window GEMM entry point (sm_86).
#pragma once

#include "basalt/kernels/window_gemm.hpp"

namespace basalt::kernels::wgemm::detail {

// Runs NVFP4 window GEMM via exact per-16 E2M1*2 / UE4M3 W4A8 (dp4a at T=1, m16n8k16.s8 at T=2..16).
// Only activations are symmetrically quantized per row to int8. Returns false if the call shape is unsupported.
bool w4a8_nvfp4_gemm(const Call& c, const uint16_t* act_bf16, int T, void* stream);

// Minimum T for automatic W4A8 dispatch when BASALT_NVFP4_W4A8 is unset (0 = off).
void set_w4a8_default_min_t(int min_t);
int w4a8_default_min_t();

}  // namespace basalt::kernels::wgemm::detail
