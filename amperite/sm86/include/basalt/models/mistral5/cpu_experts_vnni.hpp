// basalt/models/mistral5/cpu_experts_vnni.hpp - AVX-VNNI (int16 dot) path for planar MXFP4 CPU experts.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// Whether this CPU has AVX-VNNI and the AVX2/FMA/F16C state it builds on.
bool cpu_experts_vnni_ok();

/// Quantize one token's split even/odd activation rows (units * 32 values total) into per-unit int16 vectors in
/// [even 16][odd 16] order and eight fp32 scales per unit (one per VNNI lane's four channels).
void cpu_experts_quantize_vnni(const float* xe, const float* xo, int units, int16_t* out16, float* scales);

/// Two weight rows against one token (shared activation loads, row outputs).
void row2_dot_mxfp4_vnni_nt1(const uint8_t* qs0, const uint8_t* sc0, const uint8_t* qs1, const uint8_t* sc1,
                             int units, const int16_t* x0, const float* xs0, float& out0, float& out1);

/// Two weight rows against two tokens.
void row2_dot_mxfp4_vnni_nt2(const uint8_t* qs0, const uint8_t* sc0, const uint8_t* qs1, const uint8_t* sc1,
                             int units, const int16_t* x0, const float* xs0, const int16_t* x1, const float* xs1,
                             float out0[2], float out1[2]);

}  // namespace basalt::models::mistral5
