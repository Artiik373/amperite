// amperite/sm86/include/basalt/kernels/cpu/fitq1_cpu.hpp
// CPU rows of a FITQ 1.0 rotated matrix with the format's 8-bit activation route: the input rotated and rounded to
// int8 with one scale, exact integer sums, the row scales, then the output rotation.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/fitq1.hpp"

#include <cstdint>

namespace basalt::kernels::cpu {

struct Fitq1Matrix {
    int code = fitq1::kT2;
    int rows = 0, cols = 0;               // multiples of 16
    int rot_out = 1;                      // Hadamard block of the outputs (1: none), a power of two up to 128
    float unit = 0.f;
    const uint16_t* s_row = nullptr;      // fp16 [rows]
    const uint32_t* out_signs = nullptr;  // bit r = negate output r; null when rot_out is 1
    const uint32_t* streams = nullptr;    // tile (i, j) at (i * cols / 16 + j) * tile_words(code); kPlain8: u8 [rows][cols]
};

// One token's rotated activation.
struct Fitq1Act {
    const int8_t* a = nullptr;  // [cols]
    int32_t sum = 0;            // of a
    float scale = 0.f;          // amax / 127
};

// signs (bit i = negate x[i]), Hadamard blocks of rot_in (a power of two dividing n), int8 by the vector's amax.
Fitq1Act fitq1_prep(const float* x, int n, int rot_in, const uint32_t* signs, int8_t* a);

// out[t][r] for r in [r0, r1), t in [0, nt), nt <= 8. r0 and r1 are multiples of 16 and of rot_out.
void fitq1_rows(const Fitq1Matrix& m, const Fitq1Act* acts, int nt, float* const* out, int r0, int r1);

// Direct entry points for parity testing: they give the same bits.
void fitq1_rows_scalar(const Fitq1Matrix& m, const Fitq1Act* acts, int nt, float* const* out, int r0, int r1);
void fitq1_rows_avx2(const Fitq1Matrix& m, const Fitq1Act* acts, int nt, float* const* out, int r0, int r1);
void fitq1_rows_avx2_vnni(const Fitq1Matrix& m, const Fitq1Act* acts, int nt, float* const* out, int r0, int r1);

// Shared by the three: row r's value from its integer sum, and the output rotation of rows [r0, r1).
float fitq1_value(const Fitq1Matrix& m, const Fitq1Act& act, int32_t acc, int r);
void fitq1_rotate_out(const Fitq1Matrix& m, int nt, float* const* out, int r0, int r1);

// A routed expert of a FITQ1 layer: the blob is the gate_up record (gate rows, then up rows), then the down record at
// f.down_off; act and hq are the fp32 activations.  The 128-row blocks that start in [r0, r1), as for the other
// rotated formats.
void fitq1_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff, int r0, int r1);
void fitq1_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* hq, int nt, float* const* out, int r0,
                     int r1);

}  // namespace basalt::kernels::cpu
