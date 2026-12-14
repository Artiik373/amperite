// amperite/sm86/include/basalt/kernels/fitq1_gpu.hpp
// GPU products with FITQ 1.0 rotated dense matrices on the int8 tensor cores, the stored values unchanged:
// y = R_out^-1 (W~ R_in x) with the activation rounded as fitq1_prep does.  The same bits as fitq1_rows.
#pragma once

#include "basalt/kernels/fitq1.hpp"
#include "basalt/kernels/fitq1_blob.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

struct Fitq1Dense {
    int code = fitq1::kPlain8;
    int rows = 0, cols = 0;                // rows a multiple of rot_out and 16, cols of rot_in and 32
    int rot_in = 1, rot_out = 1;           // Hadamard blocks, powers of two; rot_in <= 4096, rot_out <= 128
    float unit = 1.f;                      // 1 for kPlain8
    // device pointers
    const uint16_t* s_row = nullptr;       // fp16 [rows]
    const uint32_t* in_signs = nullptr;    // bit c = negate input c (rot_in > 1)
    const uint32_t* out_signs = nullptr;   // bit r = negate output r (rot_out > 1)
    const void* data = nullptr;            // tile streams, or u8 [rows][cols]
    const int32_t* in_perm = nullptr;      // input c of the matrix is x[in_perm[c]]; null: x[c]
    const int32_t* out_perm = nullptr;     // row r of the matrix is written to y[out_perm[r]]; null: y[r]
};

/// The activations of T rows of x, rotated and rounded to int8: a [T][cols], scale [T] (amax / 127), sum [T].
void fitq1_prep_gpu(const Fitq1Dense& m, const float* x, int64_t ldx, int T, int8_t* a, float* scale, int32_t* sum,
                    void* stream);
/// The same from FP16 rows.
void fitq1_prep_gpu(const Fitq1Dense& m, const uint16_t* x, int64_t ldx, int T, int8_t* a, float* scale, int32_t* sum,
                    void* stream);
/// y [T][rows] from the prepared activations, rows `ldy` floats apart.
void fitq1_dense_gpu(const Fitq1Dense& m, const int8_t* a, const float* scale, const int32_t* sum, float* y, int64_t ldy,
                     int T, void* stream);

// A dense record of a pack in device memory.  The loader registers its header; the engine's products name the record
// by its device address.
/// The header of the record at byte `off` of the file, false when it is not a record (r.bytes: the record's size).
bool fitq1_read_head(const char* path, uint64_t off, fitq1::Record& r);
void fitq1_register(const void* dev, const fitq1::Record& r);
/// The registered record at `dev`; exits when there is none.
const Fitq1Dense& fitq1_dense_of(const void* dev);
/// native_mmvq's contract for a registered record: ncols Q8_1 columns of n_in in, y [ncols][n_out] out.
void fitq1_mmvq(const void* dev, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
// A subset of the rows of a registered plain8 record with no output rotation (a draft head), itself registered: the
// rows are copied, so its products have the full matrix's bits.
size_t fitq1_sub_bytes(const void* head, int64_t n);
/// The record of n rows at `sub` (fitq1_sub_bytes), its rows still empty.
void fitq1_sub_build(const void* head, void* sub, int64_t n);
/// Rows [at, at + n) of `sub`: rows ids[0, n) (device) of `head`.
void fitq1_sub_rows(const void* head, void* sub, const int32_t* ids, int64_t at, int64_t n, void* stream);

// Routed experts of a FITQ1 layer: a blob is the gate_up record then the down record (basalt/kernels/fitq1_blob.hpp),
// each with its own code.  h = SwiGLU(g, u) as the CPU's (swiglu_limit > 0: the limited form).

/// Scratch bytes of `entries` entries of fitq1_expert_grouped.
size_t fitq1_expert_scratch_bytes(int64_t entries, int64_t n_embd, int64_t n_ff) noexcept;
/// native_expert_grouped's contract: group g's blob at grp_ptr[g], its entries [grp_start[g], grp_start[g+1]) read row
/// ent_tok[e] of x (n_embd floats) and write row ent_dst[e] of out; counts are read on the device.
void fitq1_expert_grouped(int64_t n_embd, int64_t n_ff, float swiglu_limit, const unsigned long long* grp_ptr,
                          const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                          const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x, void* scratch,
                          float* out, void* stream, int64_t grid_groups);
inline constexpr int kFitq1Batch = 64;   ///< experts of one fitq1_expert_rows call

/// `count` experts in one launch a pass: blobs[g] over the next rows[g] FP16 rows of x, to the same rows of out.
/// Scratch lent by the caller, n the rows' total: gu [n][2 n_ff] floats, act (n * (n_embd + 8) bytes, free of x and gu;
/// may lie in `out`), h (n * (n_ff + 8) bytes, free of out).
void fitq1_expert_rows(const void* const* blobs, const int* rows, int count, int64_t n_embd, int64_t n_ff,
                       float swiglu_limit, const uint16_t* x, float* gu, void* act, void* h, float* out, void* stream);

}  // namespace basalt::kernels
