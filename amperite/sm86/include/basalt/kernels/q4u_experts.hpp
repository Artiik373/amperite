// amperite/sm86/include/basalt/kernels/q4u_experts.hpp - Q4_U routed experts for qwen4exp on sm_86.
//
// An expert blob is [gate | up | down] in the Q4_U matrix layout of q4u_sm86.hpp.  The grouped decode kernel
// quantizes the routed entries' float rows to 12-bit 3-plane activations and runs mma.m16n8k64.s4/u4, one set of
// eight entries (grouped by expert on the device) per task.  The prompt kernel runs the same MMA directly on FP16
// activation rows.
#pragma once

#include "basalt/kernels/q4u_sm86.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::q4u {

/// Bytes of the gate matrix (n_ff rows of n_embd values).  The up matrix has the same size; down is n_embd x n_ff.
inline int64_t expert_gu_bytes(int64_t n_embd, int64_t n_ff) { return bytes(n_ff, n_embd); }
inline int64_t expert_blob_bytes(int64_t n_embd, int64_t n_ff) {
    return 2 * bytes(n_ff, n_embd) + bytes(n_embd, n_ff);
}
inline bool expert_fits(int64_t n_embd, int64_t n_ff) { return fits(n_ff, n_embd) && fits(n_embd, n_ff); }

/// The activation scratch one set of up to 8 entries takes, per 256-value K block (sizeof(U4Act<3>)).
constexpr size_t kEntryActBytes = 3 * 2 * 32 * 16 + 4 * 16;  // 3072 B nibble planes + 64 B scales
inline size_t entry_act_bytes() { return kEntryActBytes; }

/// Offsets of the decode scratch regions.  Total is what native_expert_scratch_bytes must return.
struct ExpertScratch {
    size_t total_sets = 0;   // int32_t[16], total_sets at [0]
    size_t sets_start = 0;   // int32_t[cap_entries + 1]
    size_t set_group = 0;    // int32_t[cap_entries]
    size_t h = 0;            // float[cap_entries][n_ff]
    size_t act_gu = 0;       // U4Act<3>[cap_entries][n_embd / 256]
    size_t act_dn = 0;       // U4Act<3>[cap_entries][n_ff / 256]
    size_t bytes = 0;
};

inline size_t align256(size_t v) { return (v + 255) & ~(size_t) 255; }

inline ExpertScratch expert_scratch_layout(int64_t cap_rows, int64_t cap_sets, int64_t n_embd, int64_t n_ff) {
    ExpertScratch s;
    size_t at = 0;
    auto take = [&](size_t bytes_) -> size_t {
        at = align256(at);
        const size_t off = at;
        at += bytes_;
        return off;
    };
    const size_t rows = (size_t) (cap_rows > 0 ? cap_rows : 0);
    const size_t sets = (size_t) (cap_sets > 0 ? cap_sets : 0);
    s.total_sets = take(64);
    s.sets_start = take((sets + 1) * sizeof(int32_t));
    s.set_group = take(sets * sizeof(int32_t));
    s.h = take(rows * (size_t) n_ff * sizeof(float));
    s.act_gu = take(sets * (size_t) (n_embd / 256) * entry_act_bytes());
    s.act_dn = take(sets * (size_t) (n_ff / 256) * entry_act_bytes());
    s.bytes = align256(at);
    return s;
}

inline size_t expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff) {
    return expert_scratch_layout(cap_entries, cap_entries, n_embd, n_ff).bytes;
}

/// The prompt path: `count` Q4_U expert blobs (at most 64) on contiguous FP16 rows of `x_f16`, `rows[g]` per blob,
/// gate/up with SwiGLU and down into `out` (float32), both read directly from the blobs.  No scratch is passed: the
/// module keeps a per-stream buffer sized for the batch.
constexpr int kExpertRowsBatch = 64;
bool expert_rows(const void* const* blobs, const int* rows, int count, int64_t n_embd, int64_t n_ff,
                 const uint16_t* x_f16, float* out, void* stream);

/// The grouped routed experts of one layer: group g's blob at grp_ptr[g], entries [grp_start[g], grp_start[g+1])
/// reading x's float row ent_tok[e] and writing row ent_dst[e] of out (n_embd floats).  n_groups is on the device;
/// cap_groups and cap_entries bound the device tables.  Runs entirely on stream (no host sync, safe for graph capture).
bool grouped_experts(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                     int64_t cap_entries, const float* x, void* scratch, float* out, void* stream);

/// Dequantize one Q4_U matrix rows x K to row-major fp16, and a gate/up pair to interleaved rows (row 2r gate,
/// row 2r+1 up) for the prompt path's GEMMs.
void dequant_f16(const uint8_t* w, int64_t rows, int64_t K, uint16_t* dst, void* stream);
void dequant_gu_f16(const uint8_t* gate, const uint8_t* up, int64_t rows, int64_t K, uint16_t* dst, void* stream);

}  // namespace basalt::kernels::q4u
