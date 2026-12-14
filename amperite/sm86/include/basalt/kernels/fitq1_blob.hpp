// amperite/sm86/include/basalt/kernels/fitq1_blob.hpp
// A FITQ1 matrix record of a pack (a dense tensor, or half of a routed expert), every part padded to 64 bytes:
//   header: u32 magic, code, rows, cols, rot_in, rot_out; f32 unit; u32 flags (1: in_perm, 2: out_perm)
//   u32 in_signs[cols / 32], fp16 s_row[rows], u32 out_signs[rows / 32], data, i32 in_perm[cols], i32 out_perm[rows]
// data: the tile streams (basalt/kernels/fitq1.hpp), or u8 [rows][cols] for kPlain8.  Written by
// tools/convert/fitq_checkpoint.py.
#pragma once

#include "basalt/kernels/fitq1.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace basalt::kernels::fitq1 {

inline constexpr uint32_t kRecordMagic = 0x314D5146u;   // "FQM1"

FITQ1_HD constexpr size_t pad64(size_t n) { return (n + 63) / 64 * 64; }

/// The bytes of a matrix's data part: tile streams, or a byte a weight.
FITQ1_HD size_t data_bytes(int code, size_t rows, size_t cols) {
    const int ks[kCodes + 1] = {8, 10, 12, 14, 16, 20, 24, 0};   // kCode[].ks
    return code == kPlain8 ? rows * cols : rows / kTile * (cols / kTile) * (2 * static_cast<size_t>(ks[code])) * 4;
}

inline size_t record_bytes(int code, size_t rows, size_t cols, bool in_perm = false, bool out_perm = false) {
    return 64 + pad64((cols + 31) / 32 * 4) + pad64(2 * rows) + pad64((rows + 31) / 32 * 4) +
           pad64(data_bytes(code, rows, cols)) + (in_perm ? pad64(4 * cols) : 0) + (out_perm ? pad64(4 * rows) : 0);
}

/// The parts of a record at `p` (any address space: pointers only, but the header is read).
struct Record {
    int code = 0, rows = 0, cols = 0, rot_in = 1, rot_out = 1;
    float unit = 1.f;
    size_t in_signs = 0, s_row = 0, out_signs = 0, data = 0, in_perm = 0, out_perm = 0;   // offsets; no table: 0
    size_t bytes = 0;                                                                     // the record's size
};

/// false: the record's first 8 words `w` are not a record's.
FITQ1_HD bool parse_record(const uint32_t* w, Record& r) {
    if (w[0] != kRecordMagic || w[1] > static_cast<uint32_t>(kPlain8)) return false;
    r.code = static_cast<int>(w[1]);
    r.rows = static_cast<int>(w[2]);
    r.cols = static_cast<int>(w[3]);
    r.rot_in = static_cast<int>(w[4]);
    r.rot_out = static_cast<int>(w[5]);
    union { uint32_t u; float f; } unit{w[6]};
    r.unit = unit.f;
    const size_t rows = w[2], cols = w[3];
    r.in_signs = 64;
    r.s_row = r.in_signs + pad64((cols + 31) / 32 * 4);
    r.out_signs = r.s_row + pad64(2 * rows);
    r.data = r.out_signs + pad64((rows + 31) / 32 * 4);
    size_t at = r.data + pad64(data_bytes(r.code, rows, cols));
    r.in_perm = (w[7] & 1) ? at : 0;
    at += (w[7] & 1) ? pad64(4 * cols) : 0;
    r.out_perm = (w[7] & 2) ? at : 0;
    at += (w[7] & 2) ? pad64(4 * rows) : 0;
    r.bytes = at;
    return true;
}

/// false: `head` (the record's first 32 bytes) is not a record.
inline bool read_record(const void* head, Record& r) {
    uint32_t w[8];
    std::memcpy(w, head, sizeof w);
    return parse_record(w, r);
}

}  // namespace basalt::kernels::fitq1
