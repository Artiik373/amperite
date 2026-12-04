// basalt/models/qwen4exp/geometry.hpp - the Flash-Next drafter's Q2_0 expert blob layout.
//
// The model's own shape is runtime (`core::ModelGeometry`, read from the file); these sizes are only the layout of the
// Flash-Next MTP pack's Q2_0 expert blobs.
#pragma once

#include "basalt/kernels/cpu/expert.hpp"

namespace basalt::kernels::cpu {

inline constexpr int BLOB_H = 2560;      // the blob's n_embd
inline constexpr int BLOB_FF = 640;      // the blob's expert width
inline constexpr int ROW_GU = BLOB_H * 2 / 8;         // 640 B of codes per gate/up row
inline constexpr int ROW_D = BLOB_FF * 2 / 8;         // 160 B of codes per down row
inline constexpr int SC_GU = BLOB_H / QK;             // 40 weight blocks per gate/up row
inline constexpr int SC_D = BLOB_FF / QK;             // 10 weight blocks per down row
inline constexpr size_t BLOB = 3ull * (BLOB_H * BLOB_FF * BB / QK);   // 1,382,400
inline constexpr size_t O_GU_CODES = 0;
inline constexpr size_t O_D_CODES = 2ull * BLOB_FF * ROW_GU;
inline constexpr size_t O_GU_SCALES = O_D_CODES + 1ull * BLOB_H * ROW_D;
inline constexpr size_t O_D_SCALES = O_GU_SCALES + 2ull * BLOB_FF * SC_GU * 2;

}  // namespace basalt::kernels::cpu
