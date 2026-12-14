// The CPU expert paths of the FITQ formats (FITQ and FITQ 1.0 types), called from the engine's native-expert dispatch
// and its pool.  Each returns false for another format.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {

/// True for a FITQ layer; `ok` then holds native_fmt's result.
bool fitq_native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                     float swiglu_limit, int up_type, bool& ok);
bool fitq_native_quant_h(const NativeFmt& f, const float* h, void* dst);
bool fitq_native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                         int r0, int r1);
bool fitq_native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                           int r0, int r1);
/// An expert split into row parts: the first part prepares the tokens' activations in `x` for all of them (`state`: 0
/// to prepare, 1 being prepared, 2 ready).  Only for the formats that prepare once (FITQ).
bool fitq_native_gu_shared(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                           int r0, int r1, std::atomic<int>& state, std::vector<uint8_t>& x);

}  // namespace basalt::kernels::cpu
