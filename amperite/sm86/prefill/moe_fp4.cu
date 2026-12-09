// amperite/sm86/prefill/moe_fp4.cu - sm_86 twin of src/prefill/moe_fp4.cu (include/basalt/prefill/moe_fp4.hpp).
// The NVFP4 expert products run on the FP4 block-scaled tensor cores (mma kind::mxf4nvf4, cvt e2m1x2, TMA bulk copies),
// which only Blackwell has, so no kernel is built here.  The buffer sizes stay exact (callers size scratch from them) and
// every launch refuses loudly; callers do not reach one on sm_86 because they gate on BASALT_CUDA_CC first.
#include "basalt/prefill/moe_fp4.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::prefill::fp4 {
namespace {
constexpr int kKTile = 64;
constexpr size_t kAStage = (size_t) kTileTokens * (kKTile / 2 + kKTile / 16);

[[noreturn]] void refuse(const char* what) {
    std::fprintf(stderr, "[basalt] fp4 %s: the FP4 block-scaled tensor cores need sm_120; this build is sm_86\n", what);
    std::abort();
}
}  // namespace

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * (size_t) ((cols + kKTile - 1) / kKTile) * kAStage;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens;
}
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }

void plan(const int32_t*, int, int32_t*, void*) { refuse("plan"); }
void rebase(const int32_t*, int, int32_t*, void*) { refuse("rebase"); }
void quantize(const float*, const int32_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t, int64_t,
              void*, bool) { refuse("quantize"); }
void quantize_f16(const uint16_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t, int64_t, void*) {
    refuse("quantize_f16");
}
void plan_blocks(const int32_t*, int, int32_t*, int32_t*, void*, int32_t*) { refuse("plan_blocks"); }
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, float*, void*, bool) { refuse("quantize_tokens"); }
void quantize_tokens_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, float*, void*) { refuse("quantize_tokens_f16"); }
void run(const Product&, void*) { refuse("run"); }
void gather_tails(const Product&, size_t, float*, void*) { refuse("gather_tails"); }
void run_experts(const Group&, int, int, void*) { refuse("run_experts"); }
int run_length(const Group&, int, int64_t) { refuse("run_length"); }
int run_group(const Group&, int64_t, void*) { refuse("run_group"); }
bool tma_fits(int, int) { return false; }
void run_batch(const Batch&, void*) { refuse("run_batch"); }
void warm() {}
}  // namespace basalt::prefill::fp4
