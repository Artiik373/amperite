// amperite/sm86/kernels/cuda/fitq1_expert.cu
// FITQ 1.0 routed experts: every group's gate_up record over its entries' activations, the SwiGLU into the down
// record's input rotation, and the down record.  A record is read on the device, so experts of one layer may differ in
// code.  The activations are fp32 (grouped) or FP16 rows (one expert), rounded to int8 per record.
#include "fitq1_core.cuh"
#include "basalt/kernels/fitq1_blob.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

using namespace basalt::kernels::fitq1;

// The groups of a call: the device tables, or (ptr null) up to kFitq1Batch blobs listed by the caller, group g over
// entries [list_lo[g], list_lo[g + 1]), entry e reading and writing row e.
struct Groups {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* ent_dst = nullptr;
    const int32_t* ent_tok = nullptr;
    int list_n = 0;
    int list_lo[kFitq1Batch + 1] = {};
    const void* list_blob[kFitq1Batch] = {};
    __device__ int count() const { return ptr ? *n_groups : list_n; }
    __device__ int lo(int g) const { return ptr ? start[g] : list_lo[g]; }
    __device__ int hi(int g) const { return ptr ? start[g + 1] : list_lo[g + 1]; }
    __device__ const uint8_t* blob(int g) const {
        return static_cast<const uint8_t*>(ptr ? reinterpret_cast<const void*>(ptr[g]) : list_blob[g]);
    }
    __device__ int tok(int e) const { return ptr ? ent_tok[e] : e; }
    __device__ int dst(int e) const { return ptr ? ent_dst[e] : e; }
};

struct Bufs {
    const void* x;      // the token rows
    float* gu;          // [entry][2 n_ff]
    int8_t* xa;         // [entry][n_embd]: the gate/up record's input
    int8_t* ha;         // [entry][n_ff]: the down record's input
    float *xs, *hs;     // scales
    int32_t *xn, *hn;   // sums
    float* out;         // [row][n_embd]
};

__device__ __forceinline__ float read_act(const float* p) { return *p; }
__device__ __forceinline__ float read_act(const __half* p) { return __half2float(*p); }

// The record at p: its parts.  The down record follows the gate_up record.
__device__ __forceinline__ Record record_at(const uint8_t* p) {
    Record r;
    parse_record(reinterpret_cast<const uint32_t*>(p), r);
    return r;
}

__device__ __forceinline__ float swiglu(float g, float u, float limit) {
    if (limit > 0.f) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
    }
    return (g / (1.f + expf(-g))) * u;
}

// A block an entry: its activation for one record.  DOWN reads the SwiGLU of the entry's gate and up rows.
template <bool DOWN, class X>
__global__ void __launch_bounds__(kPrepT) expert_prep_kernel(Groups G, Bufs b, int n_embd, int n_ff, float limit) {
    __shared__ float v[kMaxIn];
    __shared__ unsigned int peak;
    __shared__ int total;
    const int e = blockIdx.x, ng = G.count();
    if (ng <= 0 || e < G.lo(0) || e >= G.hi(ng - 1)) return;
    int g = 0;
    for (int hi = ng - 1; g < hi;) {   // the group with lo(g) <= e < hi(g)
        const int mid = (g + hi) / 2;
        if (e < G.hi(mid)) hi = mid;
        else g = mid + 1;
    }
    const uint8_t* p = G.blob(g);
    Record r = record_at(p);
    if (DOWN) {
        p += r.bytes;
        r = record_at(p);
    }
    const uint32_t* signs = reinterpret_cast<const uint32_t*>(p + r.in_signs);
    const float norm = 1.f / sqrtf(static_cast<float>(r.rot_in));   // the host's rounding
    if constexpr (DOWN) {
        const float* gu = b.gu + static_cast<int64_t>(e) * 2 * n_ff;
        prep_row([&](int i) { return swiglu(gu[i], gu[n_ff + i], limit); }, signs, n_ff, r.rot_in, norm,
                 b.ha + static_cast<int64_t>(e) * n_ff, v, &peak, &total, b.hs + e, b.hn + e);
    } else {
        const X* row = static_cast<const X*>(b.x) + static_cast<int64_t>(G.tok(e)) * n_embd;
        prep_row([&](int i) { return read_act(row + i); }, signs, n_embd, r.rot_in, norm,
                 b.xa + static_cast<int64_t>(e) * n_embd, v, &peak, &total, b.xs + e, b.xn + e);
    }
}

template <int CODE, bool DOWN, int NT>
__device__ __forceinline__ void record_block(const Groups& G, const Bufs& b, const uint8_t* p, const Record& r, int t0,
                                             int n, int n_embd, int n_ff, BlockSmem<NT>& s) {
    const int cols = DOWN ? n_ff : n_embd;
    const int r0 = blockIdx.x * kRows;
    const int8_t* a = (DOWN ? b.ha : b.xa) + static_cast<int64_t>(t0) * cols;
    block_sums<CODE, NT>(p + r.data, r.rows, cols, r0, a, n, s);
    block_values<NT>(s, r.rows, r0, reinterpret_cast<const uint16_t*>(p + r.s_row),
                     reinterpret_cast<const uint32_t*>(p + r.out_signs), r.rot_out, r.unit, kCode[CODE].c256,
                     (DOWN ? b.hs : b.xs) + t0, (DOWN ? b.hn : b.xn) + t0, n, 1.f / sqrtf(static_cast<float>(r.rot_out)));
    const int rows = min(kRows, r.rows - r0);
    for (int i = threadIdx.x; i < rows * 8 * NT; i += kBlockT) {
        const int col = i % (8 * NT), row = i / (8 * NT);
        if (col >= n) continue;
        const float f = s.out[row][col];
        if (DOWN) b.out[static_cast<int64_t>(G.dst(t0 + col)) * n_embd + r0 + row] = f;
        else b.gu[static_cast<int64_t>(t0 + col) * 2 * n_ff + r0 + row] = f;
    }
    __syncthreads();
}

// x: a 128-row block; y: groups, strided; z: a group's chunks of 8 NT entries, strided.
template <bool DOWN, int NT>
__global__ void __launch_bounds__(kBlockT) expert_kernel(Groups G, Bufs b, int n_embd, int n_ff) {
    __shared__ BlockSmem<NT> s;
    const int ng = G.count();
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* p = G.blob(g);
        Record r = record_at(p);
        if (DOWN) {
            p += r.bytes;
            r = record_at(p);
        }
        if (static_cast<int>(blockIdx.x) * kRows >= r.rows) continue;
        const int hi = G.hi(g);
        for (int t0 = G.lo(g) + static_cast<int>(blockIdx.z) * 8 * NT; t0 < hi; t0 += static_cast<int>(gridDim.z) * 8 * NT) {
            const int n = hi - t0;
            switch (r.code) {
            case kT2: record_block<kT2, DOWN, NT>(G, b, p, r, t0, n, n_embd, n_ff, s); break;
            case kT2P5: record_block<kT2P5, DOWN, NT>(G, b, p, r, t0, n, n_embd, n_ff, s); break;
            case kT3: record_block<kT3, DOWN, NT>(G, b, p, r, t0, n, n_embd, n_ff, s); break;
            case kT3P5: record_block<kT3P5, DOWN, NT>(G, b, p, r, t0, n, n_embd, n_ff, s); break;
            case kT4: record_block<kT4, DOWN, NT>(G, b, p, r, t0, n, n_embd, n_ff, s); break;
            case kT5: record_block<kT5, DOWN, NT>(G, b, p, r, t0, n, n_embd, n_ff, s); break;
            default: record_block<kT6, DOWN, NT>(G, b, p, r, t0, n, n_embd, n_ff, s); break;
            }
        }
    }
}

void launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_shape(int64_t n_embd, int64_t n_ff) {
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kRows || n_ff % kRows || n_embd > kMaxIn || n_ff > kMaxIn) {
        basalt::log::error("basalt", "fitq1 experts: unsupported geometry %lld x %lld", static_cast<long long>(n_embd),
                           static_cast<long long>(n_ff));
        std::exit(1);
    }
}

template <bool DOWN, int NT>
void matrix_pass(const Groups& G, const Bufs& b, int64_t n_embd, int64_t n_ff, int64_t gy, int64_t per_group, cudaStream_t s) {
    const int64_t rows = DOWN ? n_embd : 2 * n_ff;
    const int64_t gz = std::clamp<int64_t>((per_group + 8 * NT - 1) / (8 * NT), 1, 64);
    const dim3 grid(static_cast<unsigned>((rows + kRows - 1) / kRows), static_cast<unsigned>(gy), static_cast<unsigned>(gz));
    expert_kernel<DOWN, NT><<<grid, kBlockT, 0, s>>>(G, b, static_cast<int>(n_embd), static_cast<int>(n_ff));
    launched(DOWN ? "fitq1 experts, down" : "fitq1 experts, gate/up");
}

// per_group: the entries a group usually has; it sets the token width of a block
template <class X>
void run(const Groups& G, const Bufs& b, int64_t n_embd, int64_t n_ff, float limit, int64_t entries, int64_t gy,
         int64_t per_group, cudaStream_t s) {
    const unsigned n = static_cast<unsigned>(entries);
    expert_prep_kernel<false, X><<<n, kPrepT, 0, s>>>(G, b, static_cast<int>(n_embd), static_cast<int>(n_ff), limit);
    launched("fitq1 experts, input");
    if (per_group <= 8) matrix_pass<false, 1>(G, b, n_embd, n_ff, gy, per_group, s);
    else matrix_pass<false, 4>(G, b, n_embd, n_ff, gy, per_group, s);
    expert_prep_kernel<true, X><<<n, kPrepT, 0, s>>>(G, b, static_cast<int>(n_embd), static_cast<int>(n_ff), limit);
    launched("fitq1 experts, swiglu");
    if (per_group <= 8) matrix_pass<true, 1>(G, b, n_embd, n_ff, gy, per_group, s);
    else matrix_pass<true, 4>(G, b, n_embd, n_ff, gy, per_group, s);
}

size_t al256(size_t n) { return (n + 255) / 256 * 256; }

}  // namespace

size_t fitq1_expert_scratch_bytes(int64_t entries, int64_t n_embd, int64_t n_ff) noexcept {
    const size_t c = static_cast<size_t>(entries);
    return al256(c * 2 * static_cast<size_t>(n_ff) * 4) + al256(c * static_cast<size_t>(n_embd)) +
           al256(c * static_cast<size_t>(n_ff)) + 4 * al256(c * 4);
}

void fitq1_expert_grouped(int64_t n_embd, int64_t n_ff, float swiglu_limit, const unsigned long long* grp_ptr,
                          const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                          const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x, void* scratch,
                          float* out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    check_shape(n_embd, n_ff);
    const size_t c = static_cast<size_t>(cap_entries);
    uint8_t* p = static_cast<uint8_t*>(scratch);
    auto take = [&](size_t n) { uint8_t* q = p; p += al256(n); return q; };
    Bufs b;
    b.x = x;
    b.gu = reinterpret_cast<float*>(take(c * 2 * static_cast<size_t>(n_ff) * 4));
    b.xa = reinterpret_cast<int8_t*>(take(c * static_cast<size_t>(n_embd)));
    b.ha = reinterpret_cast<int8_t*>(take(c * static_cast<size_t>(n_ff)));
    b.xs = reinterpret_cast<float*>(take(c * 4));
    b.hs = reinterpret_cast<float*>(take(c * 4));
    b.xn = reinterpret_cast<int32_t*>(take(c * 4));
    b.hn = reinterpret_cast<int32_t*>(take(c * 4));
    b.out = out;
    Groups G;
    G.ptr = grp_ptr;
    G.start = grp_start;
    G.n_groups = n_groups;
    G.ent_dst = ent_dst;
    G.ent_tok = ent_tok;
    const int64_t gy = std::min<int64_t>(grid_groups > 0 && grid_groups < cap_groups ? grid_groups : cap_groups, 65535);
    run<float>(G, b, n_embd, n_ff, swiglu_limit, cap_entries, gy, (cap_entries + cap_groups - 1) / cap_groups,
               static_cast<cudaStream_t>(stream));
}

void fitq1_expert_rows(const void* const* blobs, const int* rows, int count, int64_t n_embd, int64_t n_ff,
                       float swiglu_limit, const uint16_t* x, float* gu, void* act, void* h, float* out, void* stream) {
    if (count <= 0) return;
    check_shape(n_embd, n_ff);
    if (count > kFitq1Batch) {
        basalt::log::error("basalt", "fitq1 experts: %d blobs in one call, at most %d", count, kFitq1Batch);
        std::exit(1);
    }
    Groups G;
    G.list_n = count;
    for (int g = 0; g < count; ++g) {
        G.list_blob[g] = blobs[g];
        G.list_lo[g + 1] = G.list_lo[g] + rows[g];
    }
    const int n = G.list_lo[count];
    if (n <= 0) return;
    Bufs b;
    b.x = x;
    b.gu = gu;
    b.xa = static_cast<int8_t*>(act);
    b.xs = reinterpret_cast<float*>(b.xa + static_cast<size_t>(n) * n_embd);
    b.xn = reinterpret_cast<int32_t*>(b.xs + n);
    b.ha = static_cast<int8_t*>(h);
    b.hs = reinterpret_cast<float*>(b.ha + static_cast<size_t>(n) * n_ff);
    b.hn = reinterpret_cast<int32_t*>(b.hs + n);
    b.out = out;
    run<__half>(G, b, n_embd, n_ff, swiglu_limit, n, count, (n + count - 1) / count, static_cast<cudaStream_t>(stream));
}

}  // namespace basalt::kernels
