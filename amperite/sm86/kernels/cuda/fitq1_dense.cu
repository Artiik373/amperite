// amperite/sm86/kernels/cuda/fitq1_dense.cu
// FITQ 1.0 rotated dense matrices: the input rotation, then the shared 128-row blocks of fitq1_core.cuh.
#include "fitq1_core.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>

namespace basalt::kernels {
namespace {

using namespace basalt::kernels::fitq1;

constexpr int kTok = 32;       // tokens of a block

__device__ __forceinline__ float read_act(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float read_act(const uint16_t* p, int i) {   // FP16
    return __half2float(reinterpret_cast<const __half*>(p)[i]);
}

// Q8_1 columns: blocks of 32 int8 values under an FP16 step (and the FP16 sum).
struct Q81 {
    __half step, sum;
    int8_t q[32];
};
__device__ __forceinline__ float read_act(const Q81* p, int i) {
    return __half2float(p[i / 32].step) * static_cast<float>(p[i / 32].q[i % 32]);
}

template <class X>
__global__ void __launch_bounds__(kPrepT) prep_kernel(Fitq1Dense m, const X* x, int64_t ldx, float norm, int8_t* a,
                                                      float* scale, int32_t* sum) {
    __shared__ float v[kMaxIn];
    __shared__ unsigned int peak;
    __shared__ int total;
    const int t = blockIdx.x;
    const X* row = x + static_cast<int64_t>(t) * ldx;
    prep_row([&](int i) { return read_act(row, m.in_perm ? m.in_perm[i] : i); }, m.in_signs, m.cols, m.rot_in, norm,
             a + static_cast<int64_t>(t) * m.cols, v, &peak, &total, scale + t, sum + t);
}

// NT: n8 tiles of tokens (1 or 4).
template <int CODE, int NT>
__global__ void __launch_bounds__(kBlockT) dense_kernel(Fitq1Dense m, const int8_t* a, const float* scale,
                                                        const int32_t* sum, float* y, int64_t ldy, int T, float norm) {
    __shared__ BlockSmem<NT> s;
    const int r0 = blockIdx.x * kRows, t0 = blockIdx.y * 8 * NT, n = T - t0;
    block_sums<CODE, NT>(m.data, m.rows, m.cols, r0, a + static_cast<int64_t>(t0) * m.cols, n, s);
    block_values<NT>(s, m.rows, r0, m.s_row, m.out_signs, m.rot_out, m.unit, kCode[CODE].c256, scale + t0, sum + t0, n, norm);
    const int rows = min(kRows, m.rows - r0);
    for (int b = threadIdx.x; b < rows * 8 * NT; b += kBlockT) {
        const int col = b % (8 * NT), r = r0 + b / (8 * NT), tok = t0 + col;
        if (tok >= T) continue;
        y[static_cast<int64_t>(tok) * ldy + (m.out_perm ? m.out_perm[r] : r)] = s.out[b / (8 * NT)][col];
    }
}

// A block of 32 lanes a row of `cols` bytes (a multiple of 32) and its fp16 scale.
__global__ void gather_kernel(const uint8_t* data, const uint16_t* s_row, uint8_t* to, uint16_t* to_s,
                              const int32_t* ids, int cols, int64_t n) {
    for (int64_t k = blockIdx.x * blockDim.y + threadIdx.y; k < n; k += static_cast<int64_t>(gridDim.x) * blockDim.y) {
        const int64_t r = ids[k];
        const uint4* from = reinterpret_cast<const uint4*>(data + r * cols);
        uint4* out = reinterpret_cast<uint4*>(to + k * cols);
        for (int i = threadIdx.x; i < cols / 16; i += 32) out[i] = from[i];
        if (threadIdx.x == 0) to_s[k] = s_row[r];
    }
}

void launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

bool pow2(int v) { return v > 0 && (v & (v - 1)) == 0; }

void check(const Fitq1Dense& m) {
    // a plain8 matrix without output rotation may end mid tile: its storage is padded to whole tiles
    const bool mid = m.code == kPlain8 && m.rot_out == 1;
    if (m.cols <= 0 || m.cols % 32 || m.cols > kMaxIn || m.rows <= 0 || (!mid && m.rows % 16) || !pow2(m.rot_in) ||
        m.cols % m.rot_in || !pow2(m.rot_out) || m.rot_out > kRows || m.rows % m.rot_out || m.code < 0 ||
        m.code > kPlain8) {
        basalt::log::error("basalt", "fitq1 dense: unsupported matrix %d x %d, code %d, rotations %d / %d", m.rows, m.cols,
                           m.code, m.rot_in, m.rot_out);
        std::exit(1);
    }
}

float had_norm(int block) { return 1.f / std::sqrt(static_cast<float>(block)); }

template <class X>
void prep(const Fitq1Dense& m, const X* x, int64_t ldx, int T, int8_t* a, float* scale, int32_t* sum, void* stream) {
    check(m);
    if (T <= 0) return;
    prep_kernel<X><<<T, kPrepT, 0, static_cast<cudaStream_t>(stream)>>>(m, x, ldx, had_norm(m.rot_in), a, scale, sum);
    launched("fitq1 prep");
}

template <int CODE>
void launch(const Fitq1Dense& m, const int8_t* a, const float* scale, const int32_t* sum, float* y, int64_t ldy, int T,
            cudaStream_t s) {
    const dim3 blocks((m.rows + kRows - 1) / kRows);
    if (T <= 8) {
        dense_kernel<CODE, 1><<<blocks, kBlockT, 0, s>>>(m, a, scale, sum, y, ldy, T, had_norm(m.rot_out));
    } else {
        dense_kernel<CODE, kTok / 8><<<dim3(blocks.x, (T + kTok - 1) / kTok), kBlockT, 0, s>>>(m, a, scale, sum, y, ldy, T,
                                                                                          had_norm(m.rot_out));
    }
    launched("fitq1 dense");
}

constexpr int kCols = 64;   // the columns one pass of fitq1_mmvq takes

// A registered record and the scratch of its Q8_1 products: int8 activations, scales, sums of kCols columns.  Held from
// the load on, so a captured graph allocates nothing.  A matrix takes one product at a time.
struct Entry {
    Fitq1Dense m;
    uint8_t* scratch = nullptr;
};
size_t act_bytes(int cols) { return static_cast<size_t>(kCols) * cols; }
std::mutex g_mu;
std::map<const void*, Entry> g_records;

const Entry& entry_of(const void* dev) {
    const std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_records.find(dev);
    if (it == g_records.end()) {
        basalt::log::error("basalt", "fitq1 dense: a matrix that was not registered");
        std::exit(1);
    }
    return it->second;   // map nodes do not move
}

}  // namespace

bool fitq1_read_head(const char* path, uint64_t off, fitq1::Record& r) {
    char head[32];
    std::ifstream f(path, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(off));
    return f.read(head, sizeof head) && fitq1::read_record(head, r);
}

namespace {

void add(const void* dev, const Fitq1Dense& m) {
    const std::lock_guard<std::mutex> lock(g_mu);
    Entry& e = g_records[dev];
    const size_t bytes = act_bytes(m.cols) + 8 * kCols;
    cudaFree(e.scratch);   // an address registered again
    if (cudaMalloc(reinterpret_cast<void**>(&e.scratch), bytes) != cudaSuccess) {
        basalt::log::error("basalt", "fitq1 dense: %zu B of scratch: %s", bytes, cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    e.m = m;
}

// The record layout of a subset of `head`: n rows in storage padded to whole tiles.
Record sub_layout(const Fitq1Dense& head, int64_t n) {
    if (head.code != kPlain8 || head.rot_out != 1 || head.in_perm || head.out_perm) {
        basalt::log::error("basalt", "fitq1 dense: a row subset needs a plain8 matrix without output rotation");
        std::exit(1);
    }
    const uint32_t w[8] = {kRecordMagic, static_cast<uint32_t>(kPlain8), static_cast<uint32_t>((n + 15) / 16 * 16),
                           static_cast<uint32_t>(head.cols), static_cast<uint32_t>(head.rot_in), 1u, 0x3F800000u, 0u};
    Record r;
    parse_record(w, r);
    return r;
}

}  // namespace

size_t fitq1_sub_bytes(const void* head, int64_t n) { return sub_layout(fitq1_dense_of(head), n).bytes; }

void fitq1_sub_build(const void* head, void* sub, int64_t n) {
    const Fitq1Dense& h = fitq1_dense_of(head);
    const Record r = sub_layout(h, n);
    uint8_t* b = static_cast<uint8_t*>(sub);
    if (cudaMemset(b, 0, r.bytes) != cudaSuccess ||
        cudaMemcpy(b + r.in_signs, h.in_signs, static_cast<size_t>(h.cols) / 8, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        basalt::log::error("basalt", "fitq1 dense: row subset: %s", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    Fitq1Dense m = h;
    m.rows = static_cast<int>(n);
    m.s_row = reinterpret_cast<const uint16_t*>(b + r.s_row);
    m.in_signs = reinterpret_cast<const uint32_t*>(b + r.in_signs);
    m.data = b + r.data;
    add(sub, m);
}

void fitq1_sub_rows(const void* head, void* sub, const int32_t* ids, int64_t at, int64_t n, void* stream) {
    if (n <= 0) return;
    const Fitq1Dense& h = fitq1_dense_of(head);
    const Fitq1Dense& m = fitq1_dense_of(sub);
    uint8_t* to = static_cast<uint8_t*>(const_cast<void*>(m.data)) + at * h.cols;
    const int blocks = static_cast<int>(std::min<int64_t>((n + 7) / 8, 4096));
    gather_kernel<<<blocks, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(h.data), h.s_row, to, const_cast<uint16_t*>(m.s_row) + at, ids, h.cols, n);
    launched("fitq1 row subset");
}

void fitq1_register(const void* dev, const fitq1::Record& r) {
    const uint8_t* b = static_cast<const uint8_t*>(dev);
    Fitq1Dense m;
    m.code = r.code;
    m.rows = r.rows;
    m.cols = r.cols;
    m.rot_in = r.rot_in;
    m.rot_out = r.rot_out;
    m.unit = r.unit;
    m.s_row = reinterpret_cast<const uint16_t*>(b + r.s_row);
    m.in_signs = reinterpret_cast<const uint32_t*>(b + r.in_signs);
    m.out_signs = r.rot_out > 1 ? reinterpret_cast<const uint32_t*>(b + r.out_signs) : nullptr;
    m.data = b + r.data;
    m.in_perm = r.in_perm ? reinterpret_cast<const int32_t*>(b + r.in_perm) : nullptr;
    m.out_perm = r.out_perm ? reinterpret_cast<const int32_t*>(b + r.out_perm) : nullptr;
    add(dev, m);
}

const Fitq1Dense& fitq1_dense_of(const void* dev) { return entry_of(dev).m; }

void fitq1_mmvq(const void* dev, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const Entry& e = entry_of(dev);
    Fitq1Dense m = e.m;
    // a leading part of the rows: whole rows as stored, so only without the output rotation (the draft head's tiers)
    if (n_out > 0 && n_out < m.rows && m.rot_out == 1 && (m.code == kPlain8 || n_out % 16 == 0)) m.rows = n_out;
    if (m.cols != n_in || m.rows != n_out) {
        basalt::log::error("basalt", "fitq1 dense: a %d x %d record used as %d x %d", m.rows, m.cols, n_out, n_in);
        std::exit(1);
    }
    int8_t* a = reinterpret_cast<int8_t*>(e.scratch);
    float* scale = reinterpret_cast<float*>(e.scratch + act_bytes(m.cols));
    int32_t* sum = reinterpret_cast<int32_t*>(scale + kCols);
    for (int c0 = 0; c0 < ncols; c0 += kCols) {
        const int n = std::min(kCols, ncols - c0);
        prep(m, static_cast<const Q81*>(x_q8_1) + static_cast<size_t>(c0) * (n_in / 32), n_in / 32, n, a, scale, sum, stream);
        fitq1_dense_gpu(m, a, scale, sum, y + static_cast<size_t>(c0) * n_out, n_out, n, stream);
    }
}

void fitq1_prep_gpu(const Fitq1Dense& m, const float* x, int64_t ldx, int T, int8_t* a, float* scale, int32_t* sum,
                    void* stream) {
    prep(m, x, ldx, T, a, scale, sum, stream);
}

void fitq1_prep_gpu(const Fitq1Dense& m, const uint16_t* x, int64_t ldx, int T, int8_t* a, float* scale, int32_t* sum,
                    void* stream) {
    prep(m, x, ldx, T, a, scale, sum, stream);
}

void fitq1_dense_gpu(const Fitq1Dense& m, const int8_t* a, const float* scale, const int32_t* sum, float* y, int64_t ldy,
                     int T, void* stream) {
    check(m);
    if (T <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (m.code) {
    case kT2: launch<kT2>(m, a, scale, sum, y, ldy, T, s); break;
    case kT2P5: launch<kT2P5>(m, a, scale, sum, y, ldy, T, s); break;
    case kT3: launch<kT3>(m, a, scale, sum, y, ldy, T, s); break;
    case kT3P5: launch<kT3P5>(m, a, scale, sum, y, ldy, T, s); break;
    case kT4: launch<kT4>(m, a, scale, sum, y, ldy, T, s); break;
    case kT5: launch<kT5>(m, a, scale, sum, y, ldy, T, s); break;
    case kT6: launch<kT6>(m, a, scale, sum, y, ldy, T, s); break;
    default: launch<kPlain8>(m, a, scale, sum, y, ldy, T, s); break;
    }
}

}  // namespace basalt::kernels
