// amperite/sm86/models/mistral5/cpu_experts.cpp - AVX2+FMA multi-threaded planar MXFP4 expert engine for Mistral 5.
#include "basalt/models/mistral5/cpu_experts.hpp"
#include "basalt/models/mistral5/cpu_experts_vnni.hpp"
#include "basalt/models/mistral5/numerics.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace basalt::models::mistral5 {
namespace {

constexpr int kW1RowsPerTask = 64;   // 4096 / 64 = 64 tasks/expert
constexpr int kW2RowsPerTask = 16;   // 768 / 16 = 48 tasks/expert

inline void cpu_pause() {
#if defined(__AVX2__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

struct E8M0HalfTable {
    float v[256];
    E8M0HalfTable() {
        for (int i = 0; i < 256; ++i) v[i] = e8m0_decode((uint8_t) i) * 0.5f;
    }
};
const E8M0HalfTable kE8M0Half;

// Branchless [7/6] Pade approximant for x > 0 (max abs error < 1e-4 vs std::tanh).
inline float fast_tanh_pos(float x) {
    if (x >= 4.97f) return 1.0f;
    const float x2 = x * x;
    const float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    const float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return num / den;
}

// Pre-split x[0..cols-1] into even and odd elements so planar MXFP4 lo/hi nibbles multiply without deinterleaving weights.
inline void split_even_odd(const float* x, float* xe, float* xo, int cols) {
    const int half = cols >> 1;
    for (int i = 0; i < half; ++i) {
        xe[i] = x[2 * i];
        xo[i] = x[2 * i + 1];
    }
}

#if defined(__AVX2__)
inline float hsum256(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

template <int NT>
inline void row_dot_mxfp4_avx2(const uint8_t* qs_row, const uint8_t* sc_row, int cols,
                               const float* const* xe, const float* const* xo, float* out) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int units = cols >> 5;

    __m256 total[NT];
    for (int t = 0; t < NT; ++t) total[t] = _mm256_setzero_ps();

    for (int u = 0; u < units; ++u) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs_row + (size_t) u * 16));
        const __m128i we_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask0f));
        const __m128i wo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
        const __m256 sv = _mm256_set1_ps(kE8M0Half.v[sc_row[u]]);
        const int off = u * 16;

        __m256 acc[NT];
        const __m256 we0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_i8));
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_mul_ps(we0, _mm256_loadu_ps(xe[t] + off));
        const __m256 we1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(we_i8, 8)));
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(we1, _mm256_loadu_ps(xe[t] + off + 8), acc[t]);
        const __m256 wo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_i8));
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(wo0, _mm256_loadu_ps(xo[t] + off), acc[t]);
        const __m256 wo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wo_i8, 8)));
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm256_fmadd_ps(wo1, _mm256_loadu_ps(xo[t] + off + 8), acc[t]);
            total[t] = _mm256_fmadd_ps(sv, acc[t], total[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum256(total[t]);
}

// Two-row unrolled dot product for NT == 1: shares xe/xo L1 loads and doubles FMA ILP.
inline void row2_dot_mxfp4_avx2_nt1(const uint8_t* qs0, const uint8_t* sc0, const uint8_t* qs1, const uint8_t* sc1,
                                    int cols, const float* xe, const float* xo, float& out0, float& out1) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int units = cols >> 5;

    __m256 tot0 = _mm256_setzero_ps();
    __m256 tot1 = _mm256_setzero_ps();

    for (int u = 0; u < units; ++u) {
        const int off = u * 16;
        const __m256 xe0 = _mm256_loadu_ps(xe + off);
        const __m256 xe1 = _mm256_loadu_ps(xe + off + 8);
        const __m256 xo0 = _mm256_loadu_ps(xo + off);
        const __m256 xo1 = _mm256_loadu_ps(xo + off + 8);

        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + (size_t) u * 16));
        const __m128i we0_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask0f));
        const __m128i wo0_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f));
        const __m256 sv0 = _mm256_set1_ps(kE8M0Half.v[sc0[u]]);

        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + (size_t) u * 16));
        const __m128i we1_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask0f));
        const __m128i wo1_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f));
        const __m256 sv1 = _mm256_set1_ps(kE8M0Half.v[sc1[u]]);

        __m256 a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we0_i8)), xe0);
        __m256 a1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we1_i8)), xe0);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(we0_i8, 8))), xe1, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(we1_i8, 8))), xe1, a1);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo0_i8)), xo0, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo1_i8)), xo0, a1);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wo0_i8, 8))), xo1, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wo1_i8, 8))), xo1, a1);

        tot0 = _mm256_fmadd_ps(sv0, a0, tot0);
        tot1 = _mm256_fmadd_ps(sv1, a1, tot1);
    }
    out0 = hsum256(tot0);
    out1 = hsum256(tot1);
}

// Two rows x two tokens: shares the activation vectors across both rows and keeps the per-(row, token) sum order.
inline void row2_dot_mxfp4_avx2_nt2(const uint8_t* qs0, const uint8_t* sc0, const uint8_t* qs1, const uint8_t* sc1,
                                    int cols, const float* xe0_p, const float* xo0_p, const float* xe1_p,
                                    const float* xo1_p, float out0[2], float out1[2]) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int units = cols >> 5;

    __m256 t00 = _mm256_setzero_ps(), t01 = _mm256_setzero_ps();
    __m256 t10 = _mm256_setzero_ps(), t11 = _mm256_setzero_ps();
    for (int u = 0; u < units; ++u) {
        const int off = u * 16;
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + (size_t) u * 16));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + (size_t) u * 16));
        const __m128i we0 = _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask0f));
        const __m128i we1 = _mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask0f));

        const __m256 xe00 = _mm256_loadu_ps(xe0_p + off);
        const __m256 xe10 = _mm256_loadu_ps(xe1_p + off);
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we0));
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we1));
        __m256 a00 = _mm256_mul_ps(w0, xe00), a01 = _mm256_mul_ps(w0, xe10);
        __m256 a10 = _mm256_mul_ps(w1, xe00), a11 = _mm256_mul_ps(w1, xe10);

        const __m256 xe01 = _mm256_loadu_ps(xe0_p + off + 8);
        const __m256 xe11 = _mm256_loadu_ps(xe1_p + off + 8);
        w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(we0, 8)));
        w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(we1, 8)));
        a00 = _mm256_fmadd_ps(w0, xe01, a00);
        a01 = _mm256_fmadd_ps(w0, xe11, a01);
        a10 = _mm256_fmadd_ps(w1, xe01, a10);
        a11 = _mm256_fmadd_ps(w1, xe11, a11);

        const __m128i wo0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f));
        const __m128i wo1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f));
        const __m256 xo00 = _mm256_loadu_ps(xo0_p + off);
        const __m256 xo10 = _mm256_loadu_ps(xo1_p + off);
        w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo0));
        w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo1));
        a00 = _mm256_fmadd_ps(w0, xo00, a00);
        a01 = _mm256_fmadd_ps(w0, xo10, a01);
        a10 = _mm256_fmadd_ps(w1, xo00, a10);
        a11 = _mm256_fmadd_ps(w1, xo10, a11);

        const __m256 xo01 = _mm256_loadu_ps(xo0_p + off + 8);
        const __m256 xo11 = _mm256_loadu_ps(xo1_p + off + 8);
        w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wo0, 8)));
        w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wo1, 8)));
        a00 = _mm256_fmadd_ps(w0, xo01, a00);
        a01 = _mm256_fmadd_ps(w0, xo11, a01);
        a10 = _mm256_fmadd_ps(w1, xo01, a10);
        a11 = _mm256_fmadd_ps(w1, xo11, a11);

        const __m256 sv0 = _mm256_set1_ps(kE8M0Half.v[sc0[u]]);
        const __m256 sv1 = _mm256_set1_ps(kE8M0Half.v[sc1[u]]);
        t00 = _mm256_fmadd_ps(sv0, a00, t00);
        t01 = _mm256_fmadd_ps(sv0, a01, t01);
        t10 = _mm256_fmadd_ps(sv1, a10, t10);
        t11 = _mm256_fmadd_ps(sv1, a11, t11);
    }
    out0[0] = hsum256(t00);
    out0[1] = hsum256(t01);
    out1[0] = hsum256(t10);
    out1[1] = hsum256(t11);
}

inline void row_dot_dispatch(const uint8_t* qs_row, const uint8_t* sc_row, int cols, int nt,
                             const float* const* xe, const float* const* xo, float* out) {
    switch (nt) {
        case 1: row_dot_mxfp4_avx2<1>(qs_row, sc_row, cols, xe, xo, out); return;
        case 2: row_dot_mxfp4_avx2<2>(qs_row, sc_row, cols, xe, xo, out); return;
        case 3: row_dot_mxfp4_avx2<3>(qs_row, sc_row, cols, xe, xo, out); return;
        case 4: row_dot_mxfp4_avx2<4>(qs_row, sc_row, cols, xe, xo, out); return;
        default:
            for (int base = 0; base < nt; base += 4) {
                const int rem = std::min(4, nt - base);
                row_dot_dispatch(qs_row, sc_row, cols, rem, xe + base, xo + base, out + base);
            }
            return;
    }
}
#else
inline void row_dot_dispatch(const uint8_t* qs_row, const uint8_t* sc_row, int cols, int nt,
                             const float* const* xe, const float* const* xo, float* out) {
    static constexpr float kLut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, 0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
    };
    const int units = cols >> 5;
    for (int t = 0; t < nt; ++t) {
        double sum = 0.0;
        for (int u = 0; u < units; ++u) {
            const float sc = e8m0_decode(sc_row[u]);
            const uint8_t* qp = qs_row + (size_t) u * 16;
            const float* pe = xe[t] + u * 16;
            const float* po = xo[t] + u * 16;
            double acc = 0.0;
            for (int i = 0; i < 16; ++i) {
                acc += (double) kLut[qp[i] & 0xF] * pe[i] + (double) kLut[qp[i] >> 4] * po[i];
            }
            sum += (double) sc * acc;
        }
        out[t] = (float) sum;
    }
}
#endif

}  // namespace

struct CpuExpertPool::Impl {
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::atomic<bool> stop{false};

    // 16-slot epoch ring isolates consecutive batches; per-job w1->w2 handoff eliminates the global barrier between w1 and w2.
    static constexpr int kRingSize = 16;
    static constexpr int kRingMask = kRingSize - 1;
    struct alignas(64) BatchSlot {
        std::atomic<uint64_t> tag{0};
        std::atomic<int> users{0};
        std::atomic<int> w1_next{0};
        std::atomic<int> ready_alloc{0};
        std::atomic<int> done_tasks{0};
        int mode = 0;       // 0 = pipelined w1->w2, 1 = parallel copy_blobs
        int w1_total = 0;
        int total_tasks = 0;
    };
    BatchSlot ring[kRingSize];
    std::mutex mu;
    std::condition_variable cv_work;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> sleeping_workers{0};
    std::atomic<bool> active{false};

    // Per-job pipelining state for the active batch (resized lazily).
    int job_cap = 0;
    std::unique_ptr<std::atomic<int>[]> w1_rem;
    std::unique_ptr<std::atomic<int>[]> w2_next;
    std::unique_ptr<std::atomic<int>[]> ready_jobs;

    // Active batch description.
    ExpertDims dims;
    const CpuExpertJob* jobs = nullptr;
    int n_jobs = 0;
    int n_tokens = 0;
    float* out_accum = nullptr;
    bool native = false;
    kernels::cpu::NativeFmt nfmt;
    std::vector<uint8_t> n_act;      // [n_tokens][nfmt.act_bytes]
    std::vector<uint8_t> n_hq;       // [total_pairs][nfmt.h_bytes]
    std::vector<float> n_h;          // [total_pairs][nfmt.n_ff]
    std::vector<int> n_pair_off;     // [n_jobs + 1]

    // Active parallel copy_blobs description (mode == 1).
    uint8_t* const* copy_dsts = nullptr;
    const uint8_t* const* copy_srcs = nullptr;
    size_t copy_bytes = 0;

    // Pre-split inputs [n_tokens][latent/2] and intermediates [n_jobs][kExpertGroupRows][ffn/2].
    std::vector<float> x_even, x_odd;
    std::vector<float> h_even, h_odd;
    // AVX-VNNI int16 quantized W2 inputs [pairs][ffn] and per-4-lane scales (NT <= 2 only).
    bool vnni = false;
    std::vector<int> vnni_off;
    std::vector<int16_t> h_vnni;
    std::vector<float> h_vscale;
    // Per-job outputs [n_jobs][kExpertGroupRows][latent], summed deterministically in wait().
    std::vector<float> y_job;
    int w1_chunks = 0;
    int w2_chunks = 0;
    uint64_t active_ep = 0;

    void ensure_job_cap(int need) {
        if (need <= job_cap) return;
        job_cap = std::max(need, 64);
        w1_rem = std::make_unique<std::atomic<int>[]>(job_cap);
        w2_next = std::make_unique<std::atomic<int>[]>(job_cap);
        ready_jobs = std::make_unique<std::atomic<int>[]>(job_cap);
    }

    void init_workers(int req) {
        ensure_job_cap(64);
        const int hc = (int) std::thread::hardware_concurrency();
        n_threads = req > 0 ? req : std::max(1, std::min(14, hc > 2 ? hc - 2 : 1));
        workers.reserve((size_t) (n_threads > 1 ? n_threads - 1 : 0));
        for (int i = 1; i < n_threads; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    ~Impl() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            epoch.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_work.notify_all();
        for (auto& w : workers)
            if (w.joinable()) w.join();
    }

    void run_w1_chunk(int j, int ch) {
        const CpuExpertJob& job = jobs[j];
        const int r0 = ch * kW1RowsPerTask;
        const int r1 = std::min(dims.ffn, r0 + kW1RowsPerTask);
        const int latent = dims.latent;
        const int ffn = dims.ffn;
        const float clamp = dims.clamp;
        const float inv_clamp = 1.0f / clamp;
        const int half_lat = latent >> 1;
        const int half_ffn = ffn >> 1;
        const int sc_stride = latent / 32;

        const uint8_t* qs1 = job.blob;
        const uint8_t* sc1 = qs1 + (size_t) ffn * half_lat;

        const float* xe[kExpertGroupRows];
        const float* xo[kExpertGroupRows];
        for (int rr = 0; rr < job.n; ++rr) {
            xe[rr] = x_even.data() + (size_t) job.tok[rr] * half_lat;
            xo[rr] = x_odd.data() + (size_t) job.tok[rr] * half_lat;
        }

        const size_t h_base = (size_t) j * kExpertGroupRows * half_ffn;
#if defined(__AVX2__)
        if (job.n == 1) {
            float* he = h_even.data() + h_base;
            float* ho = h_odd.data() + h_base;
            for (int r = r0; r < r1; r += 2) {
                float v0, v1;
                row2_dot_mxfp4_avx2_nt1(qs1 + (size_t) r * half_lat, sc1 + (size_t) r * sc_stride,
                                        qs1 + (size_t) (r + 1) * half_lat, sc1 + (size_t) (r + 1) * sc_stride,
                                        latent, xe[0], xo[0], v0, v1);
                if (v0 > 0.f) {
                    const float c = bf16r(clamp * fast_tanh_pos(bf16r(v0) * inv_clamp));
                    he[r >> 1] = bf16r(c * c);
                } else {
                    he[r >> 1] = 0.f;
                }
                if (v1 > 0.f) {
                    const float c = bf16r(clamp * fast_tanh_pos(bf16r(v1) * inv_clamp));
                    ho[r >> 1] = bf16r(c * c);
                } else {
                    ho[r >> 1] = 0.f;
                }
            }
            return;
        }
        if (job.n == 2) {
            float* he0 = h_even.data() + h_base;
            float* ho0 = h_odd.data() + h_base;
            float* he1 = he0 + half_ffn;
            float* ho1 = ho0 + half_ffn;
            for (int r = r0; r < r1; r += 2) {
                float v0[2], v1[2];
                row2_dot_mxfp4_avx2_nt2(qs1 + (size_t) r * half_lat, sc1 + (size_t) r * sc_stride,
                                        qs1 + (size_t) (r + 1) * half_lat, sc1 + (size_t) (r + 1) * sc_stride,
                                        latent, xe[0], xo[0], xe[1], xo[1], v0, v1);
                const int idx = r >> 1;
                if (v0[0] > 0.f) { const float c = bf16r(clamp * fast_tanh_pos(bf16r(v0[0]) * inv_clamp)); he0[idx] = bf16r(c * c); } else he0[idx] = 0.f;
                if (v0[1] > 0.f) { const float c = bf16r(clamp * fast_tanh_pos(bf16r(v0[1]) * inv_clamp)); he1[idx] = bf16r(c * c); } else he1[idx] = 0.f;
                if (v1[0] > 0.f) { const float c = bf16r(clamp * fast_tanh_pos(bf16r(v1[0]) * inv_clamp)); ho0[idx] = bf16r(c * c); } else ho0[idx] = 0.f;
                if (v1[1] > 0.f) { const float c = bf16r(clamp * fast_tanh_pos(bf16r(v1[1]) * inv_clamp)); ho1[idx] = bf16r(c * c); } else ho1[idx] = 0.f;
            }
            return;
        }
#endif
        float vals[kExpertGroupRows];
        for (int r = r0; r < r1; ++r) {
            row_dot_dispatch(qs1 + (size_t) r * half_lat, sc1 + (size_t) r * sc_stride, latent, job.n, xe, xo, vals);
            const int dst_i = r >> 1;
            const bool is_odd = (r & 1) != 0;
            for (int rr = 0; rr < job.n; ++rr) {
                float a = 0.f;
                if (vals[rr] > 0.f) {
                    const float c = bf16r(clamp * fast_tanh_pos(bf16r(vals[rr]) * inv_clamp));
                    a = bf16r(c * c);
                }
                if (is_odd) h_odd[h_base + (size_t) rr * half_ffn + dst_i] = a;
                else h_even[h_base + (size_t) rr * half_ffn + dst_i] = a;
            }
        }
    }

    void run_w1_chunk_native(int j, int ch) {
        const CpuExpertJob& job = jobs[j];
        const int r0 = ch * kW1RowsPerTask;
        const int r1 = std::min((int) nfmt.n_ff, r0 + kW1RowsPerTask);
        const int base = n_pair_off[(size_t) j];
        const void* actp[kExpertGroupRows];
        float* ffp[kExpertGroupRows];
        for (int rr = 0; rr < job.n; ++rr) {
            actp[rr] = n_act.data() + (size_t) job.tok[rr] * nfmt.act_bytes;
            ffp[rr] = n_h.data() + (size_t) (base + rr) * (size_t) nfmt.n_ff;
        }
        kernels::cpu::native_gu_rows(nfmt, job.blob, actp, job.n, ffp, r0, r1);
    }

    void prepare_native_hq(int j) {
        const CpuExpertJob& job = jobs[j];
        const int base = n_pair_off[(size_t) j];
        for (int rr = 0; rr < job.n; ++rr) {
            const float* hp = n_h.data() + (size_t) (base + rr) * (size_t) nfmt.n_ff;
            void* hqp = n_hq.data() + (size_t) (base + rr) * nfmt.h_bytes;
            kernels::cpu::native_quant_h(nfmt, hp, hqp);
        }
    }

    void prepare_vnni_hq(int j) {
        const CpuExpertJob& job = jobs[j];
        if (job.n > 2) return;
        const int half_ffn = dims.ffn >> 1;
        const int units = dims.ffn >> 5;
        const size_t h_base = (size_t) j * kExpertGroupRows * half_ffn;
        const int base = vnni_off[(size_t) j];
        for (int rr = 0; rr < job.n; ++rr) {
            const float* he = h_even.data() + h_base + (size_t) rr * half_ffn;
            const float* ho = h_odd.data() + h_base + (size_t) rr * half_ffn;
            cpu_experts_quantize_vnni(he, ho, units, h_vnni.data() + (size_t) (base + rr) * dims.ffn,
                                      h_vscale.data() + (size_t) (base + rr) * units * 8);
        }
    }

    void run_w2_chunk_native(int j, int ch) {
        const CpuExpertJob& job = jobs[j];
        const int r0 = ch * kW2RowsPerTask;
        const int r1 = std::min((int) nfmt.n_embd, r0 + kW2RowsPerTask);
        const int base = n_pair_off[(size_t) j];
        const int latent = (int) nfmt.n_embd;
        const void* hqp[kExpertGroupRows];
        float* outp[kExpertGroupRows];
        for (int rr = 0; rr < job.n; ++rr) {
            hqp[rr] = n_hq.data() + (size_t) (base + rr) * nfmt.h_bytes;
            outp[rr] = y_job.data() + ((size_t) j * kExpertGroupRows + (size_t) rr) * (size_t) latent;
        }
        kernels::cpu::native_down_rows(nfmt, job.blob, hqp, job.n, outp, r0, r1);
    }

    void run_w2_chunk(int j, int ch) {
        const CpuExpertJob& job = jobs[j];
        const int r0 = ch * kW2RowsPerTask;
        const int r1 = std::min(dims.latent, r0 + kW2RowsPerTask);
        const int latent = dims.latent;
        const int ffn = dims.ffn;
        const int half_ffn = ffn >> 1;
        const int sc_stride = ffn / 32;

        const size_t w1_bytes = (size_t) ffn * (latent / 2) + (size_t) ffn * (latent / 32);
        const uint8_t* qs2 = job.blob + w1_bytes;
        const uint8_t* sc2 = qs2 + (size_t) latent * half_ffn;

        const size_t h_base = (size_t) j * kExpertGroupRows * half_ffn;
        const float* he[kExpertGroupRows];
        const float* ho[kExpertGroupRows];
        for (int rr = 0; rr < job.n; ++rr) {
            he[rr] = h_even.data() + h_base + (size_t) rr * half_ffn;
            ho[rr] = h_odd.data() + h_base + (size_t) rr * half_ffn;
        }
        const size_t y_base = (size_t) j * kExpertGroupRows * latent;
#if defined(__AVX2__)
        if (vnni && job.n <= 2) {
            const int units = ffn >> 5;
            const int16_t* hp[kExpertGroupRows];
            const float* hsp[kExpertGroupRows];
            const int base = vnni_off[(size_t) j];
            for (int rr = 0; rr < job.n; ++rr) {
                const int pair = base + rr;
                hp[rr] = h_vnni.data() + (size_t) pair * ffn;
                hsp[rr] = h_vscale.data() + (size_t) pair * units * 8;
            }
            if (job.n == 1) {
                float* yp = y_job.data() + y_base;
                const float wt = job.weight[0];
                for (int r = r0; r < r1; r += 2) {
                    float v0, v1;
                    row2_dot_mxfp4_vnni_nt1(qs2 + (size_t) r * half_ffn, sc2 + (size_t) r * sc_stride,
                                            qs2 + (size_t) (r + 1) * half_ffn, sc2 + (size_t) (r + 1) * sc_stride,
                                            units, hp[0], hsp[0], v0, v1);
                    yp[r] = bf16r(v0 * wt);
                    yp[r + 1] = bf16r(v1 * wt);
                }
                return;
            }
            float* yp0 = y_job.data() + y_base;
            float* yp1 = yp0 + latent;
            const float wt0 = job.weight[0], wt1 = job.weight[1];
            for (int r = r0; r < r1; r += 2) {
                float v0[2], v1[2];
                row2_dot_mxfp4_vnni_nt2(qs2 + (size_t) r * half_ffn, sc2 + (size_t) r * sc_stride,
                                        qs2 + (size_t) (r + 1) * half_ffn, sc2 + (size_t) (r + 1) * sc_stride,
                                        units, hp[0], hsp[0], hp[1], hsp[1], v0, v1);
                yp0[r] = bf16r(v0[0] * wt0);
                yp1[r] = bf16r(v0[1] * wt1);
                yp0[r + 1] = bf16r(v1[0] * wt0);
                yp1[r + 1] = bf16r(v1[1] * wt1);
            }
            return;
        }
        if (job.n == 1) {
            float* yp = y_job.data() + y_base;
            const float wt = job.weight[0];
            for (int r = r0; r < r1; r += 2) {
                float v0, v1;
                row2_dot_mxfp4_avx2_nt1(qs2 + (size_t) r * half_ffn, sc2 + (size_t) r * sc_stride,
                                        qs2 + (size_t) (r + 1) * half_ffn, sc2 + (size_t) (r + 1) * sc_stride,
                                        ffn, he[0], ho[0], v0, v1);
                yp[r] = bf16r(v0 * wt);
                yp[r + 1] = bf16r(v1 * wt);
            }
            return;
        }
        if (job.n == 2) {
            float* yp0 = y_job.data() + y_base;
            float* yp1 = yp0 + latent;
            const float wt0 = job.weight[0], wt1 = job.weight[1];
            for (int r = r0; r < r1; r += 2) {
                float v0[2], v1[2];
                row2_dot_mxfp4_avx2_nt2(qs2 + (size_t) r * half_ffn, sc2 + (size_t) r * sc_stride,
                                        qs2 + (size_t) (r + 1) * half_ffn, sc2 + (size_t) (r + 1) * sc_stride,
                                        ffn, he[0], ho[0], he[1], ho[1], v0, v1);
                yp0[r] = bf16r(v0[0] * wt0);
                yp1[r] = bf16r(v0[1] * wt1);
                yp0[r + 1] = bf16r(v1[0] * wt0);
                yp1[r + 1] = bf16r(v1[1] * wt1);
            }
            return;
        }
#endif
        float vals[kExpertGroupRows];
        for (int r = r0; r < r1; ++r) {
            row_dot_dispatch(qs2 + (size_t) r * half_ffn, sc2 + (size_t) r * sc_stride, ffn, job.n, he, ho, vals);
            for (int rr = 0; rr < job.n; ++rr) {
                y_job[y_base + (size_t) rr * latent + r] = bf16r(vals[rr] * job.weight[rr]);
            }
        }
    }

    void drain_slot(BatchSlot& s, uint64_t cur) {
        s.users.fetch_add(1, std::memory_order_seq_cst);
        if (s.tag.load(std::memory_order_acquire) == cur) {
            const int tot = s.total_tasks;
            if (s.mode == 1) {
                while (true) {
                    const int id = s.w1_next.fetch_add(1, std::memory_order_relaxed);
                    if (id >= tot) break;
                    std::memcpy(copy_dsts[id], copy_srcs[id], copy_bytes);
                    s.done_tasks.fetch_add(1, std::memory_order_release);
                }
                while (s.done_tasks.load(std::memory_order_acquire) < tot) cpu_pause();
                s.users.fetch_sub(1, std::memory_order_release);
                return;
            }
            const int w1_tot = s.w1_total;
            const int nj = n_jobs;
            const int w1c = w1_chunks;
            const int w2c = w2_chunks;
            int ri_start = 0;
            while (true) {
                const int w1_id = s.w1_next.fetch_add(1, std::memory_order_relaxed);
                if (w1_id < w1_tot) {
                    const int j = w1_id / w1c;
                    const int ch = w1_id % w1c;
                    if (native) run_w1_chunk_native(j, ch);
                    else run_w1_chunk(j, ch);
                    if (w1_rem[j].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        if (native) prepare_native_hq(j);
                        if (vnni) prepare_vnni_hq(j);
                        const int ridx = s.ready_alloc.fetch_add(1, std::memory_order_relaxed);
                        ready_jobs[ridx].store(j, std::memory_order_release);
                    }
                    s.done_tasks.fetch_add(1, std::memory_order_release);
                    continue;
                }
                bool did_w2 = false;
                const int n_alloc = std::min(s.ready_alloc.load(std::memory_order_acquire), nj);
                for (int ri = ri_start; ri < n_alloc; ++ri) {
                    const int j = ready_jobs[ri].load(std::memory_order_acquire);
                    if (j < 0) continue;
                    const int ch = w2_next[j].fetch_add(1, std::memory_order_relaxed);
                    if (ch < w2c) {
                        if (native) run_w2_chunk_native(j, ch);
                        else run_w2_chunk(j, ch);
                        s.done_tasks.fetch_add(1, std::memory_order_release);
                        did_w2 = true;
                        break;
                    } else if (ri == ri_start) {
                        ++ri_start;
                    }
                }
                if (did_w2) continue;
                if (s.done_tasks.load(std::memory_order_acquire) >= tot) break;
                cpu_pause();
            }
        }
        s.users.fetch_sub(1, std::memory_order_release);
    }

    // Fence batch teardown: clear tag with seq_cst and wait until every worker has exited drain_slot so shared
    // batch buffers (jobs, w1_rem, w2_next, ready_jobs, copy_dsts/srcs) can never be touched after wait() returns.
    void finish_slot(BatchSlot& s, uint64_t ep) {
        drain_slot(s, ep);
        s.tag.store(0, std::memory_order_seq_cst);
        while (s.users.load(std::memory_order_acquire) != 0) cpu_pause();
    }

    void worker_loop() {
        uint64_t seen = 0;
        while (!stop.load(std::memory_order_acquire)) {
            uint64_t cur = epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                // Spin across layer gaps (including attention layers ~500-700 us) so workers stay hot throughout decode.
                const auto t0 = std::chrono::steady_clock::now();
                int spins = 0;
                while (cur == seen && !stop.load(std::memory_order_relaxed)) {
                    cur = epoch.load(std::memory_order_acquire);
                    if (cur != seen) break;
                    if ((++spins & 255) == 0 &&
                        std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(5000)) {
                        sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&] {
                            return epoch.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_acquire);
                        });
                        sleeping_workers.fetch_sub(1, std::memory_order_release);
                        cur = epoch.load(std::memory_order_acquire);
                        break;
                    }
                    cpu_pause();
                }
                if (stop.load(std::memory_order_acquire)) break;
            }
            seen = cur;
            drain_slot(ring[cur & kRingMask], cur);
        }
    }

    uint64_t launch_batch(int mode, int w1_tot, int tot) {
        const uint64_t next_ep = epoch.load(std::memory_order_relaxed) + 1;
        BatchSlot& s = ring[next_ep & kRingMask];
        s.tag.store(0, std::memory_order_release);
        while (s.users.load(std::memory_order_acquire) != 0) cpu_pause();
        s.mode = mode;
        s.w1_total = w1_tot;
        s.total_tasks = tot;
        s.w1_next.store(0, std::memory_order_relaxed);
        s.ready_alloc.store(0, std::memory_order_relaxed);
        s.done_tasks.store(0, std::memory_order_relaxed);
        s.tag.store(next_ep, std::memory_order_release);
        epoch.store(next_ep, std::memory_order_seq_cst);
        if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv_work.notify_all();
        }
        return next_ep;
    }
};

CpuExpertPool::CpuExpertPool(int n_threads) : d_(std::make_unique<Impl>()) {
    d_->init_workers(n_threads);
}

CpuExpertPool::~CpuExpertPool() = default;

int CpuExpertPool::threads() const { return d_->n_threads; }

void CpuExpertPool::start(const ExpertDims& d, const CpuExpertJob* jobs, int n_jobs, const float* x_lat, int n_tokens,
                          float* out_accum) {
    Impl& I = *d_;
    I.native = false;
    I.dims = d;
    I.jobs = jobs;
    I.n_jobs = n_jobs;
    I.n_tokens = n_tokens;
    I.out_accum = out_accum;
    std::memset(out_accum, 0, (size_t) n_tokens * d.latent * sizeof(float));
    if (n_jobs <= 0 || n_tokens <= 0) {
        I.active.store(false, std::memory_order_relaxed);
        return;
    }
    const int half_lat = d.latent >> 1;
    const int half_ffn = d.ffn >> 1;
    const size_t x_need = (size_t) n_tokens * half_lat;
    if (I.x_even.size() < x_need) {
        I.x_even.resize(x_need);
        I.x_odd.resize(x_need);
    }
    for (int t = 0; t < n_tokens; ++t) {
        split_even_odd(x_lat + (size_t) t * d.latent, I.x_even.data() + (size_t) t * half_lat,
                       I.x_odd.data() + (size_t) t * half_lat, d.latent);
    }
    const size_t h_need = (size_t) n_jobs * kExpertGroupRows * half_ffn;
    if (I.h_even.size() < h_need) {
        I.h_even.resize(h_need);
        I.h_odd.resize(h_need);
    }
    const size_t y_need = (size_t) n_jobs * kExpertGroupRows * d.latent;
    if (I.y_job.size() < y_need) I.y_job.resize(y_need);

    I.vnni = d.latent % 32 == 0 && d.ffn % 32 == 0 && cpu_experts_vnni_ok();
    if (I.vnni) {
        I.vnni_off.assign((size_t) n_jobs + 1, 0);
        for (int j = 0; j < n_jobs; ++j) I.vnni_off[(size_t) j + 1] = I.vnni_off[(size_t) j] + jobs[j].n;
        const size_t total_pairs = (size_t) I.vnni_off[(size_t) n_jobs];
        const int units_h = d.ffn >> 5;
        I.h_vnni.resize(total_pairs * (size_t) d.ffn);
        I.h_vscale.resize(total_pairs * (size_t) units_h * 8);
    }

    I.ensure_job_cap(n_jobs);
    I.w1_chunks = (d.ffn + kW1RowsPerTask - 1) / kW1RowsPerTask;
    I.w2_chunks = (d.latent + kW2RowsPerTask - 1) / kW2RowsPerTask;
    for (int j = 0; j < n_jobs; ++j) {
        I.w1_rem[j].store(I.w1_chunks, std::memory_order_relaxed);
        I.w2_next[j].store(0, std::memory_order_relaxed);
        I.ready_jobs[j].store(-1, std::memory_order_relaxed);
    }
    I.active.store(true, std::memory_order_relaxed);
    const int w1_tot = n_jobs * I.w1_chunks;
    const int tot = w1_tot + n_jobs * I.w2_chunks;
    I.active_ep = I.launch_batch(0, w1_tot, tot);
}

void CpuExpertPool::start_native(const kernels::cpu::NativeFmt& fmt, const CpuExpertJob* jobs, int n_jobs,
                                 const float* x_lat, int n_tokens, float* out_accum) {
    Impl& I = *d_;
    I.native = true;
    I.vnni = false;
    I.nfmt = fmt;
    ExpertDims d{};
    d.latent = (int) fmt.n_embd;
    d.ffn = (int) fmt.n_ff;
    d.top_k = 10;
    d.n_expert = 512;
    I.dims = d;
    I.jobs = jobs;
    I.n_jobs = n_jobs;
    I.n_tokens = n_tokens;
    I.out_accum = out_accum;
    std::memset(out_accum, 0, (size_t) n_tokens * d.latent * sizeof(float));
    if (n_jobs <= 0 || n_tokens <= 0) {
        I.active.store(false, std::memory_order_relaxed);
        return;
    }
    const size_t act_bytes = fmt.act_bytes ? fmt.act_bytes : 1;
    const size_t h_bytes = fmt.h_bytes ? fmt.h_bytes : 1;
    I.n_act.resize((size_t) n_tokens * act_bytes);
    for (int t = 0; t < n_tokens; ++t)
        kernels::cpu::native_quant_act(fmt, x_lat + (size_t) t * d.latent, I.n_act.data() + (size_t) t * act_bytes);
    I.n_pair_off.assign((size_t) n_jobs + 1, 0);
    int total_pairs = 0;
    for (int j = 0; j < n_jobs; ++j) {
        if (jobs[j].n < 1 || jobs[j].n > kExpertGroupRows) {
            I.active.store(false, std::memory_order_relaxed);
            return;
        }
        I.n_pair_off[(size_t) j] = total_pairs;
        total_pairs += jobs[j].n;
    }
    I.n_pair_off[(size_t) n_jobs] = total_pairs;
    I.n_h.resize((size_t) total_pairs * (size_t) d.ffn);
    I.n_hq.resize((size_t) total_pairs * h_bytes);
    const size_t y_need = (size_t) n_jobs * kExpertGroupRows * d.latent;
    if (I.y_job.size() < y_need) I.y_job.resize(y_need);

    I.ensure_job_cap(n_jobs);
    I.w1_chunks = ((int) d.ffn + kW1RowsPerTask - 1) / kW1RowsPerTask;
    I.w2_chunks = ((int) d.latent + kW2RowsPerTask - 1) / kW2RowsPerTask;
    for (int j = 0; j < n_jobs; ++j) {
        I.w1_rem[j].store(I.w1_chunks, std::memory_order_relaxed);
        I.w2_next[j].store(0, std::memory_order_relaxed);
        I.ready_jobs[j].store(-1, std::memory_order_relaxed);
    }
    I.active.store(true, std::memory_order_relaxed);
    const int w1_tot = n_jobs * I.w1_chunks;
    const int tot = w1_tot + n_jobs * I.w2_chunks;
    I.active_ep = I.launch_batch(0, w1_tot, tot);
}

void CpuExpertPool::copy_blobs(uint8_t* const* dsts, const uint8_t* const* srcs, int count, size_t bytes) {
    if (count <= 0 || bytes == 0) return;
    Impl& I = *d_;
    I.copy_dsts = dsts;
    I.copy_srcs = srcs;
    I.copy_bytes = bytes;
    const uint64_t ep = I.launch_batch(1, count, count);
    I.finish_slot(I.ring[ep & Impl::kRingMask], ep);
}

void CpuExpertPool::wait() {
    Impl& I = *d_;
    if (!I.active.load(std::memory_order_relaxed)) return;
    I.finish_slot(I.ring[I.active_ep & Impl::kRingMask], I.active_ep);
    const int latent = I.dims.latent;
    if (I.native) {
        for (int j = 0; j < I.n_jobs; ++j) {
            const CpuExpertJob& job = I.jobs[j];
            const size_t y_base = (size_t) j * kExpertGroupRows * latent;
            for (int rr = 0; rr < job.n; ++rr) {
                const float* src = I.y_job.data() + y_base + (size_t) rr * latent;
                float* dst = I.out_accum + (size_t) job.tok[rr] * latent;
                const float w = job.weight[rr];
                for (int i = 0; i < latent; ++i) dst[i] += bf16r(src[i] * w);
            }
        }
    } else {
        for (int j = 0; j < I.n_jobs; ++j) {
            const CpuExpertJob& job = I.jobs[j];
            const size_t y_base = (size_t) j * kExpertGroupRows * latent;
            for (int rr = 0; rr < job.n; ++rr) {
                const float* src = I.y_job.data() + y_base + (size_t) rr * latent;
                float* dst = I.out_accum + (size_t) job.tok[rr] * latent;
                for (int i = 0; i < latent; ++i) dst[i] += src[i];
            }
        }
    }
    I.active.store(false, std::memory_order_relaxed);
}

void cpu_pause_hint() { cpu_pause(); }

}  // namespace basalt::models::mistral5
