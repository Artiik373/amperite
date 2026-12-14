// amperite/sm86/kernels/cpu/fitq1_cpu.cpp
// Activation preparation, the scalar reference rows and the ISA dispatch of the FITQ 1.0 CPU kernels.
#include "basalt/kernels/cpu/fitq1_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/fitq.hpp"
#include "basalt/kernels/fitq1_blob.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

// Orthonormal Sylvester-Hadamard on each block of v[0, n).
void had(float* v, int n, int block) {
    if (block <= 1) return;
    const float norm = 1.f / std::sqrt(static_cast<float>(block));
    for (int base = 0; base < n; base += block) {
        float* b = v + base;
        for (int h = 1; h < block; h *= 2)
            for (int i = 0; i < block; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float x = b[j], y = b[j + h];
                    b[j] = x + y;
                    b[j + h] = x - y;
                }
        for (int i = 0; i < block; ++i) b[i] *= norm;
    }
}

inline bool negated(const uint32_t* signs, int i) { return (signs[i >> 5] >> (i & 31)) & 1u; }

constexpr int kRowBlock = 128;   // the experts' output rotation block: rows split on it

// The matrix of the expert record at p and, for each of nt tokens, its activation through it.
Fitq1Matrix open_record(const uint8_t* p, int rows, int cols, const float* const* x, int nt, std::vector<int8_t>& a,
                        Fitq1Act* acts) {
    fitq1::Record r;
    if (!fitq1::read_record(p, r) || r.rows != rows || r.cols != cols || r.in_perm || r.out_perm || r.rot_out > kRowBlock) {
        basalt::log::error("basalt", "fitq1 expert: a bad matrix record (%d x %d expected)", rows, cols);
        std::exit(1);
    }
    a.resize(static_cast<size_t>(nt) * cols);
    for (int t = 0; t < nt; ++t)
        acts[t] = fitq1_prep(x[t], cols, r.rot_in, reinterpret_cast<const uint32_t*>(p + r.in_signs),
                             a.data() + static_cast<size_t>(t) * cols);
    return {r.code, rows, cols, r.rot_out, r.unit, reinterpret_cast<const uint16_t*>(p + r.s_row),
            reinterpret_cast<const uint32_t*>(p + r.out_signs), reinterpret_cast<const uint32_t*>(p + r.data)};
}

inline int block_up(int r) { return (r + kRowBlock - 1) / kRowBlock * kRowBlock; }

}  // namespace

Fitq1Act fitq1_prep(const float* x, int n, int rot_in, const uint32_t* signs, int8_t* a) {
    thread_local std::vector<float> v;
    v.assign(x, x + n);
    if (rot_in > 1) {
        for (int i = 0; i < n; ++i)
            if (negated(signs, i)) v[static_cast<size_t>(i)] = -v[static_cast<size_t>(i)];
        had(v.data(), n, rot_in);
    }
    float amax = 1e-8f;
    for (float f : v) amax = std::max(amax, std::fabs(f));
    const float inv = 127.f / amax;
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) {
        const int q = std::clamp(static_cast<int>(std::nearbyintf(v[static_cast<size_t>(i)] * inv)), -127, 127);
        a[i] = static_cast<int8_t>(q);
        sum += q;
    }
    return {a, sum, amax / 127.f};
}

float fitq1_value(const Fitq1Matrix& m, const Fitq1Act& act, int32_t acc, int r) {
    const int64_t v = 256 * static_cast<int64_t>(acc) - static_cast<int64_t>(fitq1::kCode[m.code].c256) * act.sum;
    return static_cast<float>(v) * (act.scale * m.unit * fitq::f16_to_f32(m.s_row[r]) * (1.f / 256.f));
}

void fitq1_rotate_out(const Fitq1Matrix& m, int nt, float* const* out, int r0, int r1) {
    if (m.rot_out <= 1) return;
    for (int t = 0; t < nt; ++t) {
        had(out[t] + r0, r1 - r0, m.rot_out);
        for (int r = r0; r < r1; ++r)
            if (negated(m.out_signs, r)) out[t][r] = -out[t][r];
    }
}

void fitq1_rows_scalar(const Fitq1Matrix& m, const Fitq1Act* acts, int nt, float* const* out, int r0, int r1) {
    const int kt = m.cols / fitq1::kTile, words = m.code == fitq1::kPlain8 ? 0 : fitq1::tile_words(m.code);
    for (int i = r0 / fitq1::kTile; i < r1 / fitq1::kTile; ++i) {
        int32_t acc[8][16] = {};
        for (int j = 0; j < kt; ++j) {
            uint8_t q[256];
            if (m.code == fitq1::kPlain8) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(m.streams) + static_cast<size_t>(16 * i) * m.cols + 16 * j;
                for (int r = 0; r < 16; ++r) std::memcpy(q + 16 * r, src + static_cast<size_t>(r) * m.cols, 16);
            } else {
                fitq1::decode_tile(m.streams + static_cast<size_t>(i * kt + j) * words, m.code, q);
            }
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c) acc[t][r] += static_cast<int32_t>(q[16 * r + c]) * acts[t].a[16 * j + c];
        }
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < 16; ++r) out[t][16 * i + r] = fitq1_value(m, acts[t], acc[t][r], 16 * i + r);
    }
    fitq1_rotate_out(m, nt, out, r0, r1);
}

void fitq1_rows(const Fitq1Matrix& m, const Fitq1Act* acts, int nt, float* const* out, int r0, int r1) {
    if constexpr (!platform::kArm64) {
        static const bool avx2 = cpu_avx2_ok(), vnni = cpu_avxvnni_ok();
        if (avx2 && m.code != fitq1::kPlain8) {
            (vnni ? fitq1_rows_avx2_vnni : fitq1_rows_avx2)(m, acts, nt, out, r0, r1);
            return;
        }
    }
    fitq1_rows_scalar(m, acts, nt, out, r0, r1);
}

void fitq1_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff, int r0,
                   int r1) {
    const int ne = static_cast<int>(f.n_embd), nf = static_cast<int>(f.n_ff);
    r0 = block_up(r0);
    r1 = std::min(block_up(r1), nf);
    if (nt <= 0 || r0 >= r1) return;
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    thread_local std::vector<int8_t> a;
    thread_local std::vector<float> y;
    y.resize(static_cast<size_t>(8) * 2 * nf);
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int n = std::min(8, nt - t0);
        Fitq1Act acts[8];
        const Fitq1Matrix m = open_record(blob, 2 * nf, ne, act + t0, n, a, acts);
        float* out[8];
        for (int t = 0; t < n; ++t) out[t] = y.data() + static_cast<size_t>(t) * 2 * nf;
        fitq1_rows(m, acts, n, out, r0, r1);             // gate rows
        fitq1_rows(m, acts, n, out, nf + r0, nf + r1);   // up rows
        for (int t = 0; t < n; ++t)
            for (int r = r0; r < r1; ++r) ff[t0 + t][r] = swiglu(glu, out[t][r], out[t][nf + r]);
    }
}

void fitq1_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* hq, int nt, float* const* out, int r0,
                     int r1) {
    const int ne = static_cast<int>(f.n_embd), nf = static_cast<int>(f.n_ff);
    r0 = block_up(r0);
    r1 = std::min(block_up(r1), ne);
    if (nt <= 0 || r0 >= r1) return;
    thread_local std::vector<int8_t> a;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int n = std::min(8, nt - t0);
        Fitq1Act acts[8];
        const Fitq1Matrix m = open_record(blob + f.down_off, ne, nf, hq + t0, n, a, acts);
        fitq1_rows(m, acts, n, out + t0, r0, r1);
    }
}

}  // namespace basalt::kernels::cpu
