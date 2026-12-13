// amperite/sm86/kernels/cpu/fitq_cpu.cpp
// Portable scalar FITQ CPU kernels and runtime ISA dispatch (AVX2 + FMA + F16C when available).
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

SwiGlu glu_of(const NativeFmt& f) { return {f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu}; }

void prepare_x_scalar(const float* const* x, int nt, int ncols, float* x_rot, float* x_sum) {
    const int nb = ncols / 128;
    for (int t = 0; t < nt; ++t) {
        const float* xt = x[t];
        float* xr = x_rot + static_cast<size_t>(t) * static_cast<size_t>(ncols);
        float* xs = x_sum + static_cast<size_t>(t) * static_cast<size_t>(nb);
        for (int b = 0; b < nb; ++b) {
            float tmp[128];
            std::memcpy(tmp, xt + static_cast<size_t>(b) * 128, sizeof(tmp));
            fitq::rot128_fwd(tmp);
            std::memcpy(xr + static_cast<size_t>(b) * 128, tmp, sizeof(tmp));
            double s = 0.0;
            for (int i = 0; i < 128; ++i) s += static_cast<double>(tmp[i]);
            xs[b] = static_cast<float>(s);
        }
    }
}

template <int TYPE>
float dot_row_scalar(const uint8_t* row, int nb, const float* x_rot, const float* x_sum) {
    using Tr = fitq::Traits<TYPE>;
    double sum = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * Tr::kBlockBytes;
        const float d = fitq::f16_to_f32(fitq::rd_u16_le(blk));
        uint32_t w[Tr::kW128];
        for (int i = 0; i < Tr::kW128; ++i) w[i] = fitq::rd_u32_le(blk + 2 + 4 * i);
        const float* xr = x_rot + static_cast<size_t>(b) * 128;
        double bsum = 0.0;
        for (int t = 0; t < 32; ++t) {
            const uint32_t q = Tr::decode_step(w, t);
            bsum += static_cast<double>(static_cast<int>(q & 0xFFu) - Tr::kBiasInt) * static_cast<double>(xr[4 * t + 0]);
            bsum += static_cast<double>(static_cast<int>((q >> 8) & 0xFFu) - Tr::kBiasInt) * static_cast<double>(xr[4 * t + 1]);
            bsum += static_cast<double>(static_cast<int>((q >> 16) & 0xFFu) - Tr::kBiasInt) * static_cast<double>(xr[4 * t + 2]);
            bsum += static_cast<double>(static_cast<int>((q >> 24) & 0xFFu) - Tr::kBiasInt) * static_cast<double>(xr[4 * t + 3]);
        }
        bsum -= static_cast<double>(Tr::kCentreRem) * static_cast<double>(x_sum[b]);
        sum += static_cast<double>(d) * bsum;
    }
    return static_cast<float>(sum);
}

float dot_row_scalar_dispatch(int type, const uint8_t* row, int nb, const float* x_rot, const float* x_sum) {
    switch (type) {
    case fitq::kFITQ_T2:   return dot_row_scalar<fitq::kFITQ_T2>(row, nb, x_rot, x_sum);
    case fitq::kFITQ_T2P5: return dot_row_scalar<fitq::kFITQ_T2P5>(row, nb, x_rot, x_sum);
    case fitq::kFITQ_T3:   return dot_row_scalar<fitq::kFITQ_T3>(row, nb, x_rot, x_sum);
    case fitq::kFITQ_T3P5: return dot_row_scalar<fitq::kFITQ_T3P5>(row, nb, x_rot, x_sum);
    case fitq::kFITQ_T4:   return dot_row_scalar<fitq::kFITQ_T4>(row, nb, x_rot, x_sum);
    case fitq::kFITQ_T5:   return dot_row_scalar<fitq::kFITQ_T5>(row, nb, x_rot, x_sum);
    default:
        basalt::log::error("basalt", "fitq_cpu: unsupported type %d", type);
        std::exit(1);
    }
}

}  // namespace

void fitq_dequant_row(int type, const uint8_t* src, int64_t n, float* dst) {
    const int64_t nb = n / 128;
    const int bb = fitq::block_bytes(type);
    if (bb == 0 || (n % 128) != 0) {
        basalt::log::error("basalt", "fitq_dequant_row: bad type %d or length %lld", type, (long long) n);
        std::exit(1);
    }
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * static_cast<size_t>(bb);
        float out[128];
        switch (type) {
        case fitq::kFITQ_T2:   fitq::dequant_block<fitq::kFITQ_T2>(blk, out); break;
        case fitq::kFITQ_T2P5: fitq::dequant_block<fitq::kFITQ_T2P5>(blk, out); break;
        case fitq::kFITQ_T3:   fitq::dequant_block<fitq::kFITQ_T3>(blk, out); break;
        case fitq::kFITQ_T3P5: fitq::dequant_block<fitq::kFITQ_T3P5>(blk, out); break;
        case fitq::kFITQ_T4:   fitq::dequant_block<fitq::kFITQ_T4>(blk, out); break;
        case fitq::kFITQ_T5:   fitq::dequant_block<fitq::kFITQ_T5>(blk, out); break;
        default: std::exit(1);
        }
        std::memcpy(dst + b * 128, out, sizeof(out));
    }
}

void fitq_gu_rows_scalar(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int ncols = static_cast<int>(f.n_embd);
    const int nb = ncols / 128;
    const SwiGlu glu = glu_of(f);
    thread_local std::vector<float> x_rot, x_sum;
    x_rot.resize(static_cast<size_t>(nt) * static_cast<size_t>(ncols));
    x_sum.resize(static_cast<size_t>(nt) * static_cast<size_t>(nb));
    prepare_x_scalar(act, nt, ncols, x_rot.data(), x_sum.data());
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + static_cast<size_t>(r) * f.gu_row;
        const uint8_t* ur = blob + f.up_off + static_cast<size_t>(r) * f.up_row;
        for (int t = 0; t < nt; ++t) {
            const float* xr = x_rot.data() + static_cast<size_t>(t) * static_cast<size_t>(ncols);
            const float* xs = x_sum.data() + static_cast<size_t>(t) * static_cast<size_t>(nb);
            const float g = dot_row_scalar_dispatch(f.gu_type, gr, nb, xr, xs);
            const float u = dot_row_scalar_dispatch(f.up_type, ur, nb, xr, xs);
            ff[t][r] = swiglu(glu, g, u);
        }
    }
}

void fitq_down_rows_scalar(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out,
                           int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int ncols = static_cast<int>(f.n_ff);
    const int nb = ncols / 128;
    thread_local std::vector<float> h_rot, h_sum;
    h_rot.resize(static_cast<size_t>(nt) * static_cast<size_t>(ncols));
    h_sum.resize(static_cast<size_t>(nt) * static_cast<size_t>(nb));
    prepare_x_scalar(h, nt, ncols, h_rot.data(), h_sum.data());
    const uint8_t* base = blob + f.down_off;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = base + static_cast<size_t>(r) * f.d_row;
        for (int t = 0; t < nt; ++t) {
            const float* hr = h_rot.data() + static_cast<size_t>(t) * static_cast<size_t>(ncols);
            const float* hs = h_sum.data() + static_cast<size_t>(t) * static_cast<size_t>(nb);
            out[t][r] = dot_row_scalar_dispatch(f.d_type, dr, nb, hr, hs);
        }
    }
}

void fitq_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                  int r0, int r1) {
    if constexpr (!platform::kArm64) {
        static const bool avx2 = cpu_avx2_ok();
        if (avx2) {
            fitq_gu_rows_avx2(f, blob, act, nt, ff, r0, r1);
            return;
        }
    }
    fitq_gu_rows_scalar(f, blob, act, nt, ff, r0, r1);
}

void fitq_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out,
                    int r0, int r1) {
    if constexpr (!platform::kArm64) {
        static const bool avx2 = cpu_avx2_ok();
        if (avx2) {
            fitq_down_rows_avx2(f, blob, h, nt, out, r0, r1);
            return;
        }
    }
    fitq_down_rows_scalar(f, blob, h, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
