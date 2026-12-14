// The CPU expert paths of the FITQ formats: see the header.
#include "basalt/kernels/cpu/fitq_native.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/cpu/fitq1_cpu.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/fitq1_blob.hpp"
#include "basalt/platform/compiler.hpp"

namespace basalt::kernels::cpu {

bool fitq_native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                     float swiglu_limit, int up_type, bool& ok) {
    const auto done = [&ok](bool v) {
        ok = v;
        return true;
    };
    if (basalt::fitq1_tensor_type((uint32_t) gu_type) || basalt::fitq1_tensor_type((uint32_t) d_type)) {
        namespace fq1 = basalt::kernels::fitq1;
        if (!basalt::fitq1_tensor_type((uint32_t) gu_type) || !basalt::fitq1_tensor_type((uint32_t) d_type) ||
            up_type != gu_type || n_embd <= 0 || n_ff <= 0 || n_embd % 128 != 0 || n_ff % 128 != 0) {
            err = "native experts: a FITQ1 layer needs FITQ1 gate/up and down types and a geometry in multiples of 128";
            return done(false);
        }
        f.gu_type = f.up_type = gu_type;
        f.d_type = d_type;
        f.gu_act = f.d_act = kNativeActF32;
        f.n_embd = n_embd;
        f.n_ff = f.n_ffk = n_ff;
        f.swiglu_limit = swiglu_limit > 0.f ? swiglu_limit : 0.f;
        f.gate_softcap = f.up_softcap = 0.f;
        f.gu_row = f.up_row = f.d_row = 0;   // tiles, not rows
        f.up_off = 0;
        f.down_off = fq1::record_bytes(gu_type - basalt::kFitq1Type0, 2 * (size_t) n_ff, (size_t) n_embd);
        f.bytes = f.down_off + fq1::record_bytes(d_type - basalt::kFitq1Type0, (size_t) n_embd, (size_t) n_ff);
        f.tail = 0;
        f.act_bytes = sizeof(float) * (size_t) n_embd;
        f.h_bytes = sizeof(float) * (size_t) n_ff;
        if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes || n_ff > kNativeMaxFF) {
            err = "native experts: FITQ1 activation larger than the pool's buffers";
            return done(false);
        }
        return done(true);
    }
    if (fitq_supported(gu_type) || fitq_supported(d_type) || fitq_supported(up_type)) {
        if (!fitq_supported(gu_type) || !fitq_supported(up_type) || !fitq_supported(d_type)) {
            err = "native experts: a FITQ layer needs FITQ gate, up and down types";
            return done(false);
        }
        if (n_embd <= 0 || n_ff <= 0 || (n_embd % 128) != 0 || (n_ff % 128) != 0) {
            err = "native experts: FITQ expert geometry must be positive multiples of 128";
            return done(false);
        }
        f.gu_type = gu_type;
        f.up_type = up_type;
        f.d_type = d_type;
        f.gu_act = f.d_act = kNativeActF32;
        f.n_embd = n_embd;
        f.n_ff = f.n_ffk = n_ff;
        f.swiglu_limit = swiglu_limit > 0.f ? swiglu_limit : 0.f;
        f.gate_softcap = f.up_softcap = 0.f;
        f.gu_row = fitq_row_bytes(gu_type, n_embd);
        f.up_row = fitq_row_bytes(up_type, n_embd);
        f.d_row = fitq_row_bytes(d_type, n_ff);
        f.up_off = f.gu_row * (size_t) n_ff;
        f.down_off = f.up_off + f.up_row * (size_t) n_ff;
        f.tail = 0;
        f.bytes = f.down_off + f.d_row * (size_t) n_embd;
        f.act_bytes = sizeof(float) * (size_t) n_embd;
        f.h_bytes = sizeof(float) * (size_t) n_ff;
        if (f.h_bytes > kNativeHBytes || n_ff > kNativeMaxFF) {
            err = "native experts: FITQ activation larger than the pool's buffers";
            return done(false);
        }
        return done(true);
    }
    return false;
}

bool fitq_native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    if (!fitq_supported(f.d_type)) return false;
    fitq_prep(h, f.n_ff, dst);   // rotated here, once a token
    return true;
}

bool fitq_native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                         int r0, int r1) {
    if (basalt::fitq1_tensor_type((uint32_t) f.gu_type))
        fitq1_gu_rows(f, blob, (const float* const*) act, nt, ff, r0, r1);
    else if (fitq_supported(f.gu_type))
        fitq_gu_rows(f, blob, (const float* const*) act, nt, ff, r0, r1);
    else
        return false;
    return true;
}

bool fitq_native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                           int r0, int r1) {
    if (basalt::fitq1_tensor_type((uint32_t) f.d_type))
        fitq1_down_rows(f, blob, (const float* const*) hq, nt, out, r0, r1);
    else if (fitq_supported(f.d_type))
        fitq_down_rows_prepped(f, blob, hq, nt, out, r0, r1);
    else
        return false;
    return true;
}

bool fitq_native_gu_shared(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                           int r0, int r1, std::atomic<int>& state, std::vector<uint8_t>& x) {
    if (!fitq_supported(f.gu_type)) return false;
    const size_t stride = fitq_prep_bytes(f.n_embd);
    int expect = 0;
    if (state.compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) {
        x.resize((size_t) nt * stride);
        for (int t = 0; t < nt; ++t) fitq_prep((const float*) act[t], f.n_embd, x.data() + (size_t) t * stride);
        state.store(2, std::memory_order_release);
    }
    while (state.load(std::memory_order_acquire) != 2) basalt::platform::cpu_relax();
    thread_local std::vector<const void*> xp;
    xp.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) xp[(size_t) t] = x.data() + (size_t) t * stride;
    fitq_gu_rows_prepped(f, blob, xp.data(), nt, ff, r0, r1);
    return true;
}

}  // namespace basalt::kernels::cpu
