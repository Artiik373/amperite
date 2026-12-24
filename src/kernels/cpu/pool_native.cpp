// src/kernels/cpu/pool_native.cpp - ExpertPool's native expert parts: the gate/up and down rows of one expert of a
// batch and the quantization of its intermediate between them.  The batch and its tasks are in pool.cpp.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/fitq_native.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/pool_balance.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/cpu.hpp"
#include "pool_bufs.hpp"
#include "sectors/planes.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::kernels::cpu {

void ExpertPool::prefetch_until_ready(int e, const uint8_t* p, size_t bytes) const {
    // into L2 (a part is tens of KB, more than L1 holds) by a load a cache line, checking every 4 KB whether the wait is
    // already over: a software prefetch is a hint the core drops when its miss queue is full (on Zen 5 most of these were)
    uint64_t acc = 0;
    for (size_t o = 0; o < bytes; o += 64) {
        acc += *(const volatile uint8_t*) (p + o);
        if ((o & 4095) == 4032 && fused_[(size_t) e].ready.load(std::memory_order_relaxed) != 0) break;
    }
    warm_sink_.fetch_add(acc, std::memory_order_relaxed);
}

void ExpertPool::native_gu_range(int e, int r0, int r1, int which) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    const NativeFmt& jf = j.fmt ? *j.fmt : *nfmt_;
    bool have_act = q2_native_kernels(jf.gu_type) && jf.n_embd <= kActMaxWidth && j.nt > 0;
    for (int t = 0; have_act && t < j.nt; ++t) have_act = j.act[t] != nullptr;
    if (have_act) {
        // a native Q2_0 pack: gate and up rows on the Q2_0 kernels, then the layer's SwiGLU
        thread_local float gbuf[MAXT][kNativeMaxFF], ubuf[MAXT][kNativeMaxFF];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) { gp[t] = gbuf[t]; up[t] = ubuf[t]; }
        const int nbk = (int) (jf.n_embd / 64);
        q2_rows_any(j.blob, jf.gu_row, nbk, j.act, j.nt, gp, r0, r1);
        q2_rows_any(j.blob + jf.up_off, jf.gu_row, nbk, j.act, j.nt, up, r0, r1);
        const SwiGlu glu{jf.swiglu_limit, jf.gate_softcap, jf.up_softcap, jf.gelu};
        for (int t = 0; t < j.nt; ++t)
            for (int r = r0; r < r1; ++r)
                sb.ff[t][r] = swiglu(glu, gbuf[t][r], ubuf[t][r]);
        return;
    }
    if (nfmt_->ms_k != 0) {
        const uint8_t* blob = j.blob;
        const NativeFmt& f = ms_blob_fmt(*nfmt_, blob);
        const int n = (int) f.n_embd;
        auto prep_ms_e = [&](int ei) {
            const ExpertJobMulti& je = mjobs_[ei];
            const uint8_t* eb = je.blob;
            const NativeFmt& ef = ms_blob_fmt(*nfmt_, eb);
            const int en = (int) ef.n_embd;
            const int8_t* esg = (const int8_t*) eb + ef.up_off - en;
            const int8_t* esu = (const int8_t*) eb + ef.down_off - en;
            SplitBufMulti& esb = split_multi_[(size_t) ei];
            esb.ms_same_u = std::memcmp(esg, esu, (size_t) en) == 0;
            for (int t = 0; t < je.nt; ++t) {
                ms_act_prepare((const float*) je.nact[t], esg, en, esb.ms_ag[t]);
                if (!esb.ms_same_u) ms_act_prepare((const float*) je.nact[t], esu, en, esb.ms_au[t]);
            }
        };
        FusedExpert& fe = fused_[(size_t) e];
        if (fe.ms_gu_ready.load(std::memory_order_acquire) != 2) {
            int expected = 0;
            if (fe.ms_gu_ready.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
                prep_ms_e(e);
                fe.ms_gu_ready.store(2, std::memory_order_release);
            } else {
                // Help prepare other batch experts instead of spinning idle while expert e finishes.
                for (int k = 1; k < fused_n_ && fe.ms_gu_ready.load(std::memory_order_acquire) != 2; ++k) {
                    const int ei = (e + k) % fused_n_;
                    int ex = 0;
                    if (fused_[(size_t) ei].ms_gu_ready.load(std::memory_order_relaxed) == 0 &&
                        fused_[(size_t) ei].ms_gu_ready.compare_exchange_strong(ex, 1, std::memory_order_acq_rel)) {
                        prep_ms_e(ei);
                        fused_[(size_t) ei].ms_gu_ready.store(2, std::memory_order_release);
                    }
                }
                while (fe.ms_gu_ready.load(std::memory_order_acquire) != 2) basalt::platform::cpu_relax();
            }
        }
        const MsAct* ag[MAXT];
        const MsAct* au[MAXT];
        float* ff[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) {
            ag[t] = &sb.ms_ag[t];
            au[t] = sb.ms_same_u ? &sb.ms_ag[t] : &sb.ms_au[t];
            ff[t] = sb.ff[t];
            up[t] = sb.exl3_u[t];
        }
        ms_rows(basalt::ms_bits((uint32_t) f.gu_type), blob, n, ag, j.nt, ff, r0, r1);
        ms_rows(basalt::ms_bits((uint32_t) f.up_type), blob + f.up_off, n, au, j.nt, up, r0, r1);
        for (int t = 0; t < j.nt; ++t)
            for (int r = r0; r < r1; ++r) {
                float a = ff[t][r], b = up[t][r];
                if (f.swiglu_limit > 0.f) {
                    a = std::fmin(a, f.swiglu_limit);
                    b = std::fmax(std::fmin(b, f.swiglu_limit), -f.swiglu_limit);
                }
                ff[t][r] = (a / (1.f + std::exp(-a))) * b;
            }
        return;
    }
    if (exl3_supported(jf.gu_type) || stq_pair_supported(jf.gu_type)) {
        const Exl3Isa isa = exl3_isa();
        Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
        const Exl3Act* ga[MAXT];
        const Exl3Act* ua[MAXT];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) {
            gp[t] = sb.ff[t];
            up[t] = sb.exl3_u[t];
            ga[t] = &eb.g_act[t];
            ua[t] = &eb.u_act[t];
        }
        const auto prep_one = [&](int exp_idx, bool is_up, int t) -> bool {
            const ExpertJobMulti& jx = mjobs_[exp_idx];
            if (t >= jx.nt) return false;
            const NativeFmt& jfx = jx.fmt ? *jx.fmt : *nfmt_;
            const bool is_stq = stq_pair_supported(jfx.gu_type);
            if (!is_stq && !exl3_supported(jfx.gu_type)) return false;
            Exl3PoolBuf& ebx = *exl3_buf_[(size_t) exp_idx];
            auto& st = is_up ? ebx.u_state[t] : ebx.g_state[t];
            if (st.load(std::memory_order_acquire) != 0) return false;
            uint8_t expect = 0;
            if (!st.compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) return false;
            const int nex = (int) jfx.n_embd, nfx = (int) jfx.n_ff;
            const uint8_t* vecx = jx.blob + jfx.bytes - jfx.tail;
            const uint8_t* suh = is_up ? (vecx + 2 * (nex + nfx)) : vecx;
            const auto* const* xpx = (const float* const*) jx.nact;
            Exl3Act& dst = is_up ? ebx.u_act[t] : ebx.g_act[t];
            if (is_stq) stq_prep(isa, xpx[t], suh, nex, dst);
            else exl3_prep(isa, xpx[t], suh, nex, dst);
            st.store(2, std::memory_order_release);
            return true;
        };
        // Claim g and u preps of expert `e` in parallel first; while waiting for another thread to finish `e`'s
        // preps, help prep subsequent experts in this batch so later experts incur zero prep spin-wait.
        for (int t = 0; t < j.nt; ++t) {
            (void) prep_one(e, false, t);
            (void) prep_one(e, true, t);
        }
        int help_e = e + 1;
        const bool need_g = which != 1, need_u = which != 0;
        for (int t = 0; t < j.nt; ++t) {
            YieldSpin spin(kYieldEvery);
            while ((need_g && eb.g_state[t].load(std::memory_order_acquire) != 2) ||
                   (need_u && eb.u_state[t].load(std::memory_order_acquire) != 2)) {
                bool helped = false;
                while (help_e < fused_n_ && !helped) {
                    const int hnt = (std::min)(mjobs_[help_e].nt, MAXT);
                    for (int ht = 0; ht < hnt && !helped; ++ht)
                        helped = prep_one(help_e, false, ht) || prep_one(help_e, true, ht);
                    if (!helped) ++help_e;
                }
                if (!helped) spin();
            }
        }
        if (which >= 0)
            stq_gu_rows_prepped_one(isa, jf, j.blob, which ? ua : ga, j.nt, which ? up : gp, r0, r1, which == 1);
        else if (stq_pair_supported(jf.gu_type))
            stq_gu_rows_prepped(isa, jf, j.blob, ga, ua, j.nt, gp, up, r0, r1);
        else exl3_gu_rows_prepped(isa, jf, j.blob, ga, ua, j.nt, gp, up, r0, r1);
        return;
    }
    float* ff[MAXT];
    for (int t = 0; t < j.nt; ++t) ff[t] = sb.ff[t];
    if (fitq_native_gu_shared(jf, j.blob, j.nact, j.nt, ff, r0, r1, fused_[(size_t) e].fitq_x_state, sb.fitq_x)) return;
    native_gu_rows(jf, j.blob, j.nact, j.nt, ff, r0, r1);
}

void ExpertPool::native_down_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    if (nfmt_->ms_k != 0) {
        const uint8_t* blob = j.blob;
        const NativeFmt& f = ms_blob_fmt(*nfmt_, blob);
        const MsAct* ad[MAXT];
        for (int t = 0; t < j.nt; ++t) ad[t] = &sb.ms_ad[t];
        ms_rows(basalt::ms_bits((uint32_t) f.d_type), blob + f.down_off, (int) f.n_ff, ad, j.nt, j.out, r0, r1);
        return;
    }
    const NativeFmt& jf = j.fmt ? *j.fmt : *nfmt_;
    if (jf.sparse_down) {
        const float* ff[MAXT];
        for (int t = 0; t < j.nt; ++t) ff[t] = sb.ff[t];
        static const bool avx512 = cpu_avx512_novbmi_ok();
        if (avx512) mxfp4_512_sparse_down_rows(j.blob + jf.down_off, (int) jf.n_embd, (int) jf.n_ff, ff, j.nt, j.out, r0, r1);
        else mxfp4_256_sparse_down_rows(j.blob + jf.down_off, (int) jf.n_embd, (int) jf.n_ff, ff, j.nt, j.out, r0, r1);
        return;
    }
    if (q2_native_kernels(jf.d_type) && jf.n_ff <= kActMaxWidth) {
        // Q2_0 down (most IQ layers): the AVX-512 kernel, ggml-cpu has only a scalar one on x86
        const ActQ* a2[MAXT];
        for (int t = 0; t < j.nt; ++t) a2[t] = &sb.a2[t];
        q2_rows_any(j.blob + jf.down_off, jf.d_row, (int) (jf.n_ff / 64), a2, j.nt, j.out, r0, r1);
        return;
    }
    if (exl3_supported(jf.d_type) || stq_pair_supported(jf.d_type)) {
        const Exl3Isa isa = exl3_isa();
        const Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
        const Exl3Act* da[MAXT];
        for (int t = 0; t < j.nt; ++t) da[t] = &eb.d_act[t];
        if (fused_stq_) {
            stq_down_rows_prepped_raw(isa, jf, j.blob, da, j.nt, j.out, r0, r1);
            down_rows_done(e, r0, r1);
        } else if (stq_pair_supported(jf.d_type))
            stq_down_rows_prepped(isa, jf, j.blob, da, j.nt, j.out, r0, r1);
        else exl3_down_rows_prepped(isa, jf, j.blob, da, j.nt, j.out, r0, r1);
        return;
    }
    const void* hq[MAXT];
    for (int t = 0; t < j.nt; ++t) hq[t] = sb.hq[t];
    if constexpr (platform::kX86) {
        if (jf.down_sectors && nfmt_->down_sectors && sector_plans_) {
            for (int t = 0; t < j.nt; ++t) {
                const auto& p = sector_plans_[e * MAXT + t];
                if (p.valid) sectors::apply(j.blob + jf.down_off, p, j.out[t], r0, r1);
                else native_down_rows(jf, j.blob, hq + t, 1, j.out + t, r0, r1);
            }
            return;
        }
    }
    native_down_rows(jf, j.blob, hq, j.nt, j.out, r0, r1);
}

void ExpertPool::gu_rows_done(int e, int r0, int r1, int which) {
    if (!fused_stq_) {
        FusedExpert& fe = fused_[(size_t) e];
        if (fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            native_quantize(e);
            fe.ready.store(1, std::memory_order_release);
        }
        return;
    }
    // the rows stq_gu_rows_prepped computed: both ends rounded up to 32, so the parts still cover each row once
    FusedBlocks& fb = fused_blocks_[(size_t) e];
    r0 = (r0 + 31) & ~31;
    r1 = (r1 + 31) & ~31;
    for (int b = r0 / kExl3Had; b * kExl3Had < r1; ++b) {
        // the block waits for its gate rows and its up rows: a part with both counts its rows twice
        const int rows = ((std::min)(r1, (b + 1) * kExl3Had) - (std::max)(r0, b * kExl3Had)) * (which < 0 ? 2 : 1);
        // acq_rel: the part that completes a block sees the rows the others wrote
        if (fb.rows_left[b].fetch_sub(rows, std::memory_order_acq_rel) != rows) continue;
        const ExpertJobMulti& j = mjobs_[e];
        SplitBufMulti& sb = split_multi_[(size_t) e];
        float* gp[MAXT];
        float* up[MAXT];
        Exl3Act* da[MAXT];
        for (int t = 0; t < j.nt; ++t) {
            gp[t] = sb.ff[t];
            up[t] = sb.exl3_u[t];
            da[t] = &exl3_buf_[(size_t) e]->d_act[t];
        }
        stq_gu_finish_prep_blocks(exl3_isa(), j.fmt ? *j.fmt : *nfmt_, j.blob, j.nt, gp, up, da, b, b + 1);
        if (fb.blocks_left.fetch_sub(1, std::memory_order_acq_rel) == 1)
            fused_[(size_t) e].ready.store(1, std::memory_order_release);
    }
}

void ExpertPool::down_rows_done(int e, int r0, int r1) {
    // the rows stq_down_rows_prepped_raw computed: both ends rounded up to 32
    FusedBlocks& fb = fused_blocks_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    r0 = (r0 + 31) & ~31;
    r1 = (r1 + 31) & ~31;
    for (int b = r0 / kExl3Had; b * kExl3Had < r1; ++b) {
        const int rows = (std::min)(r1, (b + 1) * kExl3Had) - (std::max)(r0, b * kExl3Had);
        if (fb.out_left[b].fetch_sub(rows, std::memory_order_acq_rel) == rows)
            stq_down_finish_blocks(exl3_isa(), j.fmt ? *j.fmt : *nfmt_, j.blob, j.nt, j.out, b, b + 1);
    }
}

void ExpertPool::native_quantize(int e) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    if (nfmt_->ms_k != 0) {
        const uint8_t* blob = mjobs_[e].blob;
        const NativeFmt& f = ms_blob_fmt(*nfmt_, blob);
        const int8_t* sd = (const int8_t*) blob + f.down_off + (size_t) f.n_embd * f.d_row;
        for (int t = 0; t < mjobs_[e].nt; ++t) ms_act_prepare(sb.ff[t], sd, (int) f.n_ff, sb.ms_ad[t]);
        return;
    }
    const NativeFmt& jf = mjobs_[e].fmt ? *mjobs_[e].fmt : *nfmt_;
    if (jf.sparse_down) return;
    if (exl3_supported(jf.gu_type) || stq_pair_supported(jf.gu_type)) {
        const Exl3Isa isa = exl3_isa();
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < mjobs_[e].nt; ++t) { gp[t] = sb.ff[t]; up[t] = sb.exl3_u[t]; }
        if (stq_pair_supported(jf.gu_type))
            stq_gu_finish_swiglu(isa, jf, mjobs_[e].blob, mjobs_[e].nt, gp, up, gp);
        else exl3_gu_finish_swiglu(isa, jf, mjobs_[e].blob, mjobs_[e].nt, gp, up, gp);
        if (exl3_supported(jf.d_type) || stq_pair_supported(jf.d_type)) {
            const int ne = (int) jf.n_embd, nf = (int) jf.n_ff;
            const uint8_t* suh_d = mjobs_[e].blob + jf.bytes - jf.tail + 4 * (ne + nf);
            Exl3PoolBuf& eb = *exl3_buf_[(size_t) e];
            const bool d_stq = stq_pair_supported(jf.d_type);
            for (int t = 0; t < mjobs_[e].nt; ++t) {
                if (d_stq) stq_prep(isa, sb.ff[t], suh_d, nf, eb.d_act[t]);
                else exl3_prep(isa, sb.ff[t], suh_d, nf, eb.d_act[t]);
            }
            return;
        }
    }
    for (int t = 0; t < mjobs_[e].nt; ++t)
        if (q2_native_kernels(jf.d_type) && jf.n_ff <= kActMaxWidth) act_quant_any(sb.ff[t], (int) jf.n_ff, sb.a2[t]);
        else native_quant_h(jf, sb.ff[t], sb.hq[t]);
    // This worker owns the quantized activation until the ready store.
    if constexpr (platform::kX86) {
        if (jf.down_sectors && nfmt_->down_sectors && sector_plans_)
            for (int t = 0; t < mjobs_[e].nt; ++t) sectors::prepare(sb.hq[t], sector_plans_[e * MAXT + t]);
    }
}

}  // namespace basalt::kernels::cpu
