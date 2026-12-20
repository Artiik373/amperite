#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/q4u_experts.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/ms_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <cstdlib>
#include <vector>

namespace basalt::prefill {
using namespace detail;

// The blob of the expert order[j] holds where the dequantizer can read it, or null when it must be streamed
const uint8_t* Prefill::Run::Chunk::Experts::Group::resident_blob(size_t j) {
    const int32_t e = order[j];
    const int32_t rs = m.host_res ? m.host_res[(size_t) l * m.g->n_expert + e] : -1;
    return rs >= 0 && m.cache ? m.cache->device_slot(rs) : (m.ring_peer ? m.ring_peer->slot_ptr(l, e) : nullptr);
}

bool Prefill::Run::Chunk::Experts::Group::q4u_flush() {
    if (q4u.blob.empty()) return true;
    const auto& f = lay.fmt[(size_t) l];
    const bool ok = basalt::kernels::q4u::expert_rows(q4u.blob.data(), q4u.rows.data(), (int) q4u.blob.size(),
                                                      f.n_embd, f.n_ff, m.Xs + q4u.o0 * N, m.Dm + q4u.o0 * N, m.cs);
    if (!ok) {
        err = "prefill: Q4_U expert rows failed";
        q4u.blob.clear();
        q4u.rows.clear();
        q4u.slot.clear();
        return false;
    }
    for (const int slot : q4u.slot) {
        cudaEventRecord(m.used[slot], m.cs);
        m.used_of[slot] = slot;
    }
    q4u.blob.clear();
    q4u.rows.clear();
    q4u.slot.clear();
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::q4u_compute(size_t j, const uint8_t* blob_dev, int slot) {
    const int32_t e = order[j];
    const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
    if (!q4u.blob.empty() && o0 != q4u.end) {
        if (!q4u_flush()) return false;
    }
    if (q4u.blob.empty()) q4u.o0 = o0;
    q4u.blob.push_back(blob_dev);
    q4u.rows.push_back((int) ne);
    if (slot >= 0) q4u.slot.push_back(slot);
    q4u.end = o0 + ne;
    if ((int) q4u.blob.size() == basalt::kernels::q4u::kExpertRowsBatch || slot >= 0) return q4u_flush();
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::compute_fp16(size_t j, const uint8_t* blob_dev, int slot) {
    const int32_t e = order[j];
    if (lay.native && lay.fmt[(size_t) l].gu_type == basalt::kernels::q4u::kTypeQ4U) return q4u_compute(j, blob_dev, slot);
    if (lay.native && basalt::fitq1_tensor_type((uint32_t) lay.fmt[(size_t) l].gu_type)) return fitq1_compute(j, blob_dev, slot);
    const int q = (int) (j % DQ);
    if (m.dq_of[q] != (int) j) {
        // The ring buffer holds another expert: dequantize this one, and the resident experts after it whose ring
        // buffers are free, in one launch per matrix kind.  One expert's gate and up are 200 tiles, about one per SM,
        // so a launch covering four experts keeps the machine busy instead of running a wave and a tail.
        if (lay.native) {
            const auto& f = lay.fmt[(size_t) l];
            const int gt = lay.gu_type(l, e), dt = lay.d_type(l, e);
            if (f.ms_k) {   // MS: each payload's rows, the input rotation undone (a mixed layer: the expert's own K)
                const auto& g = f;
                basalt::kernels::ms_dequant_expert_f16(g.gu_type, blob_dev,
                                                       g.n_embd, g.n_ff, g.up_off, g.down_off, m.dq_gu[q], m.dq_d[q], m.cs,
                                                       g.up_type, g.d_type);
            } else if (basalt::kernels::cpu::exl3_supported(gt) || basalt::kernels::cpu::stq_pair_supported(gt)) {
                // EXL3 / STQ-PAIR1: both transforms and the scale vectors go into the fp16 weights, so the inputs stay
                // as they are. The trellis is turned into fp16 by the dequantizer on its own stream, so the GEMMs of
                // the batch before still reading their half of the ring run beside it instead of ahead of it.
                const auto L = basalt::kernels::exl3_expert_layout(gt, dt, f.n_embd, f.n_ff);
                if (!m.dq_live) {
                    if (cudaStreamCreateWithFlags(&m.dq_s, cudaStreamNonBlocking) != cudaSuccess) return false;
                    for (int i = 0; i < DQ; ++i)
                        if (cudaEventCreateWithFlags(&m.dq_done[i], cudaEventDisableTiming) != cudaSuccess ||
                            cudaEventCreateWithFlags(&m.dq_free[i], cudaEventDisableTiming) != cudaSuccess)
                            return false;
                    m.dq_live = true;
                }
                const void* bd[DQB] = {blob_dev};
                int run = 1;
                while (run < DQB && j + (size_t) run < order.size() && stage_of[j + run] < 0) {
                    const int32_t ne = order[j + (size_t) run];
                    if (lay.gu_type(l, ne) != gt || lay.d_type(l, ne) != dt) break;
                    const uint8_t* nb = resident_blob(j + (size_t) run);
                    if (nb == nullptr) break;
                    bd[run++] = nb;
                }
                uint16_t* gu[DQB];
                uint16_t* dn[DQB];
                for (int i = 0; i < run; ++i) {
                    const int qi = (int) ((j + (size_t) i) % DQ);
                    gu[i] = m.dq_gu[qi];
                    dn[i] = m.dq_d[qi];
                    cudaStreamWaitEvent(m.dq_s, m.dq_free[qi], 0);   // an unrecorded event is no wait
                }
                if (slot >= 0) cudaStreamWaitEvent(m.dq_s, m.copied[slot], 0);   // wait for the staged blob's H2D copy
                basalt::kernels::exl3_dequant_gu_f16_multi(L, bd, gu, run, m.dq_s);
                basalt::kernels::exl3_dequant_down_f16_multi(L, bd, dn, run, m.dq_s);
                for (int i = 0; i < run; ++i) {
                    const int qi = (int) ((j + (size_t) i) % DQ);
                    cudaEventRecord(m.dq_done[qi], m.dq_s);
                    m.dq_of[qi] = (int) (j + (size_t) i);
                }
                if (slot >= 0) { cudaEventRecord(m.used[slot], m.dq_s); m.used_of[slot] = slot; }
                slot = -1;   // the blob is released by the dequantizer's stream, above
            } else {
                // NVFP4: the tail's FP32 scales {s_gate, s_up, s_down} go into the fp16 weights
                const float* tail = f.tail ? (const float*) (blob_dev + f.bytes - f.tail) : nullptr;
                basalt::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                   m.dq_gu[q], m.cs, tail, f.up_type);
                basalt::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                tail ? tail + 2 : nullptr);
            }
        } else {
            blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
        }
        m.dq_of[q] = (int) j;
    }
    if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    if (m.dq_live) cudaStreamWaitEvent(m.cs, m.dq_done[q], 0);   // this slot's fp16 weights are made
    const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
    m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * 2 * FF, ne, 2 * FF, N);
    swiglu_interleaved(m.GU + o0 * 2 * FF, m.Hh + o0 * FF, ne, m.cs);
    m.gemm.f16(m.Hh + o0 * FF, m.dq_d[q], m.Dm + o0 * N, ne, N, FF);
    if (m.dq_live) cudaEventRecord(m.dq_free[q], m.cs);   // both of this slot's weights are read
    return true;
}

}  // namespace basalt::prefill
