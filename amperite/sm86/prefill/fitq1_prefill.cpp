// The prompt path of FITQ1 experts: the decode path's int8 products straight from the blob, no fp16 weights.  Experts
// whose rows follow each other wait for one launch; its scratch is their own rows of GU, Dm (before the down products
// write them) and Hh.
#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/kernels/fitq1_gpu.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::fitq1_compute(size_t j, const uint8_t* blob_dev, int slot) {
    const int32_t e = order[j];
    const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
    if (!fq.blob.empty() && o0 != fq.end) fitq1_flush();
    if (fq.blob.empty()) fq.o0 = o0;
    fq.blob.push_back(blob_dev);
    fq.rows.push_back((int) ne);
    if (slot >= 0) fq.slot.push_back(slot);
    fq.end = o0 + ne;
    // In the staged walk a ring slot is copied into again only MMQ_GROUP entries later, so a batch that long holds it;
    // the streamed walk gives a slot back at once.
    if ((int) fq.blob.size() == MMQ_GROUP || (slot >= 0 && stream_all)) fitq1_flush();
    return true;
}

void Prefill::Run::Chunk::Experts::Group::fitq1_flush() {
    if (fq.blob.empty()) return;
    static_assert(MMQ_GROUP <= basalt::kernels::kFitq1Batch);
    const auto& f = lay.fmt[(size_t) l];
    basalt::kernels::fitq1_expert_rows(fq.blob.data(), fq.rows.data(), (int) fq.blob.size(), f.n_embd, f.n_ff,
                                       f.swiglu_limit, m.Xs + fq.o0 * N, m.GU + fq.o0 * 2 * FF, m.Dm + fq.o0 * N,
                                       m.Hh + fq.o0 * FF, m.Dm + fq.o0 * N, m.cs);
    for (const int slot : fq.slot) {
        cudaEventRecord(m.used[slot], m.cs);
        m.used_of[slot] = slot;
    }
    fq.blob.clear();
    fq.rows.clear();
    fq.slot.clear();
}

}  // namespace basalt::prefill
