// Mistral 5 Nano adapter: registers the architecture, describes the pack, and wraps mistral5::Engine as a LoadedModel and a
// ModelSession (one slot).
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/models/mistral5/engine.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/pretok_o200k.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
constexpr int kDefaultCtx = 32768;
constexpr int kDefaultSpec = 2;   // 1 draft + 1 verify token maximizes throughput on hybrid VRAM+RAM MoE

// The model's own flags, read by apply_flag and used by attach.
struct FlagStore {
    int adapt_every = -1;
    float adapt_decay = -1.f;
    bool resident_experts = false;
    int prefill_rows = 0;
    std::string draft_vocab;
};
FlagStore& flag_store() {
    static FlagStore s;
    return s;
}

bool pack_has_mtp(const std::string& path) {
    if (path.empty()) return false;
    core::ModelFile file;
    std::string err;
    if (!file.open(path, err) || !file.load_meta(err)) return false;
    const core::Json* tens = file.meta().get("tensors");
    const core::Json* mtp = tens ? tens->get("mtp") : nullptr;
    return mtp != nullptr && mtp->get("mtp_linear.weight") != nullptr;
}

class Session final : public model::ModelSession {
public:
    Session(Engine& eng, int spec) : eng_(eng), spec_(spec) {
        st_ = (cudaStream_t) eng_.cuda_stream();
        const int vocab = eng_.geometry().vocab;
        cudaMalloc((void**) &pick_, 32 * sizeof(int32_t));
        cudaMallocHost((void**) &pick_h_, kMaxWindow * sizeof(int32_t));
        cudaMalloc((void**) &lp_, ((size_t) bk::row_logprobs_scratch_floats(kMaxWindow, vocab) +
                                   (size_t) kMaxWindow * (bk::kLogprobStride + 1)) * sizeof(float));
    }

    ~Session() override {
        if (pick_) cudaFree(pick_);
        if (pick_h_) cudaFreeHost(pick_h_);
        if (lp_) cudaFree(lp_);
        if (d_bias_) cudaFree(d_bias_);
        if (d_mask_) cudaFree(d_mask_);
        if (d_allow_) cudaFree(d_allow_);
        if (d_hist_) cudaFree(d_hist_);
    }

    int max_window() const override { return spec_ >= 2 && eng_.mtp_active() ? std::clamp(spec_, 1, kMaxWindow) : 1; }
    bool copy_drafts() const override { return true; }

    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        std::string err;
        if (!eng_.draft_begin(anchor, pos, n, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        std::string err;
        if (!eng_.draft_end(ids, conf, max_n, n, need, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result decode_kept(ModelSession* const*, const int* kept, int n) override {
        std::string err;
        if (n >= 1 && kept && !eng_.keep(kept[0], err)) return {model::Status::Error, err};
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.pos + r.n_tokens > eng_.max_ctx()) return {model::Status::Refused, "mistral5: prompt exceeds the context"};
        // equal pieces of at most chunk_rows rows
        const int parts = (r.n_tokens + eng_.chunk_rows() - 1) / eng_.chunk_rows();
        const int step = parts > 0 ? (r.n_tokens + parts - 1) / parts : 1;
        for (int at = 0; at < r.n_tokens; at += step) {
            if (r.stop && r.stop()) return {model::Status::Error, "cancelled"};
            const int chunk = std::min(step, r.n_tokens - at);
            std::string err;
            if (!eng_.prefill(r.tokens + at, chunk, r.pos + at, err)) return {model::Status::Error, err};
            if (r.progress) r.progress(at + chunk);
        }
        return {};
    }

    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override {
        if (!eng_.vision_active()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
        std::string err;
        if (!eng_.encode_image(data, bytes, rows, n_rows, err)) {
            if (err.rfind("mistral5: ", 0) != 0) err = "mistral5: " + err;
            return {model::Status::Error, std::move(err)};
        }
        grid = {};
        return {};
    }

    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                     const model::PrefillCallbacks&) override {
        if (pos + n_rows > eng_.max_ctx()) return {model::Status::Refused, "mistral5: prompt exceeds the context"};
        std::string err;
        if (!eng_.prefill_embeddings(rows, n_rows, pos, err)) {
            if (err.rfind("mistral5: ", 0) != 0) err = "mistral5: " + err;
            return {model::Status::Error, std::move(err)};
        }
        return {};
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens <= 0 || r.n_tokens > kMaxWindow) return {model::Status::Error, "mistral5: a decode window holds 1 to 8 rows"};
        if (r.pos + r.n_tokens > eng_.max_ctx()) return {model::Status::Refused, "mistral5: context full"};
        std::string err;
        if (!eng_.decode(r.tokens, r.n_tokens, r.pos, err)) return {model::Status::Error, err};
        last_rows_ = r.n_tokens;
        const int vocab = eng_.geometry().vocab;
        if (r.logits &&
            cudaMemcpyAsync(r.logits, eng_.logits() + (size_t) (r.n_tokens - 1) * vocab, (size_t) vocab * sizeof(float),
                            cudaMemcpyDeviceToHost, st_) != cudaSuccess)
            return {model::Status::Error, "mistral5: logits download failed"};
        if (r.next_token || r.row_tokens) {
            bk::SamplerParams sp;
            if (r.sampling) sp = *r.sampling;
            else {
                sp.greedy = true;
                sp.temperature = 0.f;
            }
            sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
            history_len_ = r.history != nullptr ? r.history_len : 0;
            if (history_len_ > 0) {
                const size_t need = (size_t) r.n_tokens * history_len_;
                if (d_hist_len_ < need) {
                    if (d_hist_) cudaFree(d_hist_);
                    d_hist_ = nullptr;
                    d_hist_len_ = 0;
                    if (cudaMalloc((void**) &d_hist_, need * sizeof(int32_t)) != cudaSuccess)
                        return {model::Status::Error, "mistral5: out of VRAM for the sampling history"};
                    d_hist_len_ = need;
                }
                if (cudaMemcpyAsync(d_hist_, r.history, need * sizeof(int32_t), cudaMemcpyHostToDevice, st_) != cudaSuccess)
                    return {model::Status::Error, "mistral5: sampling history upload failed"};
            }
            sampling_ = sp;
            bk::sample_tokens(eng_.logits(), r.n_tokens, vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st_);
            if (cudaMemcpyAsync(pick_h_, pick_, (size_t) r.n_tokens * sizeof(int32_t), cudaMemcpyDeviceToHost, st_) != cudaSuccess)
                return {model::Status::Error, "mistral5: pick download failed"};
        }
        if (cudaStreamSynchronize(st_) != cudaSuccess) return {model::Status::Error, "mistral5: decode_window sync failed"};
        if (r.row_tokens)
            for (int row = 0; row < r.n_tokens; ++row) r.row_tokens[row] = pick_h_[row];
        if (r.next_token) *r.next_token = pick_h_[r.n_tokens - 1];
        return {};
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        std::string err;
        if (!upload(d_bias_, bias, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (row < 0 || row >= last_rows_) return {model::Status::Error, "mistral5: resample_row is outside the last window"};
        std::string err;
        if (bias && !upload(d_mask_, bias, err)) return {model::Status::Error, err};
        const int vocab = eng_.geometry().vocab;
        if (allow_mask) {   // packed bits, a clear bit bans the token (a grammar's redraw)
            const size_t bytes = (size_t) (vocab + 31) / 32 * sizeof(uint32_t);
            if (!d_allow_ && cudaMalloc((void**) &d_allow_, bytes) != cudaSuccess)
                return {model::Status::Error, "mistral5: out of VRAM for the token mask"};
            if (cudaMemcpyAsync(d_allow_, allow_mask, bytes, cudaMemcpyHostToDevice, st_) != cudaSuccess)
                return {model::Status::Error, "mistral5: token mask upload failed"};
        }
        bk::SamplerParams sp = sampling_;
        sp.logit_bias = bias ? d_mask_ : sp.logit_bias;
        sp.allow_mask = allow_mask ? d_allow_ : nullptr;
        sp.counter += (uint64_t) row;
        bk::sample_tokens(eng_.logits() + (size_t) row * vocab, 1, vocab,
                          history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr, history_len_, sp, pick_ + 24, st_);
        int32_t t = 0;
        if (cudaMemcpyAsync(&t, pick_ + 24, sizeof(int32_t), cudaMemcpyDeviceToHost, st_) != cudaSuccess ||
            cudaStreamSynchronize(st_) != cudaSuccess)
            return {model::Status::Error, "mistral5: resample failed"};
        token = t;
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= last_rows_) return {model::Status::Error, "mistral5: copy_logits is outside the last window"};
        const int vocab = eng_.geometry().vocab;
        if (cudaMemcpyAsync(out, eng_.logits() + (size_t) row * vocab, (size_t) vocab * sizeof(float), cudaMemcpyDeviceToHost, st_) != cudaSuccess ||
            cudaStreamSynchronize(st_) != cudaSuccess)
            return {model::Status::Error, "mistral5: logits download failed"};
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 < 0 || n < 1 || row0 + n > last_rows_) return {model::Status::Error, "mistral5: row_logprobs is outside the last window"};
        const int vocab = eng_.geometry().vocab;
        float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, vocab);
        int32_t* d_pick = pick_ + 16;
        cudaMemcpyAsync(d_pick, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st_);
        bk::row_logprobs(eng_.logits() + (size_t) row0 * vocab, n, vocab, d_pick, top, d_out, lp_, st_);
        cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, st_);
        return cudaStreamSynchronize(st_) == cudaSuccess ? model::Result{}
                                                         : model::Result{model::Status::Error, "mistral5: row_logprobs failed"};
    }

    std::vector<CardExperts> experts_by_card() const override {
        const int64_t slots = eng_.cached_experts();
        return {{0, slots, (uint64_t) eng_.cached_expert_bytes()}};
    }

    std::vector<CardKv> kv_by_card() const override { return {{0, (uint64_t) eng_.kv_bytes()}}; }

    std::pair<int, int> routed_experts() const override { return {512, 10}; }

    std::string info_words() const override {
        return "expert_slots=" + std::to_string(eng_.cached_experts()) + " drafter=" + (eng_.mtp_active() ? "on" : "off");
    }

private:
    bool upload(float*& dev, const float* host, std::string& err) {
        const size_t bytes = (size_t) eng_.geometry().vocab * sizeof(float);
        if (!dev && cudaMalloc((void**) &dev, bytes) != cudaSuccess) {
            err = "mistral5: out of VRAM for the logit bias";
            return false;
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, st_) != cudaSuccess) {
            err = "mistral5: logit bias upload failed";
            return false;
        }
        return true;
    }

    Engine& eng_;
    int spec_ = 0;
    cudaStream_t st_ = nullptr;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *d_hist_ = nullptr;
    float *lp_ = nullptr, *d_bias_ = nullptr, *d_mask_ = nullptr;
    uint32_t* d_allow_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0, last_rows_ = 0;
    bool bias_on_ = false;
    bk::SamplerParams sampling_;
};

class Model final : public model::LoadedModel {
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return desc_.context_length; }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        const Geometry g;
        desc_.arch = kArch;
        desc_.n_layers = 72;
        desc_.n_embd = g.hidden;
        desc_.n_vocab = g.vocab;
        desc_.n_expert = g.n_expert;
        desc_.n_expert_used = g.top_k;
        desc_.n_ff_exp = g.shared_ffn;
        desc_.n_expert_shared = 1;
        desc_.context_length = req.max_context > 0 ? req.max_context : kDefaultCtx;
        return {};
    }

    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        EngineOptions opts;
        opts.pack = req.paths.empty() ? std::string() : req.paths[0];
        opts.max_ctx = (int) desc_.context_length;
        if (req.vram_reserve_mib > 0) opts.vram_reserve = (size_t) req.vram_reserve_mib << 20;
        opts.profile = req.expert_profile;
        opts.profile_save = req.expert_profile_save;
        opts.draft_vocab = flag_store().draft_vocab;
        opts.spec = req.spec;
        if (req.pool_workers > 0 || req.pool_affinity_given)
            opts.pool_workers = bk::cpu::start_pool_workers(req.pool_workers, req.pool_affinity_given, req.pool_affinity).workers;
        opts.adapt_every = flag_store().adapt_every;
        opts.adapt_decay = flag_store().adapt_decay;
        opts.resident_experts = flag_store().resident_experts;
        opts.prefill_rows = flag_store().prefill_rows;
        opts.kv_int8 = req.kv == "int8";
        opts.vision = req.vision;
        std::string err;
        if (!eng_.load(opts, err)) return {model::Status::Error, err};
        sessions.clear();
        sessions.push_back(std::make_unique<Session>(eng_, opts.spec));
        return {};
    }

private:
    model::ModelDesc desc_;
    Engine eng_;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile&) const override { return {}; }

    model::ModelDesc describe(const GgufFile&) const override {
        const Geometry g;
        model::ModelDesc d;
        d.arch = kArch;
        d.n_layers = 72;
        d.n_embd = g.hidden;
        d.n_vocab = g.vocab;
        d.n_expert = g.n_expert;
        d.n_expert_used = g.top_k;
        d.n_ff_exp = g.shared_ffn;
        d.n_expert_shared = 1;
        d.context_length = kDefaultCtx;
        return d;
    }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Model>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer/vocab.json", "mistral5"}; }
    PreTokenizer pretokenizer() const override { return {"tekken", program::tokenizer::pretok_tekken, true}; }

    // Mistral's v15 call: [TOOL_CALLS]NAME[ARGS]{...}, each call opened by its own [TOOL_CALLS]
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";
        return f;
    }

    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {1, 0, 0}; }
    model::TokenNames token_names() const override {
        model::TokenNames n;
        n.eos = {"</s>"};
        n.image_pad = "[IMG]";   // a run of them holds a picture's rows
        return n;
    }

    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args, program::CommonOptions& o,
                    int& code) const override {
        switch (row.id) {
        case model::Flag::expert_profile_save: o.expert_profile_save = value.text; return true;
        case model::Flag::draft_vocab: flag_store().draft_vocab = value.text; return true;
        case model::Flag::adapt_every: flag_store().adapt_every = (int) std::max<long long>(0, value.number); return true;
        case model::Flag::resident_experts: flag_store().resident_experts = true; return true;
        case model::Flag::adapt_decay: flag_store().adapt_decay = (float) std::clamp(value.real, 0.0, 1.0); return true;
        case model::Flag::drafter:   // the pack's only drafter is its MTP layer
            if (std::string(value.text) == "mtp") return true;
            basalt::log::error("basalt mistral5", "--drafter %s: mistral5 drafts with mtp only", value.text);
            code = 2;
            return true;
        case model::Flag::prefill: {   // rows of one prompt part: auto or a count (under 512: 320-row chunks)
            const std::string v = args.next(row.name);
            if (v == "auto") return true;
            char* end = nullptr;
            const long n = std::strtol(v.c_str(), &end, 10);
            if (end != v.c_str() && *end == '\0' && n > 0) {
                flag_store().prefill_rows = (int) n;
                return true;
            }
            basalt::log::error("basalt mistral5", "--prefill %s: mistral5 takes auto or a row count", v.c_str());
            code = 2;
            return true;
        }
        default: return false;
        }
    }

    model::KvFormats kv_formats() const override { return {{"bf16"}, {"int8"}}; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt mistral5")) return code;
        const bool mtp = pack_has_mtp(o.model);
        if (!o.spec_given) o.spec = mtp ? kDefaultSpec : 0;
        if (o.spec > kMaxWindow) {
            basalt::log::warn("basalt mistral5", "--spec %d capped at %d", o.spec, kMaxWindow);
            o.spec = kMaxWindow;
        }
        if (o.spec >= 2 && o.spec_oracle.empty() && !mtp) {
            basalt::log::warn("basalt mistral5", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? std::min(o.spec, kMaxWindow) : 0;
        return pack_has_mtp(o.model) ? kDefaultSpec : 0;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::mistral5
