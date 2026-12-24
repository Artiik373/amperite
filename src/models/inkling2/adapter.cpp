// Inkling 2 adapter: registers the architecture, validates and describes the file from its `inkling2.*` metadata, and
// loads the pack into an InklingModel.
#include "models/inkling2/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/pretok_o200k.hpp"
#include "models/inkling2/dflash2.hpp"   // DSPARK HOOK
#include "models/inkling2/dspark.hpp"   // DSPARK HOOK
#include "models/inkling2/meta.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/sizing.hpp"

#include <cstdlib>

namespace basalt::models::inkling2 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<InklingModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "inkling2"}; }
    // A call is its own block: <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>.
    // A block that opens with a name, not a content tag, starts a call.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<|message_model|>";
        f.fn_mid = "<|content_invoke_tool_json|>{\"name\":{name},\"args\":";
        f.fn_close = "}";
        f.call_close = "<|end_message|>";
        f.json_args = true;
        f.sorted_args = true;   // the template writes a call's arguments with dictsort
        f.trigger_pattern = "<\\|message_model\\|>[^<]";
        return f;
    }
    // A reply is a list of blocks, each opened by <|message_model|> and ended by <|end_message|>: thinking blocks
    // (<|content_thinking|>), then the answer (<|content_text|>, or text right after the header).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.header = "<|message_model|>";
        f.think_open = "<|content_thinking|>";
        f.think_close = "<|end_message|>";
        f.answer_open = "<|content_text|>";
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"inkling2", program::tokenizer::pretok_o200k, kIgnoreMerges}; }
    // GGUF-converted packs from llama.cpp may name the o200k pre-tokenizer `gpt-4o` instead of `inkling2`.
    std::vector<PreTokenizer> pretokenizers() const override {
        PreTokenizer t = pretokenizer();
        t.name = "gpt-4o";
        return {pretokenizer(), t};
    }
    // peer: the second card holds and computes experts the main card cannot (model.hpp peer_held); split: it runs the later layers (card_of)
    int max_slots() const override { return basalt::kernels::kWindowSegsMax; }   // segments of one batch window
    // an idle slot on the KV pool costs its counters alone
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // on two cards (a gpu-mode) a prompt reads alone (Session::prefill_window_rows)
    bool reads_beside(const program::CommonOptions& o) const override { return o.gpu_mode.find_first_not_of(" \t") == std::string::npos; }
    program::GpuModes gpu_modes() const override { return {2, 2, 0}; }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { inkling2::plan_memory(ask, out); }

    // --kv: the attention caches; --loopcd; --qsa-*: the QSA indexer; --spec, --draft-log: drafter windows
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int&) const override {
        switch (row.id) {
        case model::Flag::draft_vocab: dflash2_vocab_file() = value.text; return true;   // DSPARK HOOK
        case model::Flag::loopcd: {   // LoopCD (arXiv 2610.02185): hidden:W, logits:W or adaptive:WMAX
            const std::string v = value.text;
            const size_t c = v.find(':');
            const std::string m = v.substr(0, c);
            o.loopcd = m == "hidden" ? 1 : m == "logits" ? 2 : m == "adaptive" ? 3 : -1;
            o.loopcd_w = c == std::string::npos ? -1.f : (float) std::atof(v.c_str() + c + 1);
            return true;
        }
        case model::Flag::qsa_indexer: o.qsa_indexer = value.text; return true;
        case model::Flag::qsa_budget: o.qsa_budget = (int) value.number; return true;
        case model::Flag::qsa_local: o.qsa_local = (int) value.number; return true;
        case model::Flag::qsa_sink: o.qsa_sink = (int) value.number; return true;
        default: return false;
        }
    }

    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"int8"}, {"nvfp4"}}; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.loopcd < 0 || (o.loopcd > 0 && !(o.loopcd_w > 0 && o.loopcd_w <= 4))) {
            basalt::log::error("basalt inkling2", "--loopcd: hidden:W, logits:W or adaptive:WMAX, W in (0, 4]");
            return 2;
        }
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt inkling2")) return code;
        if (!o.qsa_indexer.empty() && (o.qsa_sink < 0 || o.qsa_local < 0 || o.qsa_budget % 4 || o.qsa_sink % 4 || o.qsa_local % 4 ||
                                       o.qsa_budget <= o.qsa_sink + o.qsa_local)) {
            basalt::log::error("basalt inkling2", "--qsa-budget %d, --qsa-local %d, --qsa-sink %d: multiples of 4, the budget above the other two",
                               o.qsa_budget, o.qsa_local, o.qsa_sink);
            return 2;
        }
        dspark_finish_flags(o);   // DSPARK HOOK
        return std::nullopt;
    }

    // <|content_model_end_sampling|> ends a reply, <|message_user|> opens the user's turn, runs of <|unused_200054|> hold a
    // picture's rows.
    model::TokenNames token_names() const override {
        return {{"<|content_model_end_sampling|>"}, "<|message_user|>", "<|unused_200054|>", "", "", ""};
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::inkling2
