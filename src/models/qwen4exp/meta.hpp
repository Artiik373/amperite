// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <stdexcept>
#include <string>

namespace basalt::models::qwen4exp {

/// The model's geometry from the file's metadata; a key the file does not carry keeps Flash-Next's value.
/// `block_count` counts the MTP block too, which is not a layer of the main model.
inline core::ModelGeometry geometry_from_meta(const GgufFile& g) {
    core::ModelGeometry m;
    auto set = [&](const char* key, int64_t& field) {
        if (const MetaValue* v = g.get(std::string("qwen4exp.") + key)) field = (int64_t) v->u;
    };
    set("block_count", m.n_layers);
    int64_t nextn = 0;
    set("nextn_predict_layers", nextn);
    m.n_layers -= nextn;
    set("embedding_length", m.n_embd);
    set("full_attention_interval", m.qsa_interval);
    set("ssm.state_size", m.ssm_state_size);
    set("ssm.group_count", m.ssm_k_heads);
    set("ssm.time_step_rank", m.ssm_v_heads);
    set("ssm.conv_kernel", m.ssm_d_conv);
    set("ssm.inner_size", m.ssm_value_dim);
    m.ssm_conv_channels = 2 * m.ssm_state_size * m.ssm_k_heads + m.ssm_value_dim;
    set("attention.head_count", m.n_head);
    set("attention.head_count_kv", m.n_head_kv);
    set("attention.key_length", m.head_dim);
    set("attention.indexer.head_count", m.idx_q_heads);
    set("attention.indexer.key_length", m.idx_key_dim);
    set("hyper_connection.count", m.hc);
    set("hyper_connection.low_rank", m.hc_lr);
    set("expert_count", m.n_expert);
    set("expert_used_count", m.n_expert_used);
    set("expert_feed_forward_length", m.n_ff);
    set("embedding_length_per_layer_input", m.ple_dim);
    int64_t shared_ff = m.n_ff;   // prefill sizes the shared expert's buffers with the routed width
    set("expert_shared_feed_forward_length", shared_ff);
    if (shared_ff != m.n_ff) throw std::runtime_error("the shared expert's width differs from the routed experts'");
    return m;
}

/// The PLE hash constants from the metadata.  False with `err` empty when the file carries none of them; false with
/// `err` set when they are there but do not fit the hash (16 heads, 3 multipliers, offsets the running sum of sizes).
inline bool ple_consts_from_meta(const GgufFile& g, kernels::PleConsts& c, std::string& err) {
    const MetaValue* m = g.get("qwen4exp.ple.layer_multipliers");
    const MetaValue* v = g.get("qwen4exp.ple.head_vocab_sizes");
    const MetaValue* o = g.get("qwen4exp.ple.head_offsets");
    if (!m && !v && !o) return false;
    if (!m || !v || !o || m->items.size() != kernels::NGRAM_SIZE || v->items.size() != kernels::PLE_N_HEADS ||
        o->items.size() != kernels::PLE_N_HEADS) {
        err = "qwen4exp.ple hash constants are incomplete";
        return false;
    }
    const struct { const char* key; uint64_t want; } fixed[] = {
        {"qwen4exp.ple.ngram_size", kernels::NGRAM_SIZE}, {"qwen4exp.ple.heads_per_ngram", kernels::HEADS_PER_NGRAM},
        {"qwen4exp.ple.conv_kernel", kernels::PLE_CONV_KERNEL}, {"qwen4exp.ple.eos_token_id", kernels::PLE_EOS_TOKEN_ID}};
    for (const auto& f : fixed) {
        const MetaValue* x = g.get(f.key);
        if (x && x->u != f.want) {
            err = std::string(f.key) + " is " + std::to_string(x->u) + ", the engine's PLE hash needs " + std::to_string(f.want);
            return false;
        }
    }
    uint64_t sum = 0;
    for (int i = 0; i < kernels::NGRAM_SIZE; ++i) c.mult[i] = m->items[i].u;
    for (int i = 0; i < kernels::PLE_N_HEADS; ++i) {
        c.vocab[i] = v->items[i].u;
        c.offset[i] = o->items[i].u;
        if (c.offset[i] != sum || c.vocab[i] == 0) {
            err = "qwen4exp.ple.head_offsets is not the running sum of head_vocab_sizes";
            return false;
        }
        sum += c.vocab[i];
    }
    return true;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this adapter requires 'qwen4exp'";
    for (const char* key : {"qwen4exp.block_count", "qwen4exp.embedding_length", "qwen4exp.expert_count",
                            "qwen4exp.expert_used_count", "qwen4exp.attention.head_count",
                            "qwen4exp.attention.head_count_kv"})
        if (!g.get(key)) return std::string("missing ") + key;
    const core::ModelGeometry m = geometry_from_meta(g);
    if (m.n_layers <= 0 || m.qsa_interval <= 0 || m.n_layers % m.qsa_interval != 0)
        return "qwen4exp.block_count " + std::to_string(m.n_layers) + " is not whole groups of the full attention interval";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    const core::ModelGeometry m = geometry_from_meta(g);
    model::ModelDesc d;
    d.arch = "qwen4exp";
    d.n_layers = m.n_layers;
    d.n_embd = m.n_embd;
    d.n_expert = m.n_expert;
    d.n_expert_used = m.n_expert_used;
    d.n_ff_exp = m.n_ff;
    d.n_vocab = 248320;
    return d;
}

}  // namespace basalt::models::qwen4exp
