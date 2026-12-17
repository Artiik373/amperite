// basalt/models/mistral5/weights.hpp - the checkpoint tensor names of Mistral 5 Nano, by block, as the pack carries them.
#pragma once

#include <string>
#include <vector>

namespace basalt::models::mistral5 {

inline std::string layer_prefix(int layer) { return "layers." + std::to_string(layer) + "."; }

/// The tensors of a gated-delta-product mixer at checkpoint layer `l`. q, k and v have a convolution each: the host joins them
/// into the [channels][4] weight gdp_conv reads, in q, k, v order (a layout join, no value changes).
inline std::vector<std::string> gdp_names(int l) {
    const std::string p = layer_prefix(l) + "attention.";
    std::vector<std::string> v;
    for (const char* s : {"decay.A_log", "decay.dt_bias", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "o_norm.weight",
                          "w_beta.weight", "w_decay.weight", "wq.weight", "wk.weight", "wv.weight", "wo_gate.weight", "wo.weight"})
        v.push_back(p + s);
    return v;
}

/// The tensors of an attention mixer with its DSA indexer. Each projection also has `<name>.qscale_weight`, carried, not read.
inline std::vector<std::string> attention_names(int l, const std::string& root = "layers.") {
    const std::string p = root + std::to_string(l) + ".attention.";
    std::vector<std::string> v;
    for (const char* s : {"wq.weight", "wk.weight", "wv.weight", "wo.weight", "indexer.wq_b.weight", "indexer.wk.weight",
                          "indexer.weights_proj.weight", "indexer.q_input_norm.weight", "indexer.q_input_norm.bias",
                          "indexer.k_norm.weight", "indexer.k_norm.bias"})
        v.push_back(p + s);
    return v;
}

/// The wide-residual tensors of a block: the mixer's and the feed-forward's read and write logits and the norms.
inline std::vector<std::string> connection_names(int mixer_layer, int ffn_layer, bool moe) {
    const std::string a = layer_prefix(mixer_layer), f = layer_prefix(ffn_layer);
    std::vector<std::string> v = {a + "attention_norm.weight",
                                  a + "attention_connection.reader.read_logit",
                                  a + "attention_connection.writer.write_logit",
                                  a + "attention_connection.writer.discount.retention_logit"};
    if (ffn_layer >= 0) {
        for (const char* s : {"ffn_norm.weight", "ffn_connection.reader.read_logit", "ffn_connection.writer.write_logit",
                              "ffn_connection.writer.discount.retention_logit"})
            v.push_back((moe ? a : f) + s);
    }
    return v;
}

/// The latent-MoE tensors under the mixer's layer: router, bias, latent projections and norm, shared expert, shortcut.
inline std::vector<std::string> moe_names(int l, const std::string& root = "layers.") {
    const std::string p = root + std::to_string(l) + ".";
    std::vector<std::string> v;
    for (const char* s : {"gate.weight", "router_biases", "routed_expert_norm.weight", "routed_expert_up_proj.weight",
                          "routed_expert_down_proj.weight", "shared_experts.w1.weight", "shared_experts.w2.weight",
                          "shortcut_moe_pre_norm.weight", "shortcut_moe_reader.read_logit"})
        v.push_back(p + s);
    return v;
}

/// The dense feed-forward tensors under its own layer.
inline std::vector<std::string> dense_names(int l) {
    const std::string p = layer_prefix(l) + "ffn.ffn.";
    return {p + "w1.weight", p + "w2.weight"};
}

/// The tensors outside the blocks.
inline std::vector<std::string> global_names() {
    return {"tok_embeddings.weight", "output.weight", "norm.weight", "wide_residual_readout.read_logit"};
}

/// The MTP head: the projection of [norm_e(embedding), norm_h(hidden)] and the three norms. Its block is `mtp_layers.0`.
inline std::vector<std::string> mtp_names() {
    return {"mtp_linear.weight", "mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"};
}

}  // namespace basalt::models::mistral5
