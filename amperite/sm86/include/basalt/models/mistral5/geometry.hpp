// basalt/models/mistral5/geometry.hpp - the shape of Mistral 5 Nano and its block plan, read from the release's
// `hybrid_layer_pattern` and `dsa.sharing`. No device code, no I/O.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Geometry {
    int hidden = 3072;
    int vocab = 262144;
    int streams = 3;
    int dense_ffn = 12288;
    int shared_ffn = 4096;       ///< expert_hidden_dim * num_shared_experts
    int n_expert = 512;
    int top_k = 10;
    int latent = 768;
    float routed_scale = 3.16f;
    float clamp = 16.0f;
    int attn_heads = 16;
    int attn_dim = 256;
    int index_heads = 4;
    int index_dim = 128;
    int index_topk = 2048;
    GdpDims gdp;
    WideDims wide;
    int mtp_depth = 3;
    std::string pattern;         ///< one character per sublayer: M * - E
    std::vector<std::string> sharing;  ///< `dsa.sharing`, one word per sublayer: off, full or shared
};

enum class Mixer { Gdp, Attention };
enum class Ffn { None, Dense, Moe };

/// One decoder block: a mixer and at most one FFN. Sublayer numbers index the pattern and name the checkpoint's tensors.
struct Block {
    int index = 0;
    Mixer mixer = Mixer::Gdp;
    Ffn ffn = Ffn::None;
    int mixer_sublayer = 0;
    int ffn_sublayer = -1;
    bool sparse = false;       ///< attention that reads an index list
    bool has_indexer = false;  ///< attention with its own indexer
    int index_from = -1;       ///< block whose indexer supplies the list (attention blocks that are sparse)

    /// The `layers.N.` of the mixer's, the connections' (`attention_connection`), the MoE's and the shortcut's tensors.
    int mixer_layer() const { return mixer_sublayer; }
    /// The `layers.N.` of a dense FFN's tensors and its `ffn_connection`; a MoE keeps its `ffn_connection` with the mixer.
    int ffn_layer() const { return ffn == Ffn::Dense ? ffn_sublayer : mixer_sublayer; }
};

/// Splits the pattern into blocks. A feed-forward belongs to the mixer before it; anything else is an error.
inline std::vector<Block> plan_blocks(const std::string& pattern, const std::vector<std::string>& sharing) {
    std::vector<Block> blocks;
    int last_indexer = -1;
    for (int i = 0; i < (int) pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == 'M' || c == '*') {
            Block b;
            b.index = (int) blocks.size();
            b.mixer = c == 'M' ? Mixer::Gdp : Mixer::Attention;
            b.mixer_sublayer = i;
            if (c == '*') {
                const std::string mode = i < (int) sharing.size() ? sharing[i] : "off";
                if (mode == "full") {
                    b.sparse = b.has_indexer = true;
                    b.index_from = b.index;
                    last_indexer = b.index;
                } else if (mode == "shared") {
                    if (last_indexer < 0) throw std::runtime_error("mistral5: a shared indexer before any indexer");
                    b.sparse = true;
                    b.index_from = last_indexer;
                } else if (mode != "off") {
                    throw std::runtime_error("mistral5: unknown dsa.sharing word '" + mode + "'");
                }
            }
            blocks.push_back(b);
        } else if (c == '-' || c == 'E') {
            if (blocks.empty() || blocks.back().ffn != Ffn::None)
                throw std::runtime_error(std::string("mistral5: '") + c + "' at sublayer " + std::to_string(i) +
                                         " has no mixer to follow");
            blocks.back().ffn = c == '-' ? Ffn::Dense : Ffn::Moe;
            blocks.back().ffn_sublayer = i;
        } else {
            throw std::runtime_error(std::string("mistral5: unexpected '") + c + "' in the layer pattern");
        }
    }
    return blocks;
}

}  // namespace basalt::models::mistral5
