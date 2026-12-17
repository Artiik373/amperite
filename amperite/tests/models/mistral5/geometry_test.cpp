// The block plan of Mistral 5 Nano from its real pattern and sharing list, and the checkpoint layer numbers of its tensors.
#include "basalt/models/mistral5/geometry.hpp"
#include "basalt/models/mistral5/weights.hpp"

#include <cstdio>
#include <set>
#include <sstream>

using namespace basalt::models::mistral5;

namespace {

int g_fail = 0;
void expect(const char* what, bool ok) {
    std::printf("%-52s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    const std::string pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    const std::string sharing_text =
        "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,"
        "off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,"
        "off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off";
    std::vector<std::string> sharing;
    std::stringstream ss(sharing_text);
    for (std::string w; std::getline(ss, w, ',');) sharing.push_back(w);
    expect("pattern and sharing have 72 entries", pattern.size() == 72 && sharing.size() == 72);

    const auto blocks = plan_blocks(pattern, sharing);
    int gdp = 0, attn = 0, moe = 0, dense = 0, none = 0, indexers = 0;
    for (const auto& b : blocks) {
        (b.mixer == Mixer::Gdp ? gdp : attn)++;
        (b.ffn == Ffn::Moe ? moe : b.ffn == Ffn::Dense ? dense : none)++;
        indexers += b.has_indexer;
    }
    expect("40 blocks: 32 GDP and 8 attention", blocks.size() == 40 && gdp == 32 && attn == 8);
    expect("28 MoE, 4 dense, 8 without a feed-forward", moe == 28 && dense == 4 && none == 8);
    expect("8 attention blocks, each with its own indexer", indexers == 8);

    // the layer numbers the release uses: gate / experts / shortcut under the mixer, dense FFN under its own sublayer
    std::set<int> gate_layers, dense_layers, mixer_layers;
    for (const auto& b : blocks) {
        mixer_layers.insert(b.mixer_layer());
        if (b.ffn == Ffn::Moe) gate_layers.insert(b.ffn_layer());
        if (b.ffn == Ffn::Dense) dense_layers.insert(b.ffn_layer());
    }
    const std::set<int> want_gate = {5,  7,  9,  12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34,
                                     36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66};
    expect("MoE tensors sit at the 28 layer numbers of the index", gate_layers == want_gate);
    expect("dense FFN tensors sit at layers 1 3 69 71", dense_layers == std::set<int>({1, 3, 69, 71}));
    expect("40 distinct mixer layer numbers", mixer_layers.size() == 40);

    bool threw = false;
    try {
        plan_blocks("ME-", sharing);
    } catch (const std::exception&) {
        threw = true;
    }
    expect("a second feed-forward after one mixer is refused", threw);

    expect("a GDP mixer names 13 tensors", gdp_names(0).size() == 13);
    expect("an attention mixer names 11 tensors", attention_names(5).size() == 11);
    expect("a MoE block names its connections under the mixer layer",
           connection_names(5, 7, true)[4] == "layers.5.ffn_norm.weight");
    expect("a dense block names its connections under its own layer",
           connection_names(0, 1, false)[4] == "layers.1.ffn_norm.weight");
    expect("a block without a feed-forward names 4 connection tensors", connection_names(2, -1, false).size() == 4);

    const ExpertDims ed;
    expect("expert blob is 3342336 bytes", expert_blob_bytes(ed) == 3342336);
    std::printf("geometry_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
