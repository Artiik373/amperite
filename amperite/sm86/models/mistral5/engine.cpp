// Mistral 5 Nano runtime (see basalt/models/mistral5/engine.hpp). One sequence; every projection is a BF16 GEMV (up to
// kMaxWindow rows) or the tensor-core linear; the routed experts are MXFP4 blobs read in place from pinned host memory or from
// VRAM slots.
#include "basalt/models/mistral5/engine.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/models/mistral5/numerics.hpp"
#include "basalt/models/mistral5/weights.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {

namespace K = basalt::kernels;
constexpr int kChunk = 256;   ///< rows of one forward call
constexpr int kExperts = 512;

#define CK(x)                                                                         \
    do {                                                                              \
        const cudaError_t e_ = (x);                                                   \
        if (e_ != cudaSuccess) {                                                      \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                    \
            return false;                                                             \
        }                                                                             \
    } while (0)

// for code the forward's try block catches
#define CKT(x)                                                                        \
    do {                                                                              \
        const cudaError_t e_ = (x);                                                   \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); \
    } while (0)

bool dtype_is(const std::string& dt, const char* a, const char* b) {
    std::string l = dt;
    for (char& c : l) c = (char) std::tolower((unsigned char) c);
    return l == a || l == b;
}
bool is_bf16(const std::string& dt) { return dtype_is(dt, "bf16", "bfloat16"); }
bool is_f32(const std::string& dt) { return dtype_is(dt, "f32", "float32"); }

struct Info {
    std::string section, dtype;
    uint64_t off = 0, bytes = 0;
};

/// The wide-residual tensors of one connection (a mixer's or a feed-forward's).
struct Conn {
    const uint16_t *read = nullptr, *write = nullptr, *keep = nullptr, *norm = nullptr;
};

struct BlockW {
    Block plan;
    Conn attn, ffn;
    // GDP
    const uint16_t *wqkv = nullptr, *wz = nullptr, *wdb = nullptr, *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr,
                   *o_norm = nullptr, *wo = nullptr;
    float *hist = nullptr, *state = nullptr;   // this layer's views of the GDP state
    float *rec_qkv = nullptr, *rec_db = nullptr, *rec_z = nullptr;
    // attention and its indexer
    const uint16_t *aq = nullptr, *ak = nullptr, *av = nullptr, *ao = nullptr, *iq_b = nullptr, *ik = nullptr, *iw = nullptr,
                   *ik_ln_w = nullptr, *ik_ln_b = nullptr;
    const float *iq_ln_w = nullptr, *iq_ln_b = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
    uint8_t* kcodes = nullptr;
    float* kscale = nullptr;
    // dense FFN, shared expert
    const uint16_t *w1 = nullptr, *w2 = nullptr;
    // latent MoE
    const uint16_t* gate_bf = nullptr;
    const float *gate_f = nullptr, *bias = nullptr, *routed_norm = nullptr;
    const uint16_t *down = nullptr, *up = nullptr, *sw1 = nullptr, *sw2 = nullptr;
    Conn shortcut;   // read logit and pre-norm of the shortcut read
    int expert_block = -1;
    // plain-residual norms of the drafter's block
    const float *attn_norm_f = nullptr, *ffn_norm_f = nullptr, *shortcut_norm_f = nullptr;
};

}  // namespace

struct Engine::Impl {
    Geometry g;
    EngineOptions opt;
    cudaStream_t st = nullptr;
    std::vector<void*> allocs;
    std::vector<void*> host_allocs;
    std::vector<Block> plan;
    std::vector<BlockW> B;
    BlockW mtp;
    bool has_mtp = false, mtp_on = false;
    std::map<std::string, Info> tab;
    core::ModelFile mf;
    void* stage = nullptr;
    static constexpr size_t kStage = 64u << 20;
    // globals
    const uint16_t *embd = nullptr, *head = nullptr, *out_norm = nullptr, *readout = nullptr;
    // drafter globals
    const uint16_t* mtp_linear = nullptr;
    const float *mtp_norm = nullptr, *mtp_norm_e = nullptr, *mtp_norm_h = nullptr;
    // state
    int n_gdp = 0;
    float *gdp_mem = nullptr, *gdp_snap = nullptr;
    size_t gdp_layer_floats = 0;
    int64_t state_pos = 0, win_pos = 0;
    int win_n = 0;
    bool has_snap = false;
    // activations
    float *x = nullptr, *S = nullptr, *xn = nullptr, *xf = nullptr, *xs = nullptr, *upd = nullptr, *extra = nullptr, *xo = nullptr;
    float *qkv = nullptr, *cv = nullptr, *db = nullptr, *z = nullptr, *go = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr, *xln = nullptr, *iq = nullptr, *iw = nullptr, *ik = nullptr,
          *wq8 = nullptr, *idx_ws = nullptr, *attn_ws = nullptr;
    uint8_t* q8 = nullptr;
    int32_t *idx = nullptr, *d_tok = nullptr, *pin_tok = nullptr, *ids = nullptr, *n_groups = nullptr, *pick = nullptr,
            *pin_pick = nullptr;
    float *h = nullptr, *sh = nullptr, *rlog = nullptr, *rw = nullptr, *lat = nullptr, *lat2 = nullptr, *routed = nullptr,
          *y_ws = nullptr, *logit = nullptr;
    uint16_t* h_ws = nullptr;
    ExpertGroup* groups = nullptr;
    int idx_rows = 1;
    // experts
    std::vector<uint8_t*> host_experts;
    void* slots = nullptr;
    int n_slots = 0, n_eblocks = 0;
    size_t blob = 0;
    uint32_t* heat = nullptr;             // device [blocks][512] router picks; null: not counted
    // The experts the router picked that are not in VRAM are copied into `staging` by DMA, which moves more than twice
    // the bytes a kernel reads from mapped host memory in the same time. The staging has two halves: one is filled while
    // the groups of the other run.
    static constexpr int kStageHalf = 24;     // blobs of a half
    cudaStream_t copy_st = nullptr;
    cudaEvent_t ready[2] = {}, used[2] = {};  // a half's copies are in; its groups have run
    uint8_t* staging = nullptr;               // [2 * kStageHalf] blobs
    std::vector<int> pick_count;              // host: rows that picked each expert of a layer
    const uint8_t** stage_tab = nullptr;      // device [512] pointers: the layer's row with the staged experts patched in
    const uint8_t** stage_tab_h = nullptr;    // pinned copy of it
    int32_t* ids_h = nullptr;                 // pinned [kChunk * top_k]
    std::vector<const uint8_t*> tab_host;     // [blocks][512] where each expert is read from without staging
    std::vector<uint8_t> resident;        // [blocks][512] 1 when the expert has a VRAM slot
    std::vector<std::pair<int32_t, int32_t>> prior;   // the profile the slots were placed from
    // drafter state
    float* tap = nullptr;                 // [kMaxWindow][hidden] readout rows of the last window
    int32_t tap_tok[kMaxWindow] = {};
    int64_t tap_pos = 0;
    int tap_n = 0;
    int64_t mtp_pos = 0;                  // next position of the drafter's own caches
    float* pend_h = nullptr;              // the last prompt row's readout, waiting for its next token
    bool pend = false;
    int pending_drafts = 0;
    float *dh = nullptr, *cat = nullptr, *mtp_logit = nullptr;   // the drafter's last block output [H]; its input rows [R][2H]
    int32_t draft_ids[kMaxWindow] = {};
    float draft_conf[kMaxWindow] = {};

    WideDims wd;
    GdpDims gd;
    IndexDims ixd;
    AttnDims ad;
    ExpertDims ed;

    template <typename T>
    bool alloc(T*& p, size_t n, std::string& err) {
        CK(cudaMalloc((void**) &p, std::max<size_t>(n, 1) * sizeof(T)));
        CK(cudaMemsetAsync(p, 0, std::max<size_t>(n, 1) * sizeof(T), st));
        allocs.push_back(p);
        return true;
    }

    // ------------------------------------------------------------------------------------------------ loading
    bool index_pack(std::string& err);
    const void* take(std::initializer_list<std::string> names, bool widen, uint64_t expect, std::string& err);
    bool load_block(BlockW& b, std::string& err);
    bool load_mtp(std::string& err);
    bool load_experts(std::string& err);

    // --------------------------------------------------------------------------------------------------- forward
    void linear(const float* in, const uint16_t* w, float* out, int n, int n_in, int n_out, bool round_out);
    void gdp_mixer(BlockW& b, const float* in, int n, bool record);
    void attn_mixer(BlockW& b, const float* in, int n, int64_t pos);
    void dense_ffn(BlockW& b, const float* in, int n);
    void moe_ffn(BlockW& b, const float* in, const float* shortcut, int n);
    void save_profile();
    bool run(const int32_t* tokens, int n, int64_t pos, bool record, int logit_rows, std::string& err);
    bool settle(int64_t pos, std::string& err);
    bool keep_rows(int rows, std::string& err);
    void head_rows(const float* rows, int n, float* dst);
    // drafter
    bool mtp_feed(const int32_t* next_tok, const float* hidden, int n, int64_t pos0, bool draft, std::string& err);
    bool mtp_catch_up(int32_t next, int64_t pos, bool draft, std::string& err);
};

Engine::Engine() : d_(new Impl) {}
Engine::~Engine() {
    if (!d_) return;
    d_->save_profile();
    for (void* p : d_->allocs) cudaFree(p);
    for (void* p : d_->host_allocs) cudaFreeHost(p);
    if (d_->slots) cudaFree(d_->slots);
    if (d_->stage) cudaFreeHost(d_->stage);
}

const Geometry& Engine::geometry() const { return d_->g; }
const float* Engine::logits() const { return d_->logit; }
int Engine::max_ctx() const { return d_->opt.max_ctx; }
int Engine::chunk_rows() const { return kChunk; }
bool Engine::mtp_active() const { return d_->mtp_on; }
int Engine::cached_experts() const { return d_->n_slots; }
int Engine::total_experts() const { return d_->n_eblocks * kExperts; }
void* Engine::cuda_stream() const { return d_->st; }
void Engine::sync() const { cudaStreamSynchronize(d_->st); }

int64_t Engine::kv_bytes() const {
    const Impl& D = *d_;
    int n_attn = 0;
    for (const Block& b : D.plan) n_attn += b.mixer == Mixer::Attention;
    n_attn += D.mtp_on ? 1 : 0;
    return (int64_t) n_attn * D.opt.max_ctx * (D.g.attn_dim * 4 + D.g.index_dim + 4);
}

// ------------------------------------------------------------------------------------------------------ loading

bool Engine::Impl::index_pack(std::string& err) {
    const core::Json* tens = mf.meta().get("tensors");
    if (!tens || !tens->is_object()) {
        err = "the pack has no tensor index";
        return false;
    }
    for (const char* sec : {"trunk", "mtp"}) {
        const core::Json* s = tens->get(sec);
        if (!s || !s->is_object()) continue;
        for (const auto& [name, t] : s->members) {
            const core::Json *dt = t.get("dtype"), *off = t.get("offset"), *by = t.get("bytes");
            if (!dt || !off || !by) {
                err = "tensor " + name + " has no dtype, offset or bytes";
                return false;
            }
            tab[name] = {sec, dt->s, (uint64_t) off->i64(), (uint64_t) by->i64()};
        }
    }
    return true;
}

/// The tensors `names` as one device buffer, their bytes joined in order (a layout join: no value changes). `widen`: BF16
/// values widened to fp32 (exact); an F32 tensor is copied as it is. `expect`: the total bytes, 0 for any.
const void* Engine::Impl::take(std::initializer_list<std::string> names, bool widen, uint64_t expect, std::string& err) {
    uint64_t total = 0;
    for (const std::string& n : names) {
        auto it = tab.find(n);
        if (it == tab.end()) {
            err = "tensor " + n + " is not in the pack";
            return nullptr;
        }
        const bool b16 = is_bf16(it->second.dtype), f32 = is_f32(it->second.dtype);
        if (!(b16 || (widen && f32))) {
            err = "tensor " + n + " has dtype " + it->second.dtype;
            return nullptr;
        }
        total += it->second.bytes;
    }
    if (expect && total != expect) {
        err = "tensors starting at " + *names.begin() + " hold " + std::to_string(total) + " bytes, expected " + std::to_string(expect);
        return nullptr;
    }
    if (!stage && cudaHostAlloc(&stage, kStage, cudaHostAllocPortable) != cudaSuccess) {
        err = "cannot allocate the load staging buffer";
        return nullptr;
    }
    if (widen) {
        std::vector<float> out;
        std::vector<uint8_t> raw;
        for (const std::string& n : names) {
            const Info& in = tab[n];
            raw.resize(in.bytes);
            if (!core::read_range_at(mf.range(in.section), in.off, raw.data(), in.bytes, err)) return nullptr;
            if (is_bf16(in.dtype)) {
                for (size_t i = 0; i + 2 <= raw.size(); i += 2) {
                    uint16_t b;
                    std::memcpy(&b, &raw[i], 2);
                    out.push_back(bf16_to_f32(b));
                }
            } else {
                const size_t at = out.size();
                out.resize(at + raw.size() / 4);
                std::memcpy(&out[at], raw.data(), raw.size());
            }
        }
        float* dev = nullptr;
        if (!alloc(dev, out.size(), err)) return nullptr;
        // on the stream of alloc()'s zeroing: a copy on another stream can land before it and be wiped
        if (cudaMemcpyAsync(dev, out.data(), out.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            err = "upload of " + *names.begin() + " failed";
            return nullptr;
        }
        return dev;
    }
    uint8_t* dev = nullptr;
    if (cudaMalloc((void**) &dev, total) != cudaSuccess) {
        err = "out of VRAM loading " + *names.begin();
        return nullptr;
    }
    allocs.push_back(dev);
    uint64_t at = 0;
    for (const std::string& n : names) {
        const Info& in = tab[n];
        for (uint64_t done = 0; done < in.bytes; done += kStage) {
            const uint64_t c = std::min<uint64_t>(kStage, in.bytes - done);
            if (!core::read_range_at(mf.range(in.section), in.off + done, stage, c, err)) return nullptr;
            if (cudaMemcpyAsync(dev + at + done, stage, c, cudaMemcpyHostToDevice, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                err = "upload of " + n + " failed";
                return nullptr;
            }
        }
        at += in.bytes;
    }
    return dev;
}

bool Engine::Impl::load_block(BlockW& b, std::string& err) {
    const Block& p = b.plan;
    const std::string a = layer_prefix(p.mixer_layer());
    const uint64_t H = g.hidden;
    auto bf = [&](std::initializer_list<std::string> n, uint64_t expect = 0) { return (const uint16_t*) take(n, false, expect, err); };
    auto fl = [&](std::initializer_list<std::string> n, uint64_t expect = 0) { return (const float*) take(n, true, expect, err); };
    b.attn = {bf({a + "attention_connection.reader.read_logit"}), bf({a + "attention_connection.writer.write_logit"}),
              bf({a + "attention_connection.writer.discount.retention_logit"}), bf({a + "attention_norm.weight"}, H * 2)};
    if (!err.empty()) return false;
    const std::string at = a + "attention.";
    if (p.mixer == Mixer::Gdp) {
        const int C = gd.channels();
        b.wqkv = bf({at + "wq.weight", at + "wk.weight", at + "wv.weight"}, (uint64_t) C * H * 2);
        b.wz = bf({at + "wo_gate.weight"}, (uint64_t) gd.out_dim() * H * 2);
        b.wdb = bf({at + "w_decay.weight", at + "w_beta.weight"}, (uint64_t) (gd.heads + gd.heads * gd.hh) * H * 2);
        b.conv = bf({at + "q_conv1d.weight", at + "k_conv1d.weight", at + "v_conv1d.weight"}, (uint64_t) C * gd.conv * 2);
        b.a_log = bf({at + "decay.A_log"}, (uint64_t) gd.heads * 2);
        b.dt_bias = bf({at + "decay.dt_bias"}, (uint64_t) gd.heads * 2);
        b.o_norm = bf({at + "o_norm.weight"}, (uint64_t) gd.out_dim() * 2);
        b.wo = bf({at + "wo.weight"}, (uint64_t) H * gd.out_dim() * 2);
    } else {
        const uint64_t QD = (uint64_t) g.attn_heads * g.attn_dim;
        b.aq = bf({at + "wq.weight"}, QD * H * 2);
        b.ak = bf({at + "wk.weight"}, (uint64_t) g.attn_dim * H * 2);
        b.av = bf({at + "wv.weight"}, (uint64_t) g.attn_dim * H * 2);
        b.ao = bf({at + "wo.weight"}, H * QD * 2);
        if (!p.has_indexer) {
            err = "attention at sublayer " + std::to_string(p.mixer_sublayer) + " has no indexer; only sparse attention is run";
            return false;
        }
        const std::string ix = at + "indexer.";
        const uint64_t IQ = (uint64_t) g.index_heads * g.index_dim;
        b.iq_b = bf({ix + "wq_b.weight"}, IQ * H * 2);
        b.ik = bf({ix + "wk.weight"}, (uint64_t) g.index_dim * H * 2);
        b.iw = bf({ix + "weights_proj.weight"}, (uint64_t) g.index_heads * H * 2);
        b.iq_ln_w = fl({ix + "q_input_norm.weight"}, H * 2);
        b.iq_ln_b = fl({ix + "q_input_norm.bias"}, H * 2);
        b.ik_ln_w = bf({ix + "k_norm.weight"}, (uint64_t) g.index_dim * 2);
        b.ik_ln_b = bf({ix + "k_norm.bias"}, (uint64_t) g.index_dim * 2);
        const size_t cap = (size_t) opt.max_ctx;
        if (!alloc(b.kc, cap * g.attn_dim, err) || !alloc(b.vc, cap * g.attn_dim, err) ||
            !alloc(b.kcodes, cap * g.index_dim, err) || !alloc(b.kscale, cap, err))
            return false;
    }
    if (p.ffn != Ffn::None) {
        const std::string f = layer_prefix(p.ffn_layer());
        b.ffn = {bf({f + "ffn_connection.reader.read_logit"}), bf({f + "ffn_connection.writer.write_logit"}),
                 bf({f + "ffn_connection.writer.discount.retention_logit"}), bf({f + "ffn_norm.weight"}, H * 2)};
        if (p.ffn == Ffn::Dense) {
            const std::string d = f + "ffn.ffn.";
            b.w1 = bf({d + "w1.weight"}, (uint64_t) g.dense_ffn * H * 2);
            b.w2 = bf({d + "w2.weight"}, H * g.dense_ffn * 2);
        } else {
            b.gate_f = nullptr;
            const std::string& gn = a + "gate.weight";
            if (tab.count(gn) && is_bf16(tab[gn].dtype)) b.gate_bf = bf({gn}, (uint64_t) kExperts * H * 2);
            else b.gate_f = fl({gn}, (uint64_t) kExperts * H * 4);
            b.bias = fl({a + "router_biases"}, 0);
            b.down = bf({a + "routed_expert_down_proj.weight"}, (uint64_t) g.latent * H * 2);
            b.routed_norm = fl({a + "routed_expert_norm.weight"}, (uint64_t) g.latent * 2);
            b.up = bf({a + "routed_expert_up_proj.weight"}, H * g.latent * 2);
            b.sw1 = bf({a + "shared_experts.w1.weight"}, (uint64_t) g.shared_ffn * H * 2);
            b.sw2 = bf({a + "shared_experts.w2.weight"}, H * g.shared_ffn * 2);
            b.shortcut = {bf({a + "shortcut_moe_reader.read_logit"}), nullptr, nullptr, bf({a + "shortcut_moe_pre_norm.weight"}, H * 2)};
        }
    }
    return err.empty();
}

bool Engine::Impl::load_mtp(std::string& err) {
    // The drafter's tensors beyond the block plan: a missing one turns the drafter off, it does not stop the load.
    const std::string a = "mtp_layers.0.", at = a + "attention.", ix = at + "indexer.";
    const uint64_t H = g.hidden;
    auto bf = [&](std::initializer_list<std::string> n, uint64_t expect = 0) { return (const uint16_t*) take(n, false, expect, err); };
    auto fl = [&](std::initializer_list<std::string> n, uint64_t expect = 0) { return (const float*) take(n, true, expect, err); };
    mtp.plan.mixer = Mixer::Attention;
    mtp.plan.ffn = Ffn::Moe;
    mtp.plan.has_indexer = mtp.plan.sparse = true;
    mtp_linear = bf({"mtp_linear.weight"}, H * H * 2 * 2);
    mtp_norm = fl({"mtp_norm.weight"}, H * 2);
    mtp_norm_e = fl({"mtp_norm_e.weight"}, H * 2);
    mtp_norm_h = fl({"mtp_norm_h.weight"}, H * 2);
    const uint64_t QD = (uint64_t) g.attn_heads * g.attn_dim, IQ = (uint64_t) g.index_heads * g.index_dim;
    mtp.aq = bf({at + "wq.weight"}, QD * H * 2);
    mtp.ak = bf({at + "wk.weight"}, (uint64_t) g.attn_dim * H * 2);
    mtp.av = bf({at + "wv.weight"}, (uint64_t) g.attn_dim * H * 2);
    mtp.ao = bf({at + "wo.weight"}, H * QD * 2);
    mtp.iq_b = bf({ix + "wq_b.weight"}, IQ * H * 2);
    mtp.ik = bf({ix + "wk.weight"}, (uint64_t) g.index_dim * H * 2);
    mtp.iw = bf({ix + "weights_proj.weight"}, (uint64_t) g.index_heads * H * 2);
    mtp.iq_ln_w = fl({ix + "q_input_norm.weight"}, H * 2);
    mtp.iq_ln_b = fl({ix + "q_input_norm.bias"}, H * 2);
    mtp.ik_ln_w = bf({ix + "k_norm.weight"}, (uint64_t) g.index_dim * 2);
    mtp.ik_ln_b = bf({ix + "k_norm.bias"}, (uint64_t) g.index_dim * 2);
    mtp.attn_norm_f = fl({a + "attention_norm.weight"}, H * 2);
    mtp.ffn_norm_f = fl({a + "ffn_norm.weight"}, H * 2);
    mtp.shortcut_norm_f = fl({a + "shortcut_moe_pre_norm.weight"}, H * 2);
    const std::string& gn = a + "gate.weight";
    if (tab.count(gn) && is_bf16(tab[gn].dtype)) mtp.gate_bf = bf({gn}, (uint64_t) kExperts * H * 2);
    else mtp.gate_f = fl({gn}, (uint64_t) kExperts * H * 4);
    mtp.bias = fl({a + "router_biases"}, 0);
    mtp.down = bf({a + "routed_expert_down_proj.weight"}, (uint64_t) g.latent * H * 2);
    mtp.routed_norm = fl({a + "routed_expert_norm.weight"}, (uint64_t) g.latent * 2);
    mtp.up = bf({a + "routed_expert_up_proj.weight"}, H * g.latent * 2);
    mtp.sw1 = bf({a + "shared_experts.w1.weight"}, (uint64_t) g.shared_ffn * H * 2);
    mtp.sw2 = bf({a + "shared_experts.w2.weight"}, H * g.shared_ffn * 2);
    if (!err.empty()) return false;
    const size_t cap = (size_t) opt.max_ctx;
    return alloc(mtp.kc, cap * g.attn_dim, err) && alloc(mtp.vc, cap * g.attn_dim, err) &&
           alloc(mtp.kcodes, cap * g.index_dim, err) && alloc(mtp.kscale, cap, err);
}

bool Engine::Impl::load_experts(std::string& err) {
    const core::Json* ex = mf.meta().get("experts");
    const core::Json* blocks = ex ? ex->get("blocks") : nullptr;
    const core::Json* bb = ex ? ex->get("blob_bytes") : nullptr;
    if (!blocks || !blocks->is_array() || !bb) {
        err = "the pack's meta has no experts.blocks or blob_bytes";
        return false;
    }
    blob = expert_blob_bytes(ed);
    if ((uint64_t) bb->i64() != blob) {
        err = "expert blob is " + std::to_string(bb->i64()) + " bytes, expected " + std::to_string(blob);
        return false;
    }
    std::map<std::string, int> at;
    for (size_t i = 0; i < blocks->items.size(); ++i) at[blocks->items[i].s] = (int) i;
    n_eblocks = (int) blocks->count;
    const core::ModelFile::Section* sec = mf.find("experts");
    if (!sec || sec->bytes != (uint64_t) n_eblocks * kExperts * blob) {
        err = "the experts section does not hold " + std::to_string(n_eblocks) + " blocks of 512 blobs";
        return false;
    }
    for (BlockW& b : B)
        if (b.plan.ffn == Ffn::Moe) {
            auto it = at.find(std::to_string(b.plan.mixer_layer()));
            if (it == at.end()) {
                err = "no experts for layer " + std::to_string(b.plan.mixer_layer());
                return false;
            }
            b.expert_block = it->second;
        }
    if (has_mtp) {
        auto it = at.find("mtp0");
        if (it == at.end()) has_mtp = false;
        else mtp.expert_block = it->second;
    }
    CK(cudaStreamCreateWithFlags(&copy_st, cudaStreamNonBlocking));
    for (cudaEvent_t* ev : {&ready[0], &ready[1], &used[0], &used[1]}) CK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
    CK(cudaMalloc((void**) &staging, (size_t) 2 * kStageHalf * blob));
    allocs.push_back((void*) staging);
    CK(cudaMalloc((void**) &stage_tab, kExperts * sizeof(void*)));
    allocs.push_back((void*) stage_tab);
    CK(cudaHostAlloc((void**) &stage_tab_h, kExperts * sizeof(void*), cudaHostAllocPortable));
    host_allocs.push_back((void*) stage_tab_h);
    CK(cudaHostAlloc((void**) &ids_h, (size_t) kChunk * g.top_k * sizeof(int32_t), cudaHostAllocPortable));
    host_allocs.push_back((void*) ids_h);
    host_experts.assign(n_eblocks, nullptr);
    std::vector<const uint8_t*> tab_h((size_t) n_eblocks * kExperts, nullptr);
    const size_t bytes = (size_t) kExperts * blob;
    for (int e = 0; e < n_eblocks; ++e) {
        CK(cudaHostAlloc((void**) &host_experts[e], bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        host_allocs.push_back(host_experts[e]);
        if (!core::read_range_at(mf.range("experts"), (uint64_t) e * bytes, host_experts[e], bytes, err)) return false;
        uint8_t* dp = nullptr;
        CK(cudaHostGetDevicePointer((void**) &dp, host_experts[e], 0));
        for (int i = 0; i < kExperts; ++i) tab_h[(size_t) e * kExperts + i] = dp + (size_t) i * blob;
    }
    // VRAM slots: the profile's most used first, else an even share of every block
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t room = free_b > opt.vram_reserve ? free_b - opt.vram_reserve : 0;
    n_slots = (int) std::min<size_t>((size_t) n_eblocks * kExperts, room / blob);
    if (n_slots > 0) CK(cudaMalloc(&slots, (size_t) n_slots * blob));
    // a ranking from an earlier run's save wins over --expert-profile
    std::string perr;
    std::string src = opt.profile;
    uint64_t sz = 0;
    if (!opt.profile_save.empty() && platform::file_size(opt.profile_save, sz) && sz > 0) src = opt.profile_save;
    int64_t prof_slots = 0;
    if (!src.empty() && !core::read_expert_profile(core::FileRange(src), n_eblocks, kExperts, prior, prof_slots, perr)) {
        log::warn("mistral5", "profile %s not used: %s", src.c_str(), perr.c_str());
        prior.clear();
    }
    std::vector<int> order;
    order.reserve((size_t) n_eblocks * kExperts);
    std::vector<uint8_t> seen((size_t) n_eblocks * kExperts, 0);
    for (const auto& [l, e] : prior) {
        order.push_back(l * kExperts + e);
        seen[(size_t) order.back()] = 1;
    }
    std::vector<int> rest;   // expert e of every block before expert e + 1
    for (int e = 0; e < kExperts; ++e)
        for (int l = 0; l < n_eblocks; ++l)
            if (!seen[(size_t) l * kExperts + e]) rest.push_back(l * kExperts + e);
    order.insert(order.end(), rest.begin(), rest.end());
    resident.assign((size_t) n_eblocks * kExperts, 0);
    if (!opt.profile_save.empty()) {
        CK(cudaMalloc((void**) &heat, (size_t) n_eblocks * kExperts * sizeof(uint32_t)));
        CK(cudaMemset(heat, 0, (size_t) n_eblocks * kExperts * sizeof(uint32_t)));
        allocs.push_back((void*) heat);
    }
    for (int s = 0; s < n_slots; ++s) {
        const int id = order[s];
        uint8_t* dst = (uint8_t*) slots + (size_t) s * blob;
        CK(cudaMemcpyAsync(dst, host_experts[id / kExperts] + (size_t) (id % kExperts) * blob, blob, cudaMemcpyHostToDevice, st));
        tab_h[id] = dst;
        resident[(size_t) id] = 1;
    }
    tab_host = tab_h;
    CK(cudaStreamSynchronize(st));
    return true;
}

bool Engine::load(const EngineOptions& o, std::string& err) {
    Impl& D = *d_;
    D.opt = o;
    CK(cudaStreamCreateWithFlags(&D.st, cudaStreamNonBlocking));
    if (!D.mf.open(o.pack, err) || !D.mf.load_meta(err)) return false;
    const core::Json& meta = D.mf.meta();
    const core::Json* arch = meta.get("arch");
    if (!arch || arch->s != kArch) {
        err = o.pack + ": not a mistral5 pack";
        return false;
    }
    const core::Json* cfg = meta.get("config");
    const core::Json* pat = cfg ? cfg->get("hybrid_layer_pattern") : nullptr;
    if (!pat || !pat->is_string()) {
        err = o.pack + ": config.hybrid_layer_pattern is missing";
        return false;
    }
    Geometry& g = D.g;
    g.pattern = pat->s;
    if (const core::Json* dsa = cfg->get("dsa"))
        if (const core::Json* sh = dsa->get("sharing"); sh && sh->is_array())
            for (const core::Json& w : sh->items) g.sharing.push_back(w.s);
    g.sharing.resize(g.pattern.size(), "full");   // every attention layer owns an indexer
    try {
        D.plan = plan_blocks(g.pattern, g.sharing);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    D.wd = g.wide;
    D.gd = g.gdp;
    D.ixd = {g.index_heads, g.index_dim, g.index_topk, 1e-6f};
    D.ad = {g.attn_heads, g.attn_dim, 0.0625f};
    D.ed = {g.latent, g.shared_ffn, g.top_k, g.n_expert, g.clamp};
    if (!D.index_pack(err)) return false;

    // state of the GDP layers
    D.n_gdp = 0;
    for (const Block& b : D.plan) D.n_gdp += b.mixer == Mixer::Gdp;
    D.gdp_layer_floats = (size_t) g.gdp.channels() * (g.gdp.conv - 1) + (size_t) g.gdp.heads * g.gdp.v_dim * g.gdp.k_dim;
    if (!D.alloc(D.gdp_mem, D.gdp_layer_floats * D.n_gdp, err)) return false;
    if (o.spec >= 2 && !D.alloc(D.gdp_snap, D.gdp_layer_floats * D.n_gdp, err)) return false;
    const int C = g.gdp.channels(), DB = g.gdp.heads + g.gdp.heads * g.gdp.hh;
    D.B.resize(D.plan.size());
    int gi = 0;
    for (size_t i = 0; i < D.plan.size(); ++i) {
        BlockW& b = D.B[i];
        b.plan = D.plan[i];
        std::string e;
        if (!D.load_block(b, e)) {
            err = o.pack + ": " + (e.empty() ? "layer " + std::to_string(b.plan.mixer_layer()) : e);
            return false;
        }
        if (b.plan.mixer == Mixer::Gdp) {
            b.hist = D.gdp_mem + gi * D.gdp_layer_floats;
            b.state = b.hist + (size_t) C * (g.gdp.conv - 1);
            if (o.spec >= 2 && (!D.alloc(b.rec_qkv, (size_t) kMaxWindow * C, err) || !D.alloc(b.rec_db, (size_t) kMaxWindow * DB, err) ||
                                !D.alloc(b.rec_z, (size_t) kMaxWindow * g.gdp.out_dim(), err)))
                return false;
            ++gi;
        }
    }
    {
        std::string e;
        D.out_norm = (const uint16_t*) D.take({"norm.weight"}, false, (uint64_t) g.hidden * 2, e);
        D.readout = (const uint16_t*) D.take({"wide_residual_readout.read_logit"}, false, (uint64_t) g.streams * 2, e);
        D.head = (const uint16_t*) D.take({"output.weight"}, false, (uint64_t) g.vocab * g.hidden * 2, e);
        if (!e.empty()) {
            err = o.pack + ": " + e;
            return false;
        }
        auto it = D.tab.find("tok_embeddings.weight");
        if (it == D.tab.end() || !is_bf16(it->second.dtype) || it->second.bytes != (uint64_t) g.vocab * g.hidden * 2) {
            err = o.pack + ": tok_embeddings.weight is missing or not BF16 [vocab][hidden]";
            return false;
        }
        void* host = nullptr;
        CK(cudaHostAlloc(&host, it->second.bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        D.host_allocs.push_back(host);
        if (!core::read_range_at(D.mf.range(it->second.section), it->second.off, host, it->second.bytes, err)) return false;
        CK(cudaHostGetDevicePointer((void**) &D.embd, host, 0));
    }
    D.has_mtp = o.spec >= 2 && D.tab.count("mtp_linear.weight") > 0;
    if (D.has_mtp) {
        std::string e;
        if (!D.load_mtp(e)) {
            log::warn("mistral5", "drafter off: %s", e.c_str());
            D.has_mtp = false;
        }
    }
    if (!D.load_experts(err)) return false;
    D.mtp_on = D.has_mtp && D.mtp.expert_block >= 0;

    // activations
    const int R = kChunk, H = g.hidden, W = g.streams;
    const int QD = g.attn_heads * g.attn_dim, TK = R * g.top_k;
    D.idx_rows = (int) std::max<int64_t>(1, std::min<int64_t>(R, (32ll << 20) / std::max(1, o.max_ctx)));
    bool ok = D.alloc(D.x, (size_t) R * H, err) && D.alloc(D.S, (size_t) R * W * H, err) && D.alloc(D.xn, (size_t) R * H, err) &&
              D.alloc(D.xf, (size_t) R * H, err) && D.alloc(D.xs, (size_t) R * H, err) && D.alloc(D.upd, (size_t) R * H, err) &&
              D.alloc(D.extra, (size_t) R * H, err) && D.alloc(D.xo, (size_t) R * H, err) &&
              D.alloc(D.qkv, (size_t) R * C, err) && D.alloc(D.cv, (size_t) R * C, err) && D.alloc(D.db, (size_t) R * DB, err) &&
              D.alloc(D.z, (size_t) R * g.gdp.out_dim(), err) && D.alloc(D.go, (size_t) R * g.gdp.out_dim(), err) &&
              D.alloc(D.q, (size_t) R * QD, err) && D.alloc(D.k, (size_t) R * g.attn_dim, err) &&
              D.alloc(D.v, (size_t) R * g.attn_dim, err) && D.alloc(D.att, (size_t) R * QD, err) &&
              D.alloc(D.xln, (size_t) R * H, err) && D.alloc(D.iq, (size_t) R * g.index_heads * g.index_dim, err) &&
              D.alloc(D.iw, (size_t) R * g.index_heads, err) && D.alloc(D.ik, (size_t) R * g.index_dim, err) &&
              D.alloc(D.wq8, (size_t) R * g.index_heads, err) && D.alloc(D.q8, (size_t) R * g.index_heads * g.index_dim, err) &&
              D.alloc(D.idx, (size_t) R * g.index_topk, err) && D.alloc(D.idx_ws, (size_t) D.idx_rows * o.max_ctx, err) &&
              D.alloc(D.attn_ws, sparse_mqa_ws_floats(g.index_topk, R), err) &&
              D.alloc(D.h, (size_t) R * g.dense_ffn, err) && D.alloc(D.sh, (size_t) R * g.shared_ffn, err) &&
              D.alloc(D.rlog, (size_t) R * g.n_expert, err) && D.alloc(D.rw, (size_t) TK, err) && D.alloc(D.ids, (size_t) TK, err) &&
              D.alloc(D.lat, (size_t) R * g.latent, err) && D.alloc(D.lat2, (size_t) R * g.latent, err) &&
              D.alloc(D.routed, (size_t) R * H, err) && D.alloc(D.h_ws, (size_t) TK * g.shared_ffn, err) &&
              D.alloc(D.y_ws, (size_t) TK * g.latent, err) && D.alloc(D.groups, (size_t) TK, err) && D.alloc(D.n_groups, 1, err) &&
              D.alloc(D.logit, (size_t) kMaxWindow * g.vocab, err) && D.alloc(D.d_tok, R, err) && D.alloc(D.pick, kMaxWindow + 1, err);
    if (!ok) return false;
    if (D.mtp_on && !(D.alloc(D.tap, (size_t) kMaxWindow * H, err) && D.alloc(D.pend_h, H, err) && D.alloc(D.dh, H, err) && D.alloc(D.mtp_logit, g.vocab, err) &&
                         D.alloc(D.cat, (size_t) R * 2 * H, err)))
        return false;
    CK(cudaHostAlloc((void**) &D.pin_tok, R * sizeof(int32_t), cudaHostAllocPortable));
    D.host_allocs.push_back(D.pin_tok);
    CK(cudaHostAlloc((void**) &D.pin_pick, kMaxWindow * sizeof(int32_t), cudaHostAllocPortable));
    D.host_allocs.push_back(D.pin_pick);
    CK(cudaStreamSynchronize(D.st));
    log::info("mistral5", "experts: %d of %d in VRAM (%.2f GiB), kv %.2f GiB, drafter %s", D.n_slots, D.n_eblocks * kExperts,
              (double) D.n_slots * D.blob / (1 << 30), (double) kv_bytes() / (1 << 30), D.mtp_on ? "on" : "off");
    return true;
}

// ------------------------------------------------------------------------------------------------------ forward

void Engine::Impl::linear(const float* in, const uint16_t* w, float* out, int n, int n_in, int n_out, bool round_out) {
    if (n <= kMaxWindow) {
        K::bf16_gemv_fp32_mmvf_multi(in, n_in, w, out, n_out, n_in, n_out, n, st);
        if (round_out) round_bf16(out, (int64_t) n * n_out, st);
    } else {
        bf16_linear(in, w, out, n, n_in, n_out, round_out, st);
    }
}

void Engine::Impl::gdp_mixer(BlockW& b, const float* in, int n, bool record) {
    const int C = gd.channels(), DB = gd.heads + gd.heads * gd.hh, Z = gd.out_dim(), H = g.hidden;
    linear(in, b.wqkv, qkv, n, H, C, true);
    linear(in, b.wdb, db, n, H, DB, true);
    linear(in, b.wz, z, n, H, Z, true);
    if (record) {
        cudaMemcpyAsync(b.rec_qkv, qkv, (size_t) n * C * 4, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(b.rec_db, db, (size_t) n * DB * 4, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(b.rec_z, z, (size_t) n * Z * 4, cudaMemcpyDeviceToDevice, st);
    }
    gdp_conv(gd, qkv, b.conv, b.hist, b.hist, n, cv, n, st);
    gdp_recur(gd, cv, db, z, b.a_log, b.dt_bias, b.o_norm, b.state, b.state, n, go, n, st);
    linear(go, b.wo, upd, n, Z, H, true);
}

void Engine::Impl::attn_mixer(BlockW& b, const float* in, int n, int64_t pos) {
    const int H = g.hidden, QD = g.attn_heads * g.attn_dim, IQ = g.index_heads * g.index_dim;
    linear(in, b.aq, q, n, H, QD, true);
    linear(in, b.ak, k, n, H, g.attn_dim, true);
    linear(in, b.av, v, n, H, g.attn_dim, true);
    kv_store(k, v, b.kc, b.vc, (int) pos, n, g.attn_dim, st);
    // the indexer: q from the LayerNormed block input, k from its own projection
    layernorm_rows(in, b.iq_ln_w, b.iq_ln_b, n, H, ixd.eps, xln, st);
    round_bf16(xln, (int64_t) n * H, st);
    linear(xln, b.iq_b, iq, n, H, IQ, true);
    linear(in, b.iw, iw, n, H, g.index_heads, true);
    linear(in, b.ik, ik, n, H, g.index_dim, true);
    index_q_prep(ixd, iq, iw, q8, wq8, n, st);
    index_k_write(ixd, ik, b.ik_ln_w, b.ik_ln_b, b.kcodes, b.kscale, (int) pos, n, st);
    for (int t0 = 0; t0 < n; t0 += idx_rows) {
        const int nt = std::min(idx_rows, n - t0);
        index_topk(ixd, q8 + (size_t) t0 * IQ, wq8 + (size_t) t0 * g.index_heads, b.kcodes, b.kscale, (int) pos + t0, nt, idx_ws,
                   opt.max_ctx, idx + (size_t) t0 * g.index_topk, st);
    }
    sparse_mqa(ad, q, b.kc, b.vc, idx, g.index_topk, att, n, attn_ws, st);
    linear(att, b.ao, upd, n, QD, H, true);
}

void Engine::Impl::dense_ffn(BlockW& b, const float* in, int n) {
    linear(in, b.w1, h, n, g.hidden, g.dense_ffn, true);
    clamped_relu2(h, h, (int64_t) n * g.dense_ffn, g.clamp, false, st);
    linear(h, b.w2, upd, n, g.dense_ffn, g.hidden, true);
}

// The ranking for the next start: experts in VRAM first, then by router picks, then by the profile this run started from.
void Engine::Impl::save_profile() {
    if (!heat || opt.profile_save.empty()) return;
    const size_t n = (size_t) n_eblocks * kExperts;
    std::vector<uint32_t> counts(n);
    if (cudaStreamSynchronize(st) != cudaSuccess ||
        cudaMemcpy(counts.data(), heat, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        log::warn("mistral5", "the expert profile was not saved: the counts could not be read");
        return;
    }
    std::vector<double> h(counts.begin(), counts.end());
    std::string err;
    const auto ranked = core::rank_learned_profile(n_eblocks, kExperts, resident, h, prior);
    if (core::write_expert_profile(opt.profile_save, n_eblocks, kExperts, ranked, err))
        log::info("mistral5", "expert profile saved to %s", opt.profile_save.c_str());
    else
        log::warn("mistral5", "the expert profile was not saved: %s", err.c_str());
}

void Engine::Impl::moe_ffn(BlockW& b, const float* in, const float* shortcut, int n) {
    const int H = g.hidden;
    // the router and the latent experts, both from the shortcut read; the shared expert reads `in`
    K::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = H;
    ra.k = g.top_k;
    ra.weight_scale = g.routed_scale;
    ra.gate = K::RouterGate::Sigmoid;
    if (b.gate_bf) K::router_bf16(shortcut, b.gate_bf, b.bias, n, ra, rlog, ids, rw, st);
    else K::router(shortcut, b.gate_f, b.bias, n, ra, rlog, ids, rw, st);
    if (heat) count_experts(ids, n * g.top_k, heat + (size_t) b.expert_block * kExperts, st);
    // the picks are read back: experts_plan orders the groups by expert, so the host knows which experts each group range
    // needs, and copies them a batch at a time
    const int np = n * g.top_k;
    CKT(cudaMemcpyAsync(ids_h, ids, (size_t) np * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CKT(cudaStreamSynchronize(st));
    const size_t row = (size_t) b.expert_block * kExperts;
    pick_count.assign(kExperts, 0);
    for (int i = 0; i < np; ++i) ++pick_count[ids_h[i]];
    std::memcpy(stage_tab_h, tab_host.data() + row, kExperts * sizeof(void*));
    struct Batch { int first, end; std::vector<int> experts; };
    std::vector<Batch> batches{{0, 0, {}}};
    for (int e = 0; e < kExperts; ++e) {
        if (pick_count[e] == 0) continue;
        const int groups_of = (pick_count[e] + kExpertGroupRows - 1) / kExpertGroupRows;
        if (!resident[row + e]) {
            if ((int) batches.back().experts.size() == kStageHalf) batches.push_back({batches.back().end, batches.back().end, {}});
            const int half = (int) (batches.size() - 1) & 1;
            stage_tab_h[e] = staging + (size_t) (half * kStageHalf + (int) batches.back().experts.size()) * blob;
            batches.back().experts.push_back(e);
        }
        batches.back().end += groups_of;
    }
    CKT(cudaMemcpyAsync((void*) stage_tab, stage_tab_h, kExperts * sizeof(void*), cudaMemcpyHostToDevice, copy_st));
    auto copy_batch = [&](size_t k) {   // into half k & 1, after the groups that last read that half
        const int half = (int) k & 1;
        CKT(cudaStreamWaitEvent(copy_st, used[half], 0));
        for (const int e : batches[k].experts)
            CKT(cudaMemcpyAsync((void*) stage_tab_h[e], host_experts[b.expert_block] + (size_t) e * blob, blob, cudaMemcpyHostToDevice, copy_st));
        CKT(cudaEventRecord(ready[half], copy_st));
    };
    copy_batch(0);
    // the shared expert and the latent projection run while the first batch is on its way
    linear(in, b.sw1, sh, n, H, g.shared_ffn, true);
    clamped_relu2(sh, sh, (int64_t) n * g.shared_ffn, g.clamp, false, st);
    linear(sh, b.sw2, upd, n, g.shared_ffn, H, true);
    linear(shortcut, b.down, lat, n, H, g.latent, true);
    experts_plan(ed, ids, n, groups, n_groups, st);
    for (size_t k = 0; k < batches.size(); ++k) {
        CKT(cudaStreamWaitEvent(st, ready[k & 1], 0));
        if (k + 1 < batches.size()) copy_batch(k + 1);
        experts_groups(ed, stage_tab, groups, n_groups, lat, rw, n, h_ws, y_ws, batches[k].first, batches[k].end, st);
        CKT(cudaEventRecord(used[k & 1], st));
    }
    experts_combine(ed, y_ws, lat2, n, st);
    K::rms_norm_rows(lat2, b.routed_norm, n, g.latent, wd.eps, lat, st);
    round_bf16(lat, (int64_t) n * g.latent, st);
    linear(lat, b.up, routed, n, g.latent, H, true);
}

void Engine::Impl::head_rows(const float* rows, int n, float* dst) {
    K::bf16_gemv_fp32_mmvf_multi(rows, g.hidden, head, dst, g.vocab, g.hidden, g.vocab, n, st);
}

bool Engine::Impl::run(const int32_t* tokens, int n, int64_t pos, bool record, int logit_rows, std::string& err) {
    if (n < 1 || n > kChunk || pos + n > opt.max_ctx) {
        err = "mistral5: " + std::to_string(n) + " rows at " + std::to_string(pos) + " do not fit the context";
        return false;
    }
    try {
        std::memcpy(pin_tok, tokens, (size_t) n * sizeof(int32_t));
        CK(cudaMemcpyAsync(d_tok, pin_tok, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        embed_gather(embd, d_tok, x, n, g.hidden, st);
        wide_broadcast(x, S, n, wd, st);
        const size_t NB = B.size();
        auto attn_read = [&](size_t i) { return WideRead{B[i].attn.read, B[i].attn.norm, xn}; };
        const WideRead final_read{readout, out_norm, xo};
        wide_write_read(wd, n, S, nullptr, attn_read(0), nullptr, st);
        for (size_t i = 0; i < NB; ++i) {
            BlockW& b = B[i];
            if (b.plan.mixer == Mixer::Gdp) gdp_mixer(b, xn, n, record);
            else attn_mixer(b, xn, n, pos);
            const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
            const WideRead next = i + 1 < NB ? attn_read(i + 1) : final_read;
            if (b.plan.ffn == Ffn::None) {
                wide_write_read(wd, n, S, &wa, next, nullptr, st);
                continue;
            }
            const WideRead r1{b.ffn.read, b.ffn.norm, xf};
            const WideRead r2{b.shortcut.read, b.shortcut.norm, xs};
            wide_write_read(wd, n, S, &wa, r1, b.plan.ffn == Ffn::Moe ? &r2 : nullptr, st);
            if (b.plan.ffn == Ffn::Dense) dense_ffn(b, xf, n);
            else moe_ffn(b, xf, xs, n);
            const WideWrite wf{upd, b.plan.ffn == Ffn::Moe ? routed : nullptr, b.ffn.write, b.ffn.keep};
            wide_write_read(wd, n, S, &wf, next, nullptr, st);
        }
        if (logit_rows > 0) head_rows(logit_rows == 1 ? xo + (size_t) (n - 1) * g.hidden : xo, logit_rows, logit);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    CK(cudaStreamSynchronize(st));
    return true;
}

bool Engine::Impl::keep_rows(int rows, std::string& err) {
    // Brings the GDP state to `rows` rows of the last window: the snapshot back, the saved inputs replayed.
    const size_t bytes = gdp_layer_floats * n_gdp * sizeof(float);
    CK(cudaMemcpyAsync(gdp_mem, gdp_snap, bytes, cudaMemcpyDeviceToDevice, st));
    if (rows > 0) {
        try {
            for (BlockW& b : B) {
                if (b.plan.mixer != Mixer::Gdp) continue;
                gdp_conv(gd, b.rec_qkv, b.conv, b.hist, b.hist, rows, cv, win_n, st);
                gdp_recur(gd, cv, b.rec_db, b.rec_z, b.a_log, b.dt_bias, b.o_norm, b.state, b.state, rows, go, win_n, st);
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    CK(cudaStreamSynchronize(st));
    state_pos = win_pos + rows;
    win_n = rows;
    has_snap = false;
    return true;
}

bool Engine::Impl::settle(int64_t pos, std::string& err) {
    if (pos == 0 && (state_pos != 0 || has_snap)) {
        has_snap = false;
        CK(cudaMemsetAsync(gdp_mem, 0, gdp_layer_floats * n_gdp * sizeof(float), st));
        state_pos = 0;
        mtp_pos = 0;
        pend = false;
        tap_n = 0;
        return true;
    }
    if (has_snap) {
        if (pos < win_pos || pos > win_pos + win_n) {
            err = "mistral5: position " + std::to_string(pos) + " is outside the last window";
            return false;
        }
        if (pos < win_pos + win_n) return keep_rows((int) (pos - win_pos), err);
        has_snap = false;
    }
    if (pos != state_pos) {
        err = "mistral5: the state is at position " + std::to_string(state_pos) + ", not " + std::to_string(pos);
        return false;
    }
    return true;
}

bool Engine::prefill(const int32_t* tokens, int n, int64_t pos, std::string& err) {
    Impl& D = *d_;
    if (!D.settle(pos, err)) return false;
    for (int at = 0; at < n; at += kChunk) {
        const int c = std::min(kChunk, n - at);
        if (!D.run(tokens + at, c, pos + at, false, 0, err)) return false;
        if (D.mtp_on) {
            // the drafter reads every row with its successor token; the last row waits for the next call
            if (D.pend) {
                if (!D.mtp_feed(tokens + at, D.pend_h, 1, pos + at - 1, false, err)) return false;
                D.pend = false;
            }
            const int rows = c - 1;
            if (rows > 0 && !D.mtp_feed(tokens + at + 1, D.xo, rows, pos + at, false, err)) return false;
            CK(cudaMemcpyAsync(D.pend_h, D.xo + (size_t) (c - 1) * D.g.hidden, D.g.hidden * 4, cudaMemcpyDeviceToDevice, D.st));
            D.pend = true;
        }
    }
    D.state_pos = pos + n;
    return true;
}

bool Engine::decode(const int32_t* tokens, int n, int64_t pos, std::string& err) {
    Impl& D = *d_;
    if (n < 1 || n > kMaxWindow) {
        err = "mistral5: a decode window holds 1 to " + std::to_string(kMaxWindow) + " rows";
        return false;
    }
    if (!D.settle(pos, err)) return false;
    const bool snap = n > 1 && D.gdp_snap != nullptr;
    if (snap) CK(cudaMemcpyAsync(D.gdp_snap, D.gdp_mem, D.gdp_layer_floats * D.n_gdp * sizeof(float), cudaMemcpyDeviceToDevice, D.st));
    if (D.mtp_on) {
        if (D.pend) {
            if (!D.mtp_feed(tokens, D.pend_h, 1, pos - 1, false, err)) return false;
            D.pend = false;
        }
        if (!D.mtp_catch_up(tokens[0], pos, false, err)) return false;
    }
    if (!D.run(tokens, n, pos, snap, n, err)) return false;
    D.win_pos = pos;
    D.win_n = n;
    D.has_snap = snap;
    D.state_pos = pos + n;
    if (D.mtp_on) {
        CK(cudaMemcpyAsync(D.tap, D.xo, (size_t) n * D.g.hidden * 4, cudaMemcpyDeviceToDevice, D.st));
        std::memcpy(D.tap_tok, tokens, (size_t) n * sizeof(int32_t));
        D.tap_pos = pos;
        D.tap_n = n;
    }
    return true;
}

bool Engine::keep(int rows, std::string& err) {
    Impl& D = *d_;
    if (D.has_snap && rows < D.win_n) return D.keep_rows(rows, err);
    D.has_snap = false;
    D.state_pos = D.win_pos + std::min(rows, D.win_n);
    D.win_n = std::min(rows, D.win_n);
    return true;
}

void Engine::reset() {
    std::string err;
    d_->state_pos = 1;   // forces settle(0) to clear
    d_->settle(0, err);
}

// ----------------------------------------------------------------------------------------------------- drafter

/// The drafter over `n` rows: row j reads the successor token next_tok[j] and `hidden` row j of main position pos0 + j; its
/// own caches take position pos0 + j. With `draft`, the last row's block output goes to dh and its greedy token to pin_pick[0].
bool Engine::Impl::mtp_feed(const int32_t* next_tok, const float* hidden, int n, int64_t pos0, bool draft, std::string& err) {
    const int H = g.hidden;
    try {
        std::memcpy(pin_tok, next_tok, (size_t) n * sizeof(int32_t));
        CK(cudaMemcpyAsync(d_tok, pin_tok, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        embed_gather(embd, d_tok, x, n, H, st);
        K::rms_norm_rows(x, mtp_norm_e, n, H, wd.eps, xn, st);
        K::rms_norm_rows(hidden, mtp_norm_h, n, H, wd.eps, xf, st);
        round_bf16(xn, (int64_t) n * H, st);
        round_bf16(xf, (int64_t) n * H, st);
        // [norm_e(embedding), norm_h(hidden)] per row, then the projection into the drafter's residual stream S [n][H]
        CK(cudaMemcpy2DAsync(cat, 2 * H * 4, xn, H * 4, H * 4, n, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpy2DAsync(cat + H, 2 * H * 4, xf, H * 4, H * 4, n, cudaMemcpyDeviceToDevice, st));
        linear(cat, mtp_linear, S, n, 2 * H, H, true);
        K::rms_norm_rows(S, mtp.attn_norm_f, n, H, wd.eps, xn, st);
        round_bf16(xn, (int64_t) n * H, st);
        attn_mixer(mtp, xn, n, pos0);
        K::add_inplace(S, upd, (int64_t) n * H, st);
        K::rms_norm_rows(S, mtp.ffn_norm_f, n, H, wd.eps, xf, st);
        K::rms_norm_rows(S, mtp.shortcut_norm_f, n, H, wd.eps, xs, st);
        round_bf16(xf, (int64_t) n * H, st);
        round_bf16(xs, (int64_t) n * H, st);
        moe_ffn(mtp, xf, xs, n);
        K::add_inplace(S, upd, (int64_t) n * H, st);
        K::add_inplace(S, routed, (int64_t) n * H, st);
        if (draft) {
            CK(cudaMemcpyAsync(dh, S + (size_t) (n - 1) * H, H * 4, cudaMemcpyDeviceToDevice, st));
            K::rms_norm_rows(dh, mtp_norm, 1, H, wd.eps, xo, st);
            head_rows(xo, 1, mtp_logit);
            K::SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.f;
            K::sample_tokens(mtp_logit, 1, g.vocab, nullptr, 0, sp, pick, st);
            CK(cudaMemcpyAsync(pin_pick, pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    CK(cudaStreamSynchronize(st));
    return true;
}

/// The rows of the last window that stayed (those before `pos`) go through the drafter, each with its successor token and
/// the token at `pos` after the last of them.
bool Engine::Impl::mtp_catch_up(int32_t next, int64_t pos, bool draft, std::string& err) {
    const int kept = (int) std::min<int64_t>(tap_n, pos - tap_pos);
    tap_n = 0;
    if (kept < 1) return true;
    std::vector<int32_t> nxt(kept);
    for (int j = 0; j + 1 < kept; ++j) nxt[j] = tap_tok[j + 1];
    nxt[kept - 1] = next;
    return mtp_feed(nxt.data(), tap, kept, tap_pos, draft, err);
}

bool Engine::draft_begin(int32_t anchor, int64_t pos, int n, std::string& err) {
    Impl& D = *d_;
    if (!D.mtp_on) {
        err = "mistral5: no drafter active";
        return false;
    }
    D.pending_drafts = 0;
    if (D.tap_n < 1 || pos - D.tap_pos < 1) return true;   // no window rows to draft from: no drafts
    n = std::min(n, kMaxWindow - 1);
    if (!D.mtp_catch_up(anchor, pos, true, err)) return false;
    int32_t tok = D.pin_pick[0];
    for (int j = 0; j < n; ++j) {
        D.draft_ids[j] = tok;
        D.draft_conf[j] = 0.5f;
        D.pending_drafts = j + 1;
        if (j + 1 == n) break;
        if (!D.mtp_feed(&tok, D.dh, 1, pos + j, true, err)) return false;
        tok = D.pin_pick[0];
    }
    return true;
}

bool Engine::draft_end(int32_t* ids, float* conf, int max_n, int& n, const std::function<bool(const float*, int, int)>& need,
                       std::string& err) {
    Impl& D = *d_;
    if (!D.mtp_on) {
        err = "mistral5: no drafter active";
        return false;
    }
    n = 0;
    for (int j = 0; j < D.pending_drafts && j < max_n; ++j) {
        if (need && j > 0 && !need(D.draft_conf, j, D.pending_drafts)) break;
        ids[j] = D.draft_ids[j];
        conf[j] = D.draft_conf[j];
        ++n;
    }
    return true;
}

}  // namespace basalt::models::mistral5
