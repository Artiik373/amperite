// Mistral 5 Nano runtime (see basalt/models/mistral5/engine.hpp).
//
// Supports both BF16 and Q8_0 dense trunks/heads/MTP (Q8_0 uses zero-copy q8_planes shared between decode MMVQ and
// prefill INT8 tensor-core GEMM). Routed MXFP4 experts use a hybrid GPU VRAM + AVX2 CPU execution model: resident
// experts run on GPU FP16 tensor cores while offloaded experts run on the CPU pool at full host RAM bandwidth
// overlapped with the shared expert and resident GPU experts; high-multiplicity prompt experts stream via double-buffered
// pinned DMA. An adaptive cache promotes hot experts into VRAM slots between decode steps.
#include "basalt/models/mistral5/engine.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/cpu_experts.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/models/mistral5/numerics.hpp"
#include "basalt/models/mistral5/weights.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {
namespace {

namespace K = basalt::kernels;
namespace PQ8 = basalt::prefill::q8;
constexpr int kChunk = 256;       ///< rows of one forward call
constexpr int kAttnChunk = 64;    ///< sparse_mqa workspace chunk for prefill
constexpr int kExperts = 512;
constexpr int kStageHalf = 16;          ///< experts per DMA half on prefill
constexpr int kAdaptWarmupSteps = 96;   ///< cold-start promotion window
constexpr int kAdaptWarmupEvery = 4;
constexpr int kAdaptSteadyEvery = 16;
constexpr float kAdaptDecay = 0.90f;   ///< factor on the routing counts each round
constexpr int kAdaptWarmupSwaps = 64;   ///< fits in dma_bounce_h for zero-stall async promotion
constexpr int kAdaptSteadySwaps = 24;
constexpr int kBounceBlobs = 64;        ///< pinned bounce slots (>= max(2 * kStageHalf, kAdaptWarmupSwaps))

#define CK(x)                                                                         \
    do {                                                                              \
        const cudaError_t e_ = (x);                                                   \
        if (e_ != cudaSuccess) {                                                      \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                    \
            return false;                                                             \
        }                                                                             \
    } while (0)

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
bool is_q8_0(const std::string& dt) { return dtype_is(dt, "q8_0", "q8_0"); }

inline float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    if (e == 0) {
        if (m == 0) return bits_f32(s);
        float v = (float) m * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31) return bits_f32(s | 0x7F800000u | (m << 13));
    return bits_f32(s | ((e + 112u) << 23) | (m << 13));
}

struct Info {
    std::string section, dtype;
    uint64_t off = 0, bytes = 0;
};

/// A dense weight matrix on device, either BF16 or Q8_0 in plane-separated form (codes + row scales + transposed prefill scales).
struct MatW {
    bool is_q8 = false;
    int rows = 0;
    int cols = 0;
    const uint16_t* bf16 = nullptr;
    const void* q8_planes = nullptr;       // int8 codes [rows][cols] + fp16 scales [rows][cols/32]
    const uint16_t* q8_sc_t = nullptr;     // prefill::q8 transposed fp16 scales [cols/32][scale_plane_ld(rows)]
};

/// A joined group of up to 5 matrices sharing the same input width (e.g. GDP qkv|z|db or Attn q|k|v|iw|ik).
/// At n == 1 decode, one single GEMV computes all outputs contiguously; at n > 1, sub-matrices run segmented.
struct JoinedMatW {
    MatW all;
    int n_parts = 0;
    int part_row0[5] = {};
    int part_rows[5] = {};
    const uint16_t* part_sc_t[5] = {};     // per-part transposed prefill scales for Q8_0
};

/// The wide-residual tensors of one connection (a mixer's or a feed-forward's).
struct Conn {
    const uint16_t *read = nullptr, *write = nullptr, *keep = nullptr, *norm = nullptr;
};

struct BlockW {
    Block plan;
    Conn attn, ffn;
    // GDP
    JoinedMatW gdp_in;   // parts: 0=wqkv (16896), 1=wz (1536), 2=wdb (96)
    MatW wo;
    const uint16_t *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *o_norm = nullptr;
    float *hist = nullptr, *state = nullptr;
    float *rec_qkv = nullptr, *rec_db = nullptr, *rec_z = nullptr;
    // attention and its indexer
    JoinedMatW attn_in;  // parts: 0=aq (4096), 1=ak (256), 2=av (256), 3=iw (4), 4=ik (128)
    MatW ao, iq_b;
    const uint16_t *ik_ln_w = nullptr, *ik_ln_b = nullptr;
    const float *iq_ln_w = nullptr, *iq_ln_b = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;              // bf16 K/V
    int8_t *kq = nullptr, *vq = nullptr;                // int8 K/V codes
    uint16_t *ksc = nullptr, *vsc = nullptr;            // and their fp16 scales
    uint8_t* kcodes = nullptr;
    float* kscale = nullptr;
    // dense FFN
    MatW w1, w2;
    // latent MoE
    const uint16_t* gate_bf = nullptr;
    const float *gate_f = nullptr, *bias = nullptr, *routed_norm = nullptr;
    MatW down, up, sw1, sw2;
    Conn shortcut;
    int expert_block = -1;
    // plain-residual norms of the drafter's block
    const float *attn_norm_f = nullptr, *ffn_norm_f = nullptr, *shortcut_norm_f = nullptr;
};

}  // namespace

struct Engine::Impl {
    Geometry g;
    EngineOptions opt;
    cudaStream_t st = nullptr;
    cudaStream_t copy_st = nullptr;
    cudaStream_t ids_st = nullptr;
    cudaEvent_t ready[2] = {}, used[2] = {};
    cudaEvent_t ids_ev = nullptr, lat_ev = nullptr, lat_done = nullptr;
    cudaEvent_t moe_done_ev = nullptr, adapt_done_ev = nullptr;
    bool adapt_inflight = false;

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

    // Host embedding table (BF16 or Q8_0 in regular host RAM — zero pinned RAM lock).
    std::vector<uint8_t> embd_host;
    bool embd_is_q8 = false;
    float* embd_out_h = nullptr;    // mapped pinned [kChunk][hidden]
    float* embd_out_d = nullptr;    // device pointer to embd_out_h

    // globals
    MatW head;
    const uint16_t *out_norm = nullptr, *readout = nullptr;
    // drafter globals
    MatW mtp_linear;
    const float *mtp_norm = nullptr, *mtp_norm_e = nullptr, *mtp_norm_h = nullptr;

    // state
    int n_gdp = 0;
    float *gdp_mem = nullptr, *gdp_snap = nullptr;
    size_t gdp_layer_floats = 0;
    int64_t state_pos = 0, win_pos = 0;
    int win_n = 0;
    bool has_snap = false;

    // activations & scratch
    float *x = nullptr, *S = nullptr, *xn = nullptr, *xf = nullptr, *xs = nullptr, *upd = nullptr, *extra = nullptr, *xo = nullptr;
    float *qkv = nullptr, *cv = nullptr, *db = nullptr, *z = nullptr, *go = nullptr, *gdp_fuse = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr, *xln = nullptr, *iq = nullptr, *iw = nullptr, *ik = nullptr,
          *wq8 = nullptr, *idx_ws = nullptr, *attn_ws = nullptr, *attn_fuse = nullptr;
    uint8_t* q8 = nullptr;
    int32_t *idx = nullptr, *d_tok = nullptr, *ids = nullptr, *n_groups = nullptr, *pick = nullptr, *pin_pick = nullptr;
    float *h = nullptr, *sh = nullptr, *rlog = nullptr, *rw = nullptr, *lat = nullptr, *lat2 = nullptr, *routed = nullptr,
          *y_ws = nullptr, *logit = nullptr, *cpu_out_d = nullptr;
    uint16_t* h_ws = nullptr;
    uint8_t* gpu_mask_d = nullptr;
    ExpertGroup* groups = nullptr;
    int idx_rows = 1;

    // Q8_0 activation quantization scratch (shared across decode MMVQ and prefill::q8)
    void* x_q8_1 = nullptr;         // decode native_q8_1 scratch (max width 12288 x kMaxWindow)
    void* pq8_act = nullptr;        // prefill::q8 quantized activation buffer (max width 12288 x kChunk)

    // experts: host copy in regular RAM (no 50 GB pinned RAM lock!), VRAM slots, CPU AVX2 pool, pinned bounce for prefill/adapt
    std::vector<std::vector<uint8_t>> host_experts;   // [block] the RAM copy; empty for a block read through the view
    std::vector<const uint8_t*> host_blk;              // [block] its bytes: the copy or the mapped view
    platform::MappedFile experts_view;                  // --resident-experts: the file's experts section
    bool view_watched = false;                          // the RAM guard gives the view's pages back
    void* slots = nullptr;
    int n_slots = 0, n_eblocks = 0;
    size_t blob = 0;
    uint32_t* heat = nullptr;             // device [blocks][512] router picks for --expert-profile-save

    uint8_t* staging = nullptr;           // device [2 * kStageHalf] blobs (prefill DMA only)
    uint8_t* dma_bounce_h = nullptr;      // pinned host [2 * kStageHalf] blobs (prefill DMA + adaptive swaps)
    const uint8_t** dev_tabs = nullptr;   // device [n_eblocks * 512] static resident pointer table
    const uint8_t** stage_tab[2] = {};    // device [512] double-buffered table for prefill DMA batches
    const uint8_t** stage_tab_h = nullptr;
    const uint8_t** tab_host_pin = nullptr;  // pinned [n_eblocks * 512] for truly async dev_tabs upload
    int32_t* ids_h = nullptr;             // pinned [kChunk * top_k]
    float* rw_h = nullptr;                // pinned [kChunk * top_k]
    float* lat_h = nullptr;               // pinned [kChunk * latent]
    float* cpu_out_h = nullptr;           // pinned [kChunk * latent]
    ExpertGroup* gpu_groups_h = nullptr;  // pinned [kChunk * top_k]
    uint8_t* gpu_mask_h = nullptr;        // pinned [kChunk * top_k]

    // Per-block mapped zero-copy MoE decode handoff slots (eliminates D2H/H2D memcpys and WDDM event waits).
    struct alignas(64) MappedD2hSlot {
        int32_t ids[kMaxWindow * 10];
        float rw[kMaxWindow * 10];
        float lat[kMaxWindow * 768];
        uint32_t flag;
        uint32_t _pad[15];
    };
    struct alignas(64) MappedH2dSlot {
        ExpertGroup groups[kMaxWindow * 10];
        float cpu_out[kMaxWindow * 768];
        uint8_t gpu_mask[kMaxWindow * 10];
    };
    MappedD2hSlot* mapped_d2h_h = nullptr;
    MappedD2hSlot* mapped_d2h_d = nullptr;
    MappedH2dSlot* mapped_h2d_h = nullptr;
    MappedH2dSlot* mapped_h2d_d = nullptr;
    uint32_t* d_moe_seq = nullptr;
    std::vector<uint32_t> h_moe_seq;
    struct alignas(64) MappedPickSlot {
        int32_t tok;
        uint32_t flag;
    };
    MappedPickSlot* mapped_pick_h = nullptr;
    MappedPickSlot* mapped_pick_d = nullptr;
    uint32_t* d_pick_seq = nullptr;
    uint32_t h_pick_seq = 0;

    std::vector<const uint8_t*> tab_host; // [blocks][512] device pointer for resident experts (nullptr if offloaded)
    std::vector<uint8_t> resident;        // [blocks][512] 1 when in VRAM
    std::vector<int> slot_of_exp;         // [blocks][512] VRAM slot index or -1
    std::vector<int> exp_in_slot;         // [n_slots] expert global id (l * 512 + e)
    std::vector<int> block_res_cnt;       // [n_eblocks] number of currently resident experts per block
    std::vector<float> ema_heat;          // [blocks][512] host exponentially decayed pick counter
    int decode_steps = 0;
    bool adapt_on = true;
    std::vector<std::pair<int32_t, int32_t>> prior;

    // Optional per-phase decode profiler (M5_PROFILE=1).
    bool prof_on = false;
    int prof_wins = 0;
    double prof_lat_ms = 0, prof_cpu_start_ms = 0, prof_cpu_wait_ms = 0, prof_tail_ms = 0, prof_adapt_ms = 0, prof_run_ms = 0;
    int64_t prof_cpu_jobs = 0, prof_vram_groups = 0;

    // CUDA graphs for decode windows (indexed by [n - 1][record ? 1 : 0]).
    struct DecodeGraphs {
        bool built = false;
        int first_dyn = 0;
        cudaGraphExec_t start = nullptr;
        cudaGraphExec_t end = nullptr;
        std::vector<cudaGraphExec_t> pre;
        std::vector<cudaGraphExec_t> post;
        std::vector<cudaGraphExec_t> shared;
    };
    DecodeGraphs dec_graphs[kMaxWindow][2];
    struct MtpGraphs {
        bool built = false;
        cudaGraphExec_t pre = nullptr;
        cudaGraphExec_t post = nullptr;
        cudaGraphExec_t shared = nullptr;
        cudaGraphExec_t end = nullptr;
    };
    MtpGraphs mtp_graphs[kMaxWindow][2];
    std::vector<cudaGraphExec_t> graph_execs;

    template <typename Fn>
    cudaGraphExec_t capture_exec(Fn&& fn) {
        cudaGraph_t gr = nullptr;
        CKT(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        fn();
        CKT(cudaStreamEndCapture(st, &gr));
        cudaGraphExec_t exec = nullptr;
        CKT(cudaGraphInstantiate(&exec, gr, 0));
        cudaGraphDestroy(gr);
        graph_execs.push_back(exec);
        return exec;
    }

    std::unique_ptr<CpuExpertPool> cpu_pool;
    std::vector<CpuExpertJob> cpu_jobs;

    // drafter state
    float* tap = nullptr;
    int32_t tap_tok[kMaxWindow] = {};
    int64_t tap_pos = 0;
    int tap_n = 0;
    int64_t mtp_pos = 0;
    float* pend_h = nullptr;
    bool pend = false;
    int pending_drafts = 0;
    float *dh = nullptr, *cat = nullptr, *mtp_logit = nullptr;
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

    template <typename B>
    bool alloc_kv(B& b, std::string& err) {
        const size_t n = (size_t) opt.max_ctx * g.attn_dim, ns = n / kKvGroup;
        if (opt.kv_int8) return alloc(b.kq, n, err) && alloc(b.vq, n, err) && alloc(b.ksc, ns, err) && alloc(b.vsc, ns, err);
        return alloc(b.kc, n, err) && alloc(b.vc, n, err);
    }

    // ------------------------------------------------------------------------------------------------ loading
    bool index_pack(std::string& err);
    const void* take(std::initializer_list<std::string> names, bool widen, uint64_t expect, std::string& err);
    bool take_mat(std::initializer_list<std::string> names, int rows, int cols, bool need_prefill, MatW& out, std::string& err);
    bool take_joined(const std::vector<std::vector<std::string>>& part_names, const std::vector<int>& part_rows, int cols,
                     JoinedMatW& out, std::string& err);
    bool load_block(BlockW& b, std::string& err);
    bool load_mtp(std::string& err);
    bool load_experts(std::string& err);

    // --------------------------------------------------------------------------------------------------- forward
    void gather_embed(const int32_t* tokens, int n, bool to_dev = true);
    void linear_mat(const float* in, const MatW& w, float* out, int n, bool round_out);
    void gdp_mixer(BlockW& b, const float* in, int n, bool record);
    void attn_mixer_pre(BlockW& b, const float* in, int n);
    void attn_mixer_pos(BlockW& b, int n, int64_t pos);
    void attn_mixer_post(BlockW& b, int n);
    void attn_mixer(BlockW& b, const float* in, int n, int64_t pos);
    void dense_ffn(BlockW& b, const float* in, int n);
    void moe_router_down_d2h(BlockW& b, const float* shortcut, int n);
    void moe_shared(BlockW& b, const float* in, int n);
    void moe_exec_decode_graph(BlockW& b, int n, cudaGraphExec_t shared_graph, bool count_prof = true);
    void moe_tail_wr(BlockW& b, int n, const WideRead& next, const WideRead* next2);
    void moe_ffn(BlockW& b, const float* in, const float* shortcut, int n);
    void build_decode_graphs(int n, bool record);
    void build_mtp_graphs(int n, bool from_dh);
    void adapt_vram_slots(bool warmup);
    bool copy_host_block(const core::FileRange& erange, int e, size_t bytes, std::string& err);
    bool place_host_experts(const core::FileRange& erange, size_t bytes, std::string& err);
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
    if (d_->prof_on && d_->prof_wins > 0) {
        const double w = (double) d_->prof_wins;
        const double other = d_->prof_run_ms - d_->prof_lat_ms - d_->prof_cpu_start_ms - d_->prof_cpu_wait_ms - d_->prof_tail_ms - d_->prof_adapt_ms;
        log::info("mistral5",
                  "profile (%d wins): run=%.2fms (lat=%.2f cpu_s=%.2f cpu_w=%.2f tail=%.2f adapt=%.2f other=%.2f) cpu_jobs=%.1f vram_grp=%.1f",
                  d_->prof_wins, d_->prof_run_ms / w, d_->prof_lat_ms / w, d_->prof_cpu_start_ms / w,
                  d_->prof_cpu_wait_ms / w, d_->prof_tail_ms / w, d_->prof_adapt_ms / w, other / w,
                  (double) d_->prof_cpu_jobs / w, (double) d_->prof_vram_groups / w);
    }
    d_->save_profile();
    d_->cpu_pool.reset();
    if (d_->view_watched) platform::ram_guard_reclaim_view(nullptr, 0);   // before the view is unmapped
    if (d_->st) cudaStreamSynchronize(d_->st);
    if (d_->copy_st) cudaStreamSynchronize(d_->copy_st);
    if (d_->ids_st) cudaStreamSynchronize(d_->ids_st);
    for (cudaGraphExec_t ex : d_->graph_execs)
        if (ex) cudaGraphExecDestroy(ex);
    for (cudaEvent_t ev : {d_->ready[0], d_->ready[1], d_->used[0], d_->used[1], d_->ids_ev, d_->lat_ev, d_->lat_done,
                           d_->moe_done_ev, d_->adapt_done_ev})
        if (ev) cudaEventDestroy(ev);
    if (d_->st) cudaStreamDestroy(d_->st);
    if (d_->copy_st) cudaStreamDestroy(d_->copy_st);
    if (d_->ids_st) cudaStreamDestroy(d_->ids_st);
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
    const int64_t kv = D.opt.kv_int8 ? 2ll * (D.g.attn_dim + D.g.attn_dim / kKvGroup * 2) : 4ll * D.g.attn_dim;
    return (int64_t) n_attn * D.opt.max_ctx * (kv + D.g.index_dim + 4);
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
            if (cudaMemcpyAsync(dev + at + done, stage, c, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                err = "upload of " + n + " failed";
                return nullptr;
            }
        }
        at += in.bytes;
    }
    return dev;
}

bool Engine::Impl::take_mat(std::initializer_list<std::string> names, int rows, int cols, bool need_prefill, MatW& out,
                            std::string& err) {
    out = {};
    out.rows = rows;
    out.cols = cols;
    bool any_q8 = false, any_bf = false;
    uint64_t total = 0;
    for (const std::string& n : names) {
        auto it = tab.find(n);
        if (it == tab.end()) {
            err = "tensor " + n + " is not in the pack";
            return false;
        }
        if (is_q8_0(it->second.dtype)) any_q8 = true;
        else if (is_bf16(it->second.dtype)) any_bf = true;
        else {
            err = "tensor " + n + " has unsupported matrix dtype " + it->second.dtype;
            return false;
        }
        total += it->second.bytes;
    }
    if (any_q8 && any_bf) {
        err = "mixed BF16 and Q8_0 in joined matrix starting at " + *names.begin();
        return false;
    }
    if (!any_q8) {
        out.is_q8 = false;
        out.bf16 = (const uint16_t*) take(names, false, (uint64_t) rows * cols * 2, err);
        return out.bf16 != nullptr;
    }
    out.is_q8 = true;
    const uint64_t expect = (uint64_t) rows * (cols / 32) * 34;
    if (total != expect) {
        err = "Q8_0 matrix starting at " + *names.begin() + " holds " + std::to_string(total) + " bytes, expected " +
              std::to_string(expect);
        return false;
    }
    if (!stage && cudaHostAlloc(&stage, kStage, cudaHostAllocPortable) != cudaSuccess) {
        err = "cannot allocate the load staging buffer";
        return false;
    }
    // Allocate destination q8_planes [rows][cols] int8 + [rows][cols/32] fp16
    const size_t code_bytes = (size_t) rows * cols;
    const size_t sc_bytes = (size_t) rows * (cols / 32) * 2;
    uint8_t* planes = nullptr;
    CK(cudaMalloc((void**) &planes, code_bytes + sc_bytes));
    allocs.push_back(planes);
    out.q8_planes = planes;

    // Stream raw Q8_0 blocks in chunks of rows through a temporary device buffer, then convert into q8_planes.
    const size_t row_q8_bytes = (size_t) (cols / 32) * 34;
    const int chunk_rows = (int) std::max<size_t>(1, std::min<size_t>((size_t) rows, kStage / row_q8_bytes));
    uint8_t* tmp_raw = nullptr;
    CK(cudaMalloc((void**) &tmp_raw, (size_t) chunk_rows * row_q8_bytes));

    uint8_t* tmp_planes = nullptr;
    if (cudaMalloc((void**) &tmp_planes, (size_t) chunk_rows * (cols + (cols / 32) * 2)) != cudaSuccess) {
        cudaFree(tmp_raw);
        err = "out of VRAM converting Q8_0 " + *names.begin();
        return false;
    }

    int cur_row = 0;
    bool ok = true;
    for (const std::string& n : names) {
        const Info& in = tab[n];
        const int t_rows = (int) (in.bytes / row_q8_bytes);
        for (int r0 = 0; r0 < t_rows; r0 += chunk_rows) {
            const int nr = std::min(chunk_rows, t_rows - r0);
            const uint64_t nb = (uint64_t) nr * row_q8_bytes;
            if (!core::read_range_at(mf.range(in.section), in.off + (uint64_t) r0 * row_q8_bytes, stage, nb, err)) {
                ok = false;
                break;
            }
            if (cudaMemcpyAsync(tmp_raw, stage, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                err = "Q8_0 upload failed for " + n;
                ok = false;
                break;
            }
            K::wgemm::q8_planes(tmp_raw, nr, cols, tmp_planes, st);
            const size_t c_off = (size_t) (cur_row + r0) * cols;
            const size_t s_off = code_bytes + (size_t) (cur_row + r0) * (cols / 32) * 2;
            const size_t nr_codes = (size_t) nr * cols;
            const size_t nr_scales = (size_t) nr * (cols / 32) * 2;
            if (cudaMemcpyAsync(planes + c_off, tmp_planes, nr_codes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(planes + s_off, tmp_planes + nr_codes, nr_scales, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                err = "Q8_0 plane copy failed for " + n;
                ok = false;
                break;
            }
        }
        if (!ok) break;
        cur_row += t_rows;
    }
    cudaFree(tmp_raw);
    cudaFree(tmp_planes);
    if (!ok) return false;

    if (need_prefill) {
        uint16_t* sc_t = nullptr;
        CK(cudaMalloc((void**) &sc_t, PQ8::scale_plane_bytes(rows, cols)));
        allocs.push_back(sc_t);
        PQ8::transpose_scales(reinterpret_cast<const uint16_t*>(planes + code_bytes), rows, cols, sc_t, st);
        CK(cudaStreamSynchronize(st));
        out.q8_sc_t = sc_t;
    }
    return true;
}

bool Engine::Impl::take_joined(const std::vector<std::vector<std::string>>& part_names, const std::vector<int>& part_rows,
                               int cols, JoinedMatW& out, std::string& err) {
    out = {};
    out.n_parts = (int) part_names.size();
    std::vector<std::string> flat;
    int total_rows = 0;
    for (int i = 0; i < out.n_parts; ++i) {
        out.part_row0[i] = total_rows;
        out.part_rows[i] = part_rows[i];
        total_rows += part_rows[i];
        for (const std::string& s : part_names[i]) flat.push_back(s);
    }
    // Load the joined matrix as one contiguous MatW (without needing a single joined q8_sc_t; we build per-part q8_sc_t).
    out.all.rows = total_rows;
    out.all.cols = cols;
    bool any_q8 = false, any_bf = false;
    uint64_t total_bytes = 0;
    for (const std::string& n : flat) {
        auto it = tab.find(n);
        if (it == tab.end()) {
            err = "tensor " + n + " is not in the pack";
            return false;
        }
        if (is_q8_0(it->second.dtype)) any_q8 = true;
        else if (is_bf16(it->second.dtype)) any_bf = true;
        else {
            err = "tensor " + n + " has unsupported matrix dtype " + it->second.dtype;
            return false;
        }
        total_bytes += it->second.bytes;
    }
    if (any_q8 && any_bf) {
        err = "mixed BF16 and Q8_0 in joined matrix starting at " + flat[0];
        return false;
    }
    if (!stage && cudaHostAlloc(&stage, kStage, cudaHostAllocPortable) != cudaSuccess) {
        err = "cannot allocate the load staging buffer";
        return false;
    }
    if (!any_q8) {
        out.all.is_q8 = false;
        const uint64_t expect = (uint64_t) total_rows * cols * 2;
        if (total_bytes != expect) {
            err = "joined BF16 matrix starting at " + flat[0] + " holds " + std::to_string(total_bytes) +
                  " bytes, expected " + std::to_string(expect);
            return false;
        }
        uint8_t* dev = nullptr;
        CK(cudaMalloc((void**) &dev, total_bytes));
        allocs.push_back(dev);
        uint64_t at = 0;
        for (const std::string& n : flat) {
            const Info& in = tab[n];
            for (uint64_t done = 0; done < in.bytes; done += kStage) {
                const uint64_t c = std::min<uint64_t>(kStage, in.bytes - done);
                if (!core::read_range_at(mf.range(in.section), in.off + done, stage, c, err)) return false;
                CK(cudaMemcpyAsync(dev + at + done, stage, c, cudaMemcpyHostToDevice, st));
                CK(cudaStreamSynchronize(st));
            }
            at += in.bytes;
        }
        out.all.bf16 = reinterpret_cast<const uint16_t*>(dev);
        return true;
    }
    out.all.is_q8 = true;
    const uint64_t expect = (uint64_t) total_rows * (cols / 32) * 34;
    if (total_bytes != expect) {
        err = "joined Q8_0 matrix starting at " + flat[0] + " holds " + std::to_string(total_bytes) +
              " bytes, expected " + std::to_string(expect);
        return false;
    }
    const size_t code_bytes = (size_t) total_rows * cols;
    const size_t sc_bytes = (size_t) total_rows * (cols / 32) * 2;
    uint8_t* planes = nullptr;
    CK(cudaMalloc((void**) &planes, code_bytes + sc_bytes));
    allocs.push_back(planes);
    out.all.q8_planes = planes;

    const size_t row_q8_bytes = (size_t) (cols / 32) * 34;
    const int chunk_rows = (int) std::max<size_t>(1, std::min<size_t>((size_t) total_rows, kStage / row_q8_bytes));
    uint8_t* tmp_raw = nullptr;
    uint8_t* tmp_planes = nullptr;
    CK(cudaMalloc((void**) &tmp_raw, (size_t) chunk_rows * row_q8_bytes));
    if (cudaMalloc((void**) &tmp_planes, (size_t) chunk_rows * (cols + (cols / 32) * 2)) != cudaSuccess) {
        cudaFree(tmp_raw);
        err = "out of VRAM converting joined Q8_0 " + flat[0];
        return false;
    }
    int cur_row = 0;
    bool ok = true;
    for (const std::string& n : flat) {
        const Info& in = tab[n];
        const int t_rows = (int) (in.bytes / row_q8_bytes);
        for (int r0 = 0; r0 < t_rows; r0 += chunk_rows) {
            const int nr = std::min(chunk_rows, t_rows - r0);
            const uint64_t nb = (uint64_t) nr * row_q8_bytes;
            if (!core::read_range_at(mf.range(in.section), in.off + (uint64_t) r0 * row_q8_bytes, stage, nb, err)) {
                ok = false;
                break;
            }
            if (cudaMemcpyAsync(tmp_raw, stage, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                err = "Q8_0 upload failed for " + n;
                ok = false;
                break;
            }
            K::wgemm::q8_planes(tmp_raw, nr, cols, tmp_planes, st);
            const size_t c_off = (size_t) (cur_row + r0) * cols;
            const size_t s_off = code_bytes + (size_t) (cur_row + r0) * (cols / 32) * 2;
            const size_t nr_codes = (size_t) nr * cols;
            const size_t nr_scales = (size_t) nr * (cols / 32) * 2;
            if (cudaMemcpyAsync(planes + c_off, tmp_planes, nr_codes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(planes + s_off, tmp_planes + nr_codes, nr_scales, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                err = "Q8_0 plane copy failed for " + n;
                ok = false;
                break;
            }
        }
        if (!ok) break;
        cur_row += t_rows;
    }
    cudaFree(tmp_raw);
    cudaFree(tmp_planes);
    if (!ok) return false;

    const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(planes + code_bytes);
    for (int i = 0; i < out.n_parts; ++i) {
        uint16_t* sc_t = nullptr;
        CK(cudaMalloc((void**) &sc_t, PQ8::scale_plane_bytes(out.part_rows[i], cols)));
        allocs.push_back(sc_t);
        PQ8::transpose_scales(sc_base + (size_t) out.part_row0[i] * (cols / 32), out.part_rows[i], cols, sc_t, st);
        out.part_sc_t[i] = sc_t;
    }
    CK(cudaStreamSynchronize(st));
    return true;
}

bool Engine::Impl::load_block(BlockW& b, std::string& err) {
    const Block& p = b.plan;
    const std::string a = layer_prefix(p.mixer_layer());
    const int H = g.hidden;
    auto bf = [&](std::initializer_list<std::string> n, uint64_t expect = 0) { return (const uint16_t*) take(n, false, expect, err); };
    auto fl = [&](std::initializer_list<std::string> n, uint64_t expect = 0) { return (const float*) take(n, true, expect, err); };
    b.attn = {bf({a + "attention_connection.reader.read_logit"}), bf({a + "attention_connection.writer.write_logit"}),
              bf({a + "attention_connection.writer.discount.retention_logit"}), bf({a + "attention_norm.weight"}, (uint64_t) H * 2)};
    if (!err.empty()) return false;
    const std::string at = a + "attention.";
    if (p.mixer == Mixer::Gdp) {
        const int C = gd.channels(), Z = gd.out_dim(), DB = gd.heads + gd.heads * gd.hh;
        if (!take_joined({{at + "wq.weight", at + "wk.weight", at + "wv.weight"},
                          {at + "wo_gate.weight"},
                          {at + "w_decay.weight", at + "w_beta.weight"}},
                         {C, Z, DB}, H, b.gdp_in, err))
            return false;
        b.conv = bf({at + "q_conv1d.weight", at + "k_conv1d.weight", at + "v_conv1d.weight"}, (uint64_t) C * gd.conv * 2);
        b.a_log = bf({at + "decay.A_log"}, (uint64_t) gd.heads * 2);
        b.dt_bias = bf({at + "decay.dt_bias"}, (uint64_t) gd.heads * 2);
        b.o_norm = bf({at + "o_norm.weight"}, (uint64_t) Z * 2);
        if (!err.empty()) return false;
        if (!take_mat({at + "wo.weight"}, H, Z, true, b.wo, err)) return false;
    } else {
        const int QD = g.attn_heads * g.attn_dim;
        if (!p.has_indexer) {
            err = "attention at sublayer " + std::to_string(p.mixer_sublayer) + " has no indexer; only sparse attention is run";
            return false;
        }
        const std::string ix = at + "indexer.";
        const int IQ = g.index_heads * g.index_dim;
        if (!take_joined({{at + "wq.weight"}, {at + "wk.weight"}, {at + "wv.weight"}, {ix + "weights_proj.weight"}, {ix + "wk.weight"}},
                         {QD, g.attn_dim, g.attn_dim, g.index_heads, g.index_dim}, H, b.attn_in, err))
            return false;
        if (!take_mat({at + "wo.weight"}, H, QD, true, b.ao, err)) return false;
        if (!take_mat({ix + "wq_b.weight"}, IQ, H, true, b.iq_b, err)) return false;
        b.iq_ln_w = fl({ix + "q_input_norm.weight"}, (uint64_t) H * 2);
        b.iq_ln_b = fl({ix + "q_input_norm.bias"}, (uint64_t) H * 2);
        b.ik_ln_w = bf({ix + "k_norm.weight"}, (uint64_t) g.index_dim * 2);
        b.ik_ln_b = bf({ix + "k_norm.bias"}, (uint64_t) g.index_dim * 2);
        if (!err.empty()) return false;
        const size_t cap = (size_t) opt.max_ctx;
        if (!alloc_kv(b, err) || !alloc(b.kcodes, cap * g.index_dim, err) || !alloc(b.kscale, cap, err)) return false;
    }
    if (p.ffn != Ffn::None) {
        const std::string f = layer_prefix(p.ffn_layer());
        b.ffn = {bf({f + "ffn_connection.reader.read_logit"}), bf({f + "ffn_connection.writer.write_logit"}),
                 bf({f + "ffn_connection.writer.discount.retention_logit"}), bf({f + "ffn_norm.weight"}, (uint64_t) H * 2)};
        if (!err.empty()) return false;
        if (p.ffn == Ffn::Dense) {
            const std::string d = f + "ffn.ffn.";
            if (!take_mat({d + "w1.weight"}, g.dense_ffn, H, true, b.w1, err)) return false;
            if (!take_mat({d + "w2.weight"}, H, g.dense_ffn, true, b.w2, err)) return false;
        } else {
            b.gate_f = nullptr;
            const std::string& gn = a + "gate.weight";
            if (tab.count(gn) && is_bf16(tab[gn].dtype)) b.gate_bf = bf({gn}, (uint64_t) kExperts * H * 2);
            else b.gate_f = fl({gn}, (uint64_t) kExperts * H * 4);
            b.bias = fl({a + "router_biases"}, 0);
            b.routed_norm = fl({a + "routed_expert_norm.weight"}, (uint64_t) g.latent * 2);
            b.shortcut = {bf({a + "shortcut_moe_reader.read_logit"}), nullptr, nullptr,
                          bf({a + "shortcut_moe_pre_norm.weight"}, (uint64_t) H * 2)};
            if (!err.empty()) return false;
            if (!take_mat({a + "routed_expert_down_proj.weight"}, g.latent, H, true, b.down, err)) return false;
            if (!take_mat({a + "routed_expert_up_proj.weight"}, H, g.latent, true, b.up, err)) return false;
            if (!take_mat({a + "shared_experts.w1.weight"}, g.shared_ffn, H, true, b.sw1, err)) return false;
            if (!take_mat({a + "shared_experts.w2.weight"}, H, g.shared_ffn, true, b.sw2, err)) return false;
        }
    }
    return err.empty();
}

bool Engine::Impl::load_mtp(std::string& err) {
    const std::string a = "mtp_layers.0.", at = a + "attention.", ix = at + "indexer.";
    const int H = g.hidden;
    auto bf = [&](std::initializer_list<std::string> n, uint64_t expect = 0) { return (const uint16_t*) take(n, false, expect, err); };
    auto fl = [&](std::initializer_list<std::string> n, uint64_t expect = 0) { return (const float*) take(n, true, expect, err); };
    mtp.plan.mixer = Mixer::Attention;
    mtp.plan.ffn = Ffn::Moe;
    mtp.plan.has_indexer = mtp.plan.sparse = true;
    if (!take_mat({"mtp_linear.weight"}, H, 2 * H, true, mtp_linear, err)) return false;
    mtp_norm = fl({"mtp_norm.weight"}, (uint64_t) H * 2);
    mtp_norm_e = fl({"mtp_norm_e.weight"}, (uint64_t) H * 2);
    mtp_norm_h = fl({"mtp_norm_h.weight"}, (uint64_t) H * 2);
    const int QD = g.attn_heads * g.attn_dim, IQ = g.index_heads * g.index_dim;
    if (!take_joined({{at + "wq.weight"}, {at + "wk.weight"}, {at + "wv.weight"}, {ix + "weights_proj.weight"}, {ix + "wk.weight"}},
                     {QD, g.attn_dim, g.attn_dim, g.index_heads, g.index_dim}, H, mtp.attn_in, err))
        return false;
    if (!take_mat({at + "wo.weight"}, H, QD, true, mtp.ao, err)) return false;
    if (!take_mat({ix + "wq_b.weight"}, IQ, H, true, mtp.iq_b, err)) return false;
    mtp.iq_ln_w = fl({ix + "q_input_norm.weight"}, (uint64_t) H * 2);
    mtp.iq_ln_b = fl({ix + "q_input_norm.bias"}, (uint64_t) H * 2);
    mtp.ik_ln_w = bf({ix + "k_norm.weight"}, (uint64_t) g.index_dim * 2);
    mtp.ik_ln_b = bf({ix + "k_norm.bias"}, (uint64_t) g.index_dim * 2);
    mtp.attn_norm_f = fl({a + "attention_norm.weight"}, (uint64_t) H * 2);
    mtp.ffn_norm_f = fl({a + "ffn_norm.weight"}, (uint64_t) H * 2);
    mtp.shortcut_norm_f = fl({a + "shortcut_moe_pre_norm.weight"}, (uint64_t) H * 2);
    const std::string& gn = a + "gate.weight";
    if (tab.count(gn) && is_bf16(tab[gn].dtype)) mtp.gate_bf = bf({gn}, (uint64_t) kExperts * H * 2);
    else mtp.gate_f = fl({gn}, (uint64_t) kExperts * H * 4);
    mtp.bias = fl({a + "router_biases"}, 0);
    mtp.routed_norm = fl({a + "routed_expert_norm.weight"}, (uint64_t) g.latent * 2);
    if (!err.empty()) return false;
    if (!take_mat({a + "routed_expert_down_proj.weight"}, g.latent, H, true, mtp.down, err)) return false;
    if (!take_mat({a + "routed_expert_up_proj.weight"}, H, g.latent, true, mtp.up, err)) return false;
    if (!take_mat({a + "shared_experts.w1.weight"}, g.shared_ffn, H, true, mtp.sw1, err)) return false;
    if (!take_mat({a + "shared_experts.w2.weight"}, H, g.shared_ffn, true, mtp.sw2, err)) return false;
    const size_t cap = (size_t) opt.max_ctx;
    return alloc_kv(mtp, err) && alloc(mtp.kcodes, cap * g.index_dim, err) && alloc(mtp.kscale, cap, err);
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
    const int file_eblocks = (int) blocks->items.size();
    const core::ModelFile::Section* sec = mf.find("experts");
    if (!sec || sec->bytes != (uint64_t) file_eblocks * kExperts * blob) {
        err = "the experts section does not hold " + std::to_string(file_eblocks) + " blocks of 512 blobs";
        return false;
    }
    n_eblocks = file_eblocks;
    if (!has_mtp) {
        auto it = at.find("mtp0");
        if (it != at.end() && it->second == file_eblocks - 1) n_eblocks = file_eblocks - 1;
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
    CK(cudaStreamCreateWithFlags(&ids_st, cudaStreamNonBlocking));
    for (cudaEvent_t* ev : {&ready[0], &ready[1], &used[0], &used[1], &ids_ev, &lat_ev, &lat_done, &moe_done_ev, &adapt_done_ev})
        CK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));

    CK(cudaMalloc((void**) &staging, (size_t) 2 * kStageHalf * blob));
    allocs.push_back((void*) staging);
    CK(cudaHostAlloc((void**) &dma_bounce_h, (size_t) kBounceBlobs * blob, cudaHostAllocPortable));
    host_allocs.push_back((void*) dma_bounce_h);
    CK(cudaMalloc((void**) &dev_tabs, (size_t) n_eblocks * kExperts * sizeof(void*)));
    allocs.push_back((void*) dev_tabs);
    for (int i = 0; i < 2; ++i) {
        CK(cudaMalloc((void**) &stage_tab[i], kExperts * sizeof(void*)));
        allocs.push_back((void*) stage_tab[i]);
    }
    CK(cudaHostAlloc((void**) &stage_tab_h, kExperts * sizeof(void*), cudaHostAllocPortable));
    host_allocs.push_back((void*) stage_tab_h);
    CK(cudaHostAlloc((void**) &tab_host_pin, (size_t) n_eblocks * kExperts * sizeof(void*), cudaHostAllocPortable));
    host_allocs.push_back((void*) tab_host_pin);
    CK(cudaHostAlloc((void**) &ids_h, (size_t) kChunk * g.top_k * sizeof(int32_t), cudaHostAllocPortable));
    host_allocs.push_back((void*) ids_h);
    CK(cudaHostAlloc((void**) &rw_h, (size_t) kChunk * g.top_k * sizeof(float), cudaHostAllocPortable));
    host_allocs.push_back((void*) rw_h);
    CK(cudaHostAlloc((void**) &lat_h, (size_t) kChunk * g.latent * sizeof(float), cudaHostAllocPortable));
    host_allocs.push_back((void*) lat_h);
    CK(cudaHostAlloc((void**) &cpu_out_h, ((size_t) kChunk * g.latent * sizeof(float) + (size_t) kChunk * g.top_k + 63) & ~63ull,
                     cudaHostAllocPortable));
    host_allocs.push_back((void*) cpu_out_h);
    CK(cudaHostAlloc((void**) &gpu_groups_h, (size_t) kChunk * g.top_k * sizeof(ExpertGroup), cudaHostAllocPortable));
    host_allocs.push_back((void*) gpu_groups_h);
    CK(cudaHostAlloc((void**) &gpu_mask_h, (size_t) kChunk * g.top_k * sizeof(uint8_t), cudaHostAllocPortable));
    host_allocs.push_back((void*) gpu_mask_h);

    CK(cudaHostAlloc((void**) &mapped_d2h_h, (size_t) n_eblocks * sizeof(MappedD2hSlot),
                     cudaHostAllocMapped | cudaHostAllocPortable));
    host_allocs.push_back((void*) mapped_d2h_h);
    std::memset(mapped_d2h_h, 0, (size_t) n_eblocks * sizeof(MappedD2hSlot));
    CK(cudaHostGetDevicePointer((void**) &mapped_d2h_d, (void*) mapped_d2h_h, 0));

    CK(cudaHostAlloc((void**) &mapped_h2d_h, (size_t) n_eblocks * sizeof(MappedH2dSlot),
                     cudaHostAllocMapped | cudaHostAllocPortable));
    host_allocs.push_back((void*) mapped_h2d_h);
    std::memset(mapped_h2d_h, 0, (size_t) n_eblocks * sizeof(MappedH2dSlot));
    CK(cudaHostGetDevicePointer((void**) &mapped_h2d_d, (void*) mapped_h2d_h, 0));

    if (!alloc(d_moe_seq, (size_t) n_eblocks, err)) return false;
    h_moe_seq.assign((size_t) n_eblocks, 0u);
    CK(cudaHostAlloc((void**) &mapped_pick_h, sizeof(MappedPickSlot), cudaHostAllocMapped | cudaHostAllocPortable));
    host_allocs.push_back((void*) mapped_pick_h);
    std::memset(mapped_pick_h, 0, sizeof(MappedPickSlot));
    CK(cudaHostGetDevicePointer((void**) &mapped_pick_d, (void*) mapped_pick_h, 0));
    if (!alloc(d_pick_seq, 1, err)) return false;
    h_pick_seq = 0;

    // Experts in regular host RAM (no locked pages). --resident-experts: the VRAM slots fill first, from the file, and
    // the RAM copy then takes the blocks the RAM budget holds; the rest is read through a mapped view.
    const size_t bytes = (size_t) kExperts * blob;
    const core::FileRange erange = mf.range("experts");
    host_experts.assign((size_t) n_eblocks, {});
    host_blk.assign((size_t) n_eblocks, nullptr);
    if (!opt.resident_experts)
        for (int e = 0; e < n_eblocks; ++e)
            if (!copy_host_block(erange, e, bytes, err)) return false;

    // VRAM slots sized from remaining free memory.
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t room = free_b > opt.vram_reserve ? free_b - opt.vram_reserve : 0;
    n_slots = (int) std::min<size_t>((size_t) n_eblocks * kExperts, room / blob);
    if (n_slots > 0) CK(cudaMalloc(&slots, (size_t) n_slots * blob));

    std::string perr;
    std::string src = opt.profile;
    uint64_t sz = 0;
    if (!opt.profile_save.empty() && platform::file_size(opt.profile_save, sz) && sz > 0) src = opt.profile_save;
    int64_t prof_slots = 0;
    if (!src.empty() && !core::read_expert_profile(core::FileRange(src), n_eblocks, kExperts, prior, prof_slots, perr)) {
        log::warn("mistral5", "profile %s not used: %s", src.c_str(), perr.c_str());
        prior.clear();
    }
    const size_t total_exp = (size_t) n_eblocks * kExperts;
    std::vector<int> order;
    order.reserve(total_exp);
    std::vector<uint8_t> seen(total_exp, 0);
    for (const auto& [l, e] : prior) {
        order.push_back(l * kExperts + e);
        seen[(size_t) order.back()] = 1;
    }
    for (int e = 0; e < kExperts; ++e)
        for (int l = 0; l < n_eblocks; ++l)
            if (!seen[(size_t) l * kExperts + e]) order.push_back(l * kExperts + e);

    tab_host.assign(total_exp, nullptr);
    resident.assign(total_exp, 0);
    slot_of_exp.assign(total_exp, -1);
    exp_in_slot.assign(n_slots, -1);
    block_res_cnt.assign((size_t) n_eblocks, 0);
    ema_heat.assign(total_exp, 0.f);
    // Keep adaptive cache enabled when not all experts fit in VRAM.
    adapt_on = opt.adapt_every != 0 && n_slots > 0 && n_slots < (int) total_exp;

    if (!opt.profile_save.empty()) {
        CK(cudaMalloc((void**) &heat, total_exp * sizeof(uint32_t)));
        CK(cudaMemset(heat, 0, total_exp * sizeof(uint32_t)));
        allocs.push_back((void*) heat);
    }

    // Upload initial resident experts via pinned bounce buffer.
    for (int s = 0; s < n_slots; s += kStageHalf) {
        const int cnt = std::min(kStageHalf, n_slots - s);
        for (int i = 0; i < cnt; ++i) {
            const int id = order[s + i];
            uint8_t* to = dma_bounce_h + (size_t) i * blob;
            const uint8_t* from = host_blk[(size_t) (id / kExperts)];
            if (from) std::memcpy(to, from + (size_t) (id % kExperts) * blob, blob);
            else if (!core::read_range_at(erange, (uint64_t) id * blob, to, blob, err)) return false;
            uint8_t* dst = (uint8_t*) slots + (size_t) (s + i) * blob;
            tab_host[(size_t) id] = dst;
            resident[(size_t) id] = 1;
            slot_of_exp[(size_t) id] = s + i;
            exp_in_slot[s + i] = id;
            ++block_res_cnt[(size_t) (id / kExperts)];
        }
        CK(cudaMemcpyAsync((uint8_t*) slots + (size_t) s * blob, dma_bounce_h, (size_t) cnt * blob, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }
    CK(cudaMemcpyAsync((void*) dev_tabs, tab_host.data(), total_exp * sizeof(void*), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    if (opt.resident_experts && !place_host_experts(erange, bytes, err)) return false;
    cpu_pool = std::make_unique<CpuExpertPool>(opt.pool_workers);
    return true;
}

bool Engine::load(const EngineOptions& o, std::string& err) {
    Impl& D = *d_;
    D.opt = o;
    D.prof_on = std::getenv("M5_PROFILE") != nullptr;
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
    g.sharing.resize(g.pattern.size(), "full");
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
            if (o.spec >= 2 && (!D.alloc(b.rec_qkv, (size_t) kMaxWindow * C, err) ||
                                !D.alloc(b.rec_db, (size_t) kMaxWindow * DB, err) ||
                                !D.alloc(b.rec_z, (size_t) kMaxWindow * g.gdp.out_dim(), err)))
                return false;
            ++gi;
        }
    }
    {
        std::string e;
        D.out_norm = (const uint16_t*) D.take({"norm.weight"}, false, (uint64_t) g.hidden * 2, e);
        D.readout = (const uint16_t*) D.take({"wide_residual_readout.read_logit"}, false, (uint64_t) g.streams * 2, e);
        if (!e.empty()) {
            err = o.pack + ": " + e;
            return false;
        }
        if (!D.take_mat({"output.weight"}, g.vocab, g.hidden, false, D.head, e)) {
            err = o.pack + ": " + e;
            return false;
        }
        auto it = D.tab.find("tok_embeddings.weight");
        if (it == D.tab.end()) {
            err = o.pack + ": tok_embeddings.weight is missing";
            return false;
        }
        D.embd_is_q8 = is_q8_0(it->second.dtype);
        const uint64_t expect_emb = D.embd_is_q8 ? (uint64_t) g.vocab * (g.hidden / 32) * 34 : (uint64_t) g.vocab * g.hidden * 2;
        if (!(D.embd_is_q8 || is_bf16(it->second.dtype)) || it->second.bytes != expect_emb) {
            err = o.pack + ": tok_embeddings.weight has unexpected dtype or size";
            return false;
        }
        D.embd_host.resize(it->second.bytes);
        if (!core::read_range_at(D.mf.range(it->second.section), it->second.off, D.embd_host.data(), it->second.bytes, err))
            return false;
    }
    D.has_mtp = o.spec >= 2 && D.tab.count("mtp_linear.weight") > 0;
    if (D.has_mtp) {
        std::string e;
        if (!D.load_mtp(e)) {
            log::warn("mistral5", "drafter off: %s", e.c_str());
            D.has_mtp = false;
        }
    }
    // Allocate all activations, Q8 scratch, and MTP buffers BEFORE load_experts so VRAM slot sizing is exact.
    const int R = kChunk, H = g.hidden, W = g.streams;
    const int QD = g.attn_heads * g.attn_dim, TK = R * g.top_k;
    const int gdp_fuse_w = C + g.gdp.out_dim() + DB;
    const int attn_fuse_w = QD + 2 * g.attn_dim + g.index_heads + g.index_dim;
    D.idx_rows = (int) std::max<int64_t>(1, std::min<int64_t>(R, (32ll << 20) / std::max(1, o.max_ctx)));
    bool ok = D.alloc(D.x, (size_t) R * H, err) && D.alloc(D.S, (size_t) R * W * H, err) && D.alloc(D.xn, (size_t) R * H, err) &&
              D.alloc(D.xf, (size_t) R * H, err) && D.alloc(D.xs, (size_t) R * H, err) && D.alloc(D.upd, (size_t) R * H, err) &&
              D.alloc(D.extra, (size_t) R * H, err) && D.alloc(D.xo, (size_t) R * H, err) &&
              D.alloc(D.qkv, (size_t) R * C, err) && D.alloc(D.cv, (size_t) R * C, err) && D.alloc(D.db, (size_t) R * DB, err) &&
              D.alloc(D.z, (size_t) R * g.gdp.out_dim(), err) && D.alloc(D.go, (size_t) R * g.gdp.out_dim(), err) &&
              D.alloc(D.gdp_fuse, (size_t) gdp_fuse_w, err) && D.alloc(D.attn_fuse, (size_t) attn_fuse_w, err) &&
              D.alloc(D.q, (size_t) R * QD, err) && D.alloc(D.k, (size_t) R * g.attn_dim, err) &&
              D.alloc(D.v, (size_t) R * g.attn_dim, err) && D.alloc(D.att, (size_t) R * QD, err) &&
              D.alloc(D.xln, (size_t) R * H, err) && D.alloc(D.iq, (size_t) R * g.index_heads * g.index_dim, err) &&
              D.alloc(D.iw, (size_t) R * g.index_heads, err) && D.alloc(D.ik, (size_t) R * g.index_dim, err) &&
              D.alloc(D.wq8, (size_t) R * g.index_heads, err) && D.alloc(D.q8, (size_t) R * g.index_heads * g.index_dim, err) &&
              D.alloc(D.idx, (size_t) R * g.index_topk, err) && D.alloc(D.idx_ws, (size_t) D.idx_rows * o.max_ctx, err) &&
              D.alloc(D.attn_ws, sparse_mqa_ws_floats(g.index_topk, kAttnChunk), err) &&
              D.alloc(D.h, (size_t) R * g.dense_ffn, err) && D.alloc(D.sh, (size_t) R * g.shared_ffn, err) &&
              D.alloc(D.rlog, (size_t) R * g.n_expert, err) && D.alloc(D.rw, (size_t) TK, err) && D.alloc(D.ids, (size_t) TK, err) &&
              D.alloc(D.lat, (size_t) R * g.latent, err) && D.alloc(D.lat2, (size_t) R * g.latent, err) &&
              D.alloc(D.routed, (size_t) R * H, err) && D.alloc(D.h_ws, (size_t) TK * g.shared_ffn, err) &&
              D.alloc(D.y_ws, (size_t) TK * g.latent, err) && D.alloc(D.cpu_out_d, (size_t) R * g.latent + (size_t) TK, err) &&
              D.alloc(D.gpu_mask_d, (size_t) TK, err) && D.alloc(D.groups, (size_t) TK, err) &&
              D.alloc(D.n_groups, 1, err) && D.alloc(D.logit, (size_t) kMaxWindow * g.vocab, err) &&
              D.alloc(D.d_tok, R, err) && D.alloc(D.pick, kMaxWindow + 1, err);
    if (!ok) return false;
    if (D.has_mtp && !(D.alloc(D.tap, (size_t) kMaxWindow * H, err) && D.alloc(D.pend_h, H, err) && D.alloc(D.dh, H, err) &&
                       D.alloc(D.mtp_logit, g.vocab, err) && D.alloc(D.cat, (size_t) R * 2 * H, err)))
        return false;
    {
        // Q8_0 activation scratch: max width is dense_ffn (12288)
        const size_t q8_dec = q8_act_sm86_bytes(g.dense_ffn, kMaxWindow);
        const size_t q8_pre = PQ8::act_bytes(R, g.dense_ffn);
        CK(cudaMalloc(&D.x_q8_1, q8_dec));
        D.allocs.push_back(D.x_q8_1);
        CK(cudaMalloc(&D.pq8_act, q8_pre));
        D.allocs.push_back(D.pq8_act);
    }
    if (!D.load_experts(err)) return false;
    D.mtp_on = D.has_mtp && D.mtp.expert_block >= 0;
    CK(cudaHostAlloc((void**) &D.embd_out_h, (size_t) R * H * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable));
    D.host_allocs.push_back(D.embd_out_h);
    CK(cudaHostGetDevicePointer((void**) &D.embd_out_d, (void*) D.embd_out_h, 0));
    CK(cudaHostAlloc((void**) &D.pin_pick, kMaxWindow * sizeof(int32_t), cudaHostAllocPortable));
    D.host_allocs.push_back(D.pin_pick);
    CK(cudaStreamSynchronize(D.st));
    log::info("mistral5", "trunk %s, experts: %d of %d in VRAM (%.2f GiB), cpu pool %dT, kv %s %.2f GiB, drafter %s",
              D.head.is_q8 ? "Q8_0" : "BF16", D.n_slots, D.n_eblocks * kExperts, (double) D.n_slots * D.blob / (1 << 30),
              D.cpu_pool->threads(), o.kv_int8 ? "int8" : "bf16", (double) kv_bytes() / (1 << 30), D.mtp_on ? "on" : "off");
    return true;
}

// ------------------------------------------------------------------------------------------------------ forward

void Engine::Impl::gather_embed(const int32_t* tokens, int n, bool to_dev) {
    const int H = g.hidden;
    if (embd_is_q8) {
        const size_t nblk = (size_t) (H / 32);
        const size_t row_bytes = nblk * 34;
        for (int t = 0; t < n; ++t) {
            const uint8_t* src = embd_host.data() + (size_t) tokens[t] * row_bytes;
            float* dst = embd_out_h + (size_t) t * H;
            for (size_t b = 0; b < nblk; ++b) {
                const uint8_t* blk = src + b * 34;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = fp16_to_f32(d16);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* o = dst + b * 32;
                for (int i = 0; i < 32; ++i) o[i] = bf16r((float) qs[i] * d);
            }
        }
    } else {
        const uint16_t* tbl = reinterpret_cast<const uint16_t*>(embd_host.data());
        for (int t = 0; t < n; ++t) {
            const uint16_t* src = tbl + (size_t) tokens[t] * H;
            float* dst = embd_out_h + (size_t) t * H;
            for (int i = 0; i < H; ++i) dst[i] = bf16_to_f32(src[i]);
        }
    }
    if (to_dev) {
        CKT(cudaMemcpyAsync(x, embd_out_h, (size_t) n * H * sizeof(float), cudaMemcpyHostToDevice, st));
    } else {
        std::atomic_thread_fence(std::memory_order_release);
    }
}

void Engine::Impl::linear_mat(const float* in, const MatW& w, float* out, int n, bool round_out) {
    if (!w.is_q8) {
        if (n <= kMaxWindow) {
            K::bf16_gemv_fp32_mmvf_multi(in, w.cols, w.bf16, out, w.rows, w.cols, w.rows, n, st);
            if (round_out) round_bf16(out, (int64_t) n * w.rows, st);
        } else {
            bf16_linear(in, w.bf16, out, n, w.cols, w.rows, round_out, st);
        }
        return;
    }
    if (n <= kMaxWindow) {
        q8_quantize_sm86(in, x_q8_1, w.cols, n, st);
        q8_gemv_sm86(w.q8_planes, x_q8_1, out, w.cols, w.rows, n,
                     round_out ? Q8Epilogue::Bf16 : Q8Epilogue::Plain, g.clamp, st);
    } else {
        PQ8::quantize(in, n, w.cols, w.cols, pq8_act, st);
        PQ8::gemm(static_cast<const int8_t*>(w.q8_planes), w.q8_sc_t, w.rows, w.cols, pq8_act, n, out, w.rows,
                  PQ8::Epilogue::Store, st);
        if (round_out) round_bf16(out, (int64_t) n * w.rows, st);
    }
}

void Engine::Impl::gdp_mixer(BlockW& b, const float* in, int n, bool record) {
    const int C = gd.channels(), DB = gd.heads + gd.heads * gd.hh, Z = gd.out_dim(), H = g.hidden;
    float *qkv_p = qkv, *z_p = z, *db_p = db;
    if (n == 1) {
        // Single fused projection for wqkv | wz | wdb (18,528 x 3,072) -> eliminates 2 launches & 2 round_bf16 calls.
        linear_mat(in, b.gdp_in.all, gdp_fuse, 1, true);
        qkv_p = gdp_fuse;
        z_p = gdp_fuse + C;
        db_p = gdp_fuse + C + Z;
    } else if (b.gdp_in.all.is_q8) {
        if (n <= kMaxWindow) {
            q8_quantize_sm86(in, x_q8_1, H, n, st);
            Q8Seg5 seg;
            seg.n = 3;
            for (int i = 0; i < 3; ++i) {
                seg.row0[i] = b.gdp_in.part_row0[i];
                seg.n_out[i] = b.gdp_in.part_rows[i];
            }
            seg.y[0] = qkv; seg.y[1] = z; seg.y[2] = db;
            q8_gemv_sm86_segments(b.gdp_in.all.q8_planes, b.gdp_in.all.rows, seg, x_q8_1, H, n, Q8Epilogue::Bf16, g.clamp, st);
        } else {
            PQ8::quantize(in, n, H, H, pq8_act, st);
            const int8_t* codes = static_cast<const int8_t*>(b.gdp_in.all.q8_planes);
            const PQ8::Segment segs[3] = {
                {codes + (size_t) b.gdp_in.part_row0[0] * H, C, b.gdp_in.part_sc_t[0], qkv, C},
                {codes + (size_t) b.gdp_in.part_row0[1] * H, Z, b.gdp_in.part_sc_t[1], z, Z},
                {codes + (size_t) b.gdp_in.part_row0[2] * H, DB, b.gdp_in.part_sc_t[2], db, DB},
            };
            PQ8::gemm_segmented(segs, 3, H, pq8_act, n, PQ8::Epilogue::Store, st);
            round_bf16(qkv, (int64_t) n * C, st);
            round_bf16(z, (int64_t) n * Z, st);
            round_bf16(db, (int64_t) n * DB, st);
        }
    } else {
        const uint16_t* w0 = b.gdp_in.all.bf16;
        const uint16_t* w1 = w0 + (size_t) C * H;
        const uint16_t* w2 = w1 + (size_t) Z * H;
        if (n <= kMaxWindow) {
            K::bf16_gemv_fp32_mmvf_multi(in, H, w0, qkv, C, H, C, n, st);
            K::bf16_gemv_fp32_mmvf_pair(in, H, w1, z, Z, Z, w2, db, DB, DB, H, n, st);
            round_bf16(qkv, (int64_t) n * C, st);
            round_bf16(z, (int64_t) n * Z, st);
            round_bf16(db, (int64_t) n * DB, st);
        } else {
            bf16_linear(in, w0, qkv, n, H, C, true, st);
            bf16_linear(in, w1, z, n, H, Z, true, st);
            bf16_linear(in, w2, db, n, H, DB, true, st);
        }
    }
    if (record) {
        CKT(cudaMemcpyAsync(b.rec_qkv, qkv_p, (size_t) n * C * 4, cudaMemcpyDeviceToDevice, st));
        CKT(cudaMemcpyAsync(b.rec_db, db_p, (size_t) n * DB * 4, cudaMemcpyDeviceToDevice, st));
        CKT(cudaMemcpyAsync(b.rec_z, z_p, (size_t) n * Z * 4, cudaMemcpyDeviceToDevice, st));
    }
    gdp_conv(gd, qkv_p, b.conv, b.hist, b.hist, n, cv, n, st);
    gdp_recur(gd, cv, db_p, z_p, b.a_log, b.dt_bias, b.o_norm, b.state, b.state, n, go, n, st);
    linear_mat(go, b.wo, upd, n, true);
}

void Engine::Impl::attn_mixer_pre(BlockW& b, const float* in, int n) {
    const int H = g.hidden, QD = g.attn_heads * g.attn_dim;
    float* iw_p = iw;
    if (n == 1) {
        linear_mat(in, b.attn_in.all, attn_fuse, 1, true);
        iw_p = attn_fuse + QD + 2 * g.attn_dim;
    } else if (b.attn_in.all.is_q8) {
        if (n <= kMaxWindow) {
            q8_quantize_sm86(in, x_q8_1, H, n, st);
            Q8Seg5 seg;
            seg.n = 5;
            for (int i = 0; i < 5; ++i) {
                seg.row0[i] = b.attn_in.part_row0[i];
                seg.n_out[i] = b.attn_in.part_rows[i];
            }
            seg.y[0] = q; seg.y[1] = k; seg.y[2] = v; seg.y[3] = iw; seg.y[4] = ik;
            q8_gemv_sm86_segments(b.attn_in.all.q8_planes, b.attn_in.all.rows, seg, x_q8_1, H, n, Q8Epilogue::Bf16, g.clamp, st);
        } else {
            PQ8::quantize(in, n, H, H, pq8_act, st);
            const int8_t* codes = static_cast<const int8_t*>(b.attn_in.all.q8_planes);
            const PQ8::Segment s1[3] = {
                {codes + (size_t) b.attn_in.part_row0[0] * H, QD, b.attn_in.part_sc_t[0], q, QD},
                {codes + (size_t) b.attn_in.part_row0[1] * H, g.attn_dim, b.attn_in.part_sc_t[1], k, g.attn_dim},
                {codes + (size_t) b.attn_in.part_row0[2] * H, g.attn_dim, b.attn_in.part_sc_t[2], v, g.attn_dim},
            };
            PQ8::gemm_segmented(s1, 3, H, pq8_act, n, PQ8::Epilogue::Store, st);
            const PQ8::Segment s2[2] = {
                {codes + (size_t) b.attn_in.part_row0[3] * H, g.index_heads, b.attn_in.part_sc_t[3], iw, g.index_heads},
                {codes + (size_t) b.attn_in.part_row0[4] * H, g.index_dim, b.attn_in.part_sc_t[4], ik, g.index_dim},
            };
            PQ8::gemm_segmented(s2, 2, H, pq8_act, n, PQ8::Epilogue::Store, st);
            round_bf16(q, (int64_t) n * QD, st);
            round_bf16(k, (int64_t) n * g.attn_dim, st);
            round_bf16(v, (int64_t) n * g.attn_dim, st);
            round_bf16(iw, (int64_t) n * g.index_heads, st);
            round_bf16(ik, (int64_t) n * g.index_dim, st);
        }
    } else {
        const uint16_t* wq = b.attn_in.all.bf16;
        const uint16_t* wk = wq + (size_t) QD * H;
        const uint16_t* wv = wk + (size_t) g.attn_dim * H;
        const uint16_t* wiw = wv + (size_t) g.attn_dim * H;
        const uint16_t* wik = wiw + (size_t) g.index_heads * H;
        if (n <= kMaxWindow) {
            K::bf16_gemv_fp32_mmvf_multi(in, H, wq, q, QD, H, QD, n, st);
            K::bf16_gemv_fp32_mmvf_pair(in, H, wk, k, g.attn_dim, g.attn_dim, wv, v, g.attn_dim, g.attn_dim, H, n, st);
            K::bf16_gemv_fp32_mmvf_pair(in, H, wiw, iw, g.index_heads, g.index_heads, wik, ik, g.index_dim, g.index_dim, H, n, st);
            round_bf16(q, (int64_t) n * QD, st);
            round_bf16(k, (int64_t) n * g.attn_dim, st);
            round_bf16(v, (int64_t) n * g.attn_dim, st);
            round_bf16(iw, (int64_t) n * g.index_heads, st);
            round_bf16(ik, (int64_t) n * g.index_dim, st);
        } else {
            bf16_linear(in, wq, q, n, H, QD, true, st);
            bf16_linear(in, wk, k, n, H, g.attn_dim, true, st);
            bf16_linear(in, wv, v, n, H, g.attn_dim, true, st);
            bf16_linear(in, wiw, iw, n, H, g.index_heads, true, st);
            bf16_linear(in, wik, ik, n, H, g.index_dim, true, st);
        }
    }
    layernorm_rows(in, b.iq_ln_w, b.iq_ln_b, n, H, ixd.eps, xln, st);
    round_bf16(xln, (int64_t) n * H, st);
    linear_mat(xln, b.iq_b, iq, n, true);
    index_q_prep(ixd, iq, iw_p, q8, wq8, n, st);
}

void Engine::Impl::attn_mixer_pos(BlockW& b, int n, int64_t pos) {
    const int QD = g.attn_heads * g.attn_dim, IQ = g.index_heads * g.index_dim;
    float *q_p = q, *k_p = k, *v_p = v, *ik_p = ik;
    if (n == 1) {
        q_p = attn_fuse;
        k_p = attn_fuse + QD;
        v_p = k_p + g.attn_dim;
        ik_p = v_p + g.attn_dim + g.index_heads;
    }
    if (opt.kv_int8) kv_store_int8(k_p, v_p, b.kq, b.ksc, b.vq, b.vsc, (int) pos, n, g.attn_dim, st);
    else kv_store(k_p, v_p, b.kc, b.vc, (int) pos, n, g.attn_dim, st);
    index_k_write(ixd, ik_p, b.ik_ln_w, b.ik_ln_b, b.kcodes, b.kscale, (int) pos, n, st);
    for (int t0 = 0; t0 < n; t0 += idx_rows) {
        const int nt = std::min(idx_rows, n - t0);
        index_topk(ixd, q8 + (size_t) t0 * IQ, wq8 + (size_t) t0 * g.index_heads, b.kcodes, b.kscale, (int) pos + t0, nt, idx_ws,
                   opt.max_ctx, idx + (size_t) t0 * g.index_topk, st);
    }
    for (int t0 = 0; t0 < n; t0 += kAttnChunk) {
        const int nt = std::min(kAttnChunk, n - t0);
        if (opt.kv_int8)
            sparse_mqa_int8(ad, q_p + (size_t) t0 * QD, b.kq, b.ksc, b.vq, b.vsc, idx + (size_t) t0 * g.index_topk,
                            g.index_topk, att + (size_t) t0 * QD, nt, attn_ws, st);
        else
            sparse_mqa(ad, q_p + (size_t) t0 * QD, b.kc, b.vc, idx + (size_t) t0 * g.index_topk, g.index_topk,
                       att + (size_t) t0 * QD, nt, attn_ws, st);
    }
}

void Engine::Impl::attn_mixer_post(BlockW& b, int n) {
    linear_mat(att, b.ao, upd, n, true);
}

void Engine::Impl::attn_mixer(BlockW& b, const float* in, int n, int64_t pos) {
    attn_mixer_pre(b, in, n);
    attn_mixer_pos(b, n, pos);
    attn_mixer_post(b, n);
}

void Engine::Impl::dense_ffn(BlockW& b, const float* in, int n) {
    if (b.w1.is_q8 && n <= kMaxWindow) {
        q8_quantize_sm86(in, x_q8_1, b.w1.cols, n, st);
        q8_gemv_sm86(b.w1.q8_planes, x_q8_1, h, b.w1.cols, b.w1.rows, n, Q8Epilogue::ClampedRelu2, g.clamp, st);
    } else {
        linear_mat(in, b.w1, h, n, true);
        clamped_relu2(h, h, (int64_t) n * g.dense_ffn, g.clamp, false, st);
    }
    linear_mat(h, b.w2, upd, n, true);
}

void Engine::Impl::save_profile() {
    if (!heat || opt.profile_save.empty()) return;
    const size_t n = (size_t) n_eblocks * kExperts;
    std::vector<uint32_t> counts(n);
    if (cudaStreamSynchronize(st) != cudaSuccess ||
        cudaMemcpy(counts.data(), heat, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        log::warn("mistral5", "the expert profile was not saved: the counts could not be read");
        return;
    }
    std::vector<double> h_cnt(counts.begin(), counts.end());
    std::string err;
    const auto ranked = core::rank_learned_profile(n_eblocks, kExperts, resident, h_cnt, prior);
    if (core::write_expert_profile(opt.profile_save, n_eblocks, kExperts, ranked, err))
        log::info("mistral5", "expert profile saved to %s", opt.profile_save.c_str());
    else
        log::warn("mistral5", "the expert profile was not saved: %s", err.c_str());
}

bool Engine::Impl::copy_host_block(const core::FileRange& erange, int e, size_t bytes, std::string& err) {
    host_experts[(size_t) e].resize(bytes);
    host_blk[(size_t) e] = host_experts[(size_t) e].data();
    return core::read_range_at(erange, (uint64_t) e * bytes, host_experts[(size_t) e].data(), bytes, err);
}

// The RAM copy takes the blocks with the fewest VRAM experts first, as many as the RAM budget holds beside a margin
// for the rest of the load; the other blocks are read through a view the RAM guard may give back.
bool Engine::Impl::place_host_experts(const core::FileRange& erange, size_t bytes, std::string& err) {
    constexpr uint64_t kLoadMargin = 1ull << 30;
    bool known = false;
    const uint64_t budget = platform::ram_budget(&known, false);
    const uint64_t room = !known ? UINT64_MAX : budget > kLoadMargin ? budget - kLoadMargin : 0;
    std::vector<int> by_res((size_t) n_eblocks);
    std::iota(by_res.begin(), by_res.end(), 0);
    std::stable_sort(by_res.begin(), by_res.end(),
                     [&](int a, int b) { return block_res_cnt[(size_t) a] < block_res_cnt[(size_t) b]; });
    const int n_copy = (int) std::min<uint64_t>((uint64_t) n_eblocks, room / bytes);
    for (int i = 0; i < n_copy; ++i)
        if (!copy_host_block(erange, by_res[(size_t) i], bytes, err)) return false;
    if (n_copy < n_eblocks) {
        std::string merr;
        auto view = platform::MappedFile::open_ro(erange.path, &merr, {erange.offset, (uint64_t) n_eblocks * bytes});
        if (!view) {
            err = "mistral5: cannot map the experts: " + merr;
            return false;
        }
        experts_view = std::move(*view);
        for (int i = n_copy; i < n_eblocks; ++i) {
            const int e = by_res[(size_t) i];
            host_blk[(size_t) e] = experts_view.data() + (size_t) e * bytes;
        }
        platform::ram_guard_reclaim_view(experts_view.data(), experts_view.size());
        view_watched = true;
    }
    log::info("mistral5", "resident experts: %d of %d blocks in RAM (%.2f GiB), %d mapped", n_copy, n_eblocks,
              (double) n_copy * bytes / (1 << 30), n_eblocks - n_copy);
    return true;
}

void Engine::Impl::adapt_vram_slots(bool warmup) {
    if (!adapt_on || n_slots <= 0) return;
    const float decay = opt.adapt_decay >= 0.f ? opt.adapt_decay : kAdaptDecay;
    for (float& hv : ema_heat) hv *= decay;

    const int min_per_block = std::min(64, n_slots / std::max(1, n_eblocks));
    const size_t total_exp = (size_t) n_eblocks * kExperts;
    std::vector<std::pair<float, int>> hots, colds;
    hots.reserve(256);
    colds.reserve((size_t) n_slots);
    for (size_t id = 0; id < total_exp; ++id) {
        const float h_val = ema_heat[id];
        if (resident[id]) colds.push_back({h_val, (int) id});
        else if (h_val > 0.75f) hots.push_back({h_val, (int) id});
    }
    if (hots.empty() || colds.empty()) return;

    const int cap = std::min(warmup ? kAdaptWarmupSwaps : kAdaptSteadySwaps, kBounceBlobs);
    const int k_hot = std::min<int>((int) hots.size(), cap * 2);
    const int k_cold = std::min<int>((int) colds.size(), cap * 4);
    std::partial_sort(hots.begin(), hots.begin() + k_hot, hots.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::partial_sort(colds.begin(), colds.begin() + k_cold, colds.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

    struct Swap {
        int hot_id;
        int cold_id;
        int cold_slot;
    };
    std::vector<Swap> swaps;
    swaps.reserve((size_t) cap);
    std::vector<int> sim_cnt = block_res_cnt;
    std::vector<uint8_t> cold_used((size_t) k_cold, 0);
    int c_hint = 0;
    for (int hi = 0; hi < k_hot && (int) swaps.size() < cap; ++hi) {
        const float hv = hots[hi].first;
        const int hid = hots[hi].second;
        const int hl = hid / kExperts;
        int picked = -1;
        for (int ci = c_hint; ci < k_cold; ++ci) {
            if (cold_used[ci]) continue;
            const float cold_v = colds[ci].first;
            if (hv <= cold_v * 1.35f + 0.75f) break;
            const int cid = colds[ci].second;
            const int cl = cid / kExperts;
            if (cl == hl || sim_cnt[cl] > min_per_block) {
                picked = ci;
                break;
            }
        }
        if (picked < 0) continue;
        cold_used[picked] = 1;
        while (c_hint < k_cold && cold_used[c_hint]) ++c_hint;
        const int cid = colds[picked].second;
        const int cl = cid / kExperts;
        if (cl != hl) {
            --sim_cnt[cl];
            ++sim_cnt[hl];
        }
        swaps.push_back({hid, cid, slot_of_exp[(size_t) cid]});
    }
    if (swaps.empty()) return;

    // Ensure any previous async adapt batch has finished reading dma_bounce_h before refilling it.
    if (adapt_inflight) {
        CKT(cudaEventSynchronize(adapt_done_ev));
        adapt_inflight = false;
    }
    // Copy promoted blobs into pinned bounce buffer in parallel across the CPU pool while GPU executes dg.end.
    const int n_swaps = (int) swaps.size();
    uint8_t* dsts[kBounceBlobs];
    const uint8_t* srcs[kBounceBlobs];
    for (int j = 0; j < n_swaps; ++j) {
        const Swap& sw = swaps[j];
        dsts[j] = dma_bounce_h + (size_t) j * blob;
        srcs[j] = host_blk[sw.hot_id / kExperts] + (size_t) (sw.hot_id % kExperts) * blob;
    }
    cpu_pool->copy_blobs(dsts, srcs, n_swaps, blob);

    // Overlap H2D transfers on copy_st with dg.end (trailing dense blocks + LM head) + sample_tokens on st.
    CKT(cudaStreamWaitEvent(copy_st, moe_done_ev, 0));
    for (int j = 0; j < n_swaps; ++j) {
        const Swap& sw = swaps[j];
        const int old_id = sw.cold_id;
        const int old_l = old_id / kExperts;
        const int hot_l = sw.hot_id / kExperts;
        resident[(size_t) old_id] = 0;
        slot_of_exp[(size_t) old_id] = -1;
        tab_host[(size_t) old_id] = nullptr;
        --block_res_cnt[(size_t) old_l];

        uint8_t* dst = (uint8_t*) slots + (size_t) sw.cold_slot * blob;
        CKT(cudaMemcpyAsync(dst, dsts[j], blob, cudaMemcpyHostToDevice, copy_st));
        resident[(size_t) sw.hot_id] = 1;
        slot_of_exp[(size_t) sw.hot_id] = sw.cold_slot;
        exp_in_slot[sw.cold_slot] = sw.hot_id;
        tab_host[(size_t) sw.hot_id] = dst;
        ++block_res_cnt[(size_t) hot_l];
    }
    std::memcpy(tab_host_pin, tab_host.data(), total_exp * sizeof(void*));
    CKT(cudaMemcpyAsync((void*) dev_tabs, tab_host_pin, total_exp * sizeof(void*), cudaMemcpyHostToDevice, copy_st));
    CKT(cudaEventRecord(adapt_done_ev, copy_st));
    (void) cudaStreamQuery(copy_st);
    adapt_inflight = true;
}

void Engine::Impl::moe_ffn(BlockW& b, const float* in, const float* shortcut, int n) {
    const int H = g.hidden;
    const int np = n * g.top_k;
    const size_t row = (size_t) b.expert_block * kExperts;

    // 1. Router + down_proj on `st`, overlapped with async D2H of ids/rw/lat on `ids_st`, while `st` immediately runs shared_expert.
    K::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = H;
    ra.k = g.top_k;
    ra.weight_scale = g.routed_scale;
    ra.gate = K::RouterGate::Sigmoid;
    if (b.gate_bf) K::router_bf16(shortcut, b.gate_bf, b.bias, n, ra, rlog, ids, rw, st);
    else K::router(shortcut, b.gate_f, b.bias, n, ra, rlog, ids, rw, st);
    if (heat) count_experts(ids, np, heat + row, st);
    CKT(cudaEventRecord(ids_ev, st));

    // down_proj runs next so `lat` can start D2H before shared_expert runs!
    linear_mat(shortcut, b.down, lat, n, true);
    CKT(cudaEventRecord(lat_ev, st));

    // D2H of ids, rw, lat on dedicated ids_st (never stalls st!).
    CKT(cudaStreamWaitEvent(ids_st, ids_ev, 0));
    CKT(cudaMemcpyAsync(ids_h, ids, (size_t) np * sizeof(int32_t), cudaMemcpyDeviceToHost, ids_st));
    CKT(cudaMemcpyAsync(rw_h, rw, (size_t) np * sizeof(float), cudaMemcpyDeviceToHost, ids_st));
    CKT(cudaStreamWaitEvent(ids_st, lat_ev, 0));
    CKT(cudaMemcpyAsync(lat_h, lat, (size_t) n * g.latent * sizeof(float), cudaMemcpyDeviceToHost, ids_st));
    CKT(cudaEventRecord(lat_done, ids_st));

    // Shared expert runs on GPU while ids/rw/lat are flying to host!
    moe_shared(b, in, n);

    // Wait ONLY for ids + rw + lat to arrive on host (shared_expert keeps GPU busy meanwhile).
    CKT(cudaEventSynchronize(lat_done));

    // Group pairs by expert on host (faster than GPU plan_kernel and gives exact split between VRAM, CPU, and DMA).
    int head_e[kExperts];
    std::fill(head_e, head_e + kExperts, -1);
    int next_p[kChunk * 10];
    int cnt_e[kExperts] = {};
    for (int p = np - 1; p >= 0; --p) {
        const int e = ids_h[p];
        next_p[p] = head_e[e];
        head_e[e] = p;
        ++cnt_e[e];
    }
    if (n <= kMaxWindow && adapt_on) {
        for (int p = 0; p < np; ++p) ema_heat[row + ids_h[p]] += 1.0f;
    }

    // Build VRAM-resident groups, CPU jobs, and (for prefill high-multiplicity misses) GPU-DMA batches.
    int n_vram_groups = 0;
    cpu_jobs.clear();
    struct DmaBatch {
        int first_g, end_g;
        std::vector<int> experts;
    };
    std::vector<DmaBatch> dma_batches;
    const bool allow_dma = n > kMaxWindow;
    const int dma_thresh = 4;  // on prefill, experts with >=4 tokens use GPU tensor-core DMA; <=3 run on CPU in parallel

    // First pass: collect VRAM-resident groups into gpu_groups_h[0..n_vram_groups-1], CPU jobs into cpu_jobs,
    // and defer DMA groups right after VRAM groups in gpu_groups_h.
    std::vector<int> dma_exps;
    for (int e = 0; e < kExperts; ++e) {
        if (cnt_e[e] == 0) continue;
        if (resident[row + e]) {
            int p = head_e[e];
            while (p >= 0) {
                ExpertGroup& gr = gpu_groups_h[n_vram_groups++];
                gr.expert = e;
                gr.n = 0;
                while (p >= 0 && gr.n < kExpertGroupRows) {
                    gr.pair[gr.n++] = p;
                    gpu_mask_h[p] = 1;
                    p = next_p[p];
                }
            }
        } else if (allow_dma && cnt_e[e] >= dma_thresh) {
            dma_exps.push_back(e);
        } else {
            const uint8_t* hblob = host_blk[b.expert_block] + (size_t) e * blob;
            int p = head_e[e];
            while (p >= 0) {
                CpuExpertJob job;
                job.blob = hblob;
                job.n = 0;
                while (p >= 0 && job.n < kExpertGroupRows) {
                    job.tok[job.n] = p / g.top_k;
                    job.weight[job.n] = rw_h[p];
                    gpu_mask_h[p] = 0;
                    ++job.n;
                    p = next_p[p];
                }
                cpu_jobs.push_back(job);
            }
        }
    }

    // Append DMA groups after VRAM groups (prefill only).
    int n_total_gpu_groups = n_vram_groups;
    if (!dma_exps.empty()) {
        std::memcpy(stage_tab_h, tab_host.data() + row, kExperts * sizeof(void*));
        dma_batches.push_back({n_total_gpu_groups, n_total_gpu_groups, {}});
        for (int e : dma_exps) {
            if ((int) dma_batches.back().experts.size() == kStageHalf) {
                dma_batches.push_back({n_total_gpu_groups, n_total_gpu_groups, {}});
            }
            const int half = (int) (dma_batches.size() - 1) & 1;
            const int slot_in_half = (int) dma_batches.back().experts.size();
            stage_tab_h[e] = staging + (size_t) (half * kStageHalf + slot_in_half) * blob;
            dma_batches.back().experts.push_back(e);
            int p = head_e[e];
            while (p >= 0) {
                ExpertGroup& gr = gpu_groups_h[n_total_gpu_groups++];
                gr.expert = e;
                gr.n = 0;
                while (p >= 0 && gr.n < kExpertGroupRows) {
                    gr.pair[gr.n++] = p;
                    gpu_mask_h[p] = 1;
                    p = next_p[p];
                }
            }
            dma_batches.back().end_g = n_total_gpu_groups;
        }
    }

    // Launch CPU AVX2 expert pool IMMEDIATELY so it overlaps with GPU VRAM experts + DMA!
    const bool has_cpu = !cpu_jobs.empty();
    if (has_cpu) {
        cpu_pool->start(ed, cpu_jobs.data(), (int) cpu_jobs.size(), lat_h, n, cpu_out_h);
    }

    // Launch GPU VRAM-resident experts (and prefill DMA batches if any).
    if (n_total_gpu_groups > 0) {
        CKT(cudaMemcpyAsync(groups, gpu_groups_h, (size_t) n_total_gpu_groups * sizeof(ExpertGroup), cudaMemcpyHostToDevice, st));
    }
    if (n_vram_groups > 0) {
        if (adapt_inflight) {
            CKT(cudaStreamWaitEvent(st, adapt_done_ev, 0));
            adapt_inflight = false;
        }
        experts_groups(ed, dev_tabs + row, groups, nullptr, lat, rw, n, h_ws, y_ws, 0, n_vram_groups, st);
        // Flush WDDM command queue so GPU experts execute in parallel with CPU workers.
        (void) cudaStreamQuery(st);
    }
    if (!dma_batches.empty()) {
        if (adapt_inflight) {
            CKT(cudaEventSynchronize(adapt_done_ev));
            adapt_inflight = false;
        }
        // Prefill double-buffered DMA batches using stage_tab[0] (synced before reuse via used[half]).
        CKT(cudaStreamWaitEvent(copy_st, used[0], 0));
        CKT(cudaStreamWaitEvent(copy_st, used[1], 0));
        CKT(cudaMemcpyAsync((void*) stage_tab[0], stage_tab_h, kExperts * sizeof(void*), cudaMemcpyHostToDevice, copy_st));
        auto enqueue_dma = [&](size_t bi) {
            const int half = (int) bi & 1;
            CKT(cudaEventSynchronize(used[half]));
            uint8_t* bounce = dma_bounce_h + (size_t) half * kStageHalf * blob;
            const auto& exps = dma_batches[bi].experts;
            for (size_t i = 0; i < exps.size(); ++i) {
                const int e = exps[i];
                const uint8_t* src_h = host_blk[b.expert_block] + (size_t) e * blob;
                std::memcpy(bounce + i * blob, src_h, blob);
                CKT(cudaMemcpyAsync((void*) stage_tab_h[e], bounce + i * blob, blob, cudaMemcpyHostToDevice, copy_st));
            }
            CKT(cudaEventRecord(ready[half], copy_st));
        };
        // Kick batch 0 while VRAM experts are running on `st`!
        enqueue_dma(0);
        for (size_t bi = 0; bi < dma_batches.size(); ++bi) {
            const int half = (int) bi & 1;
            CKT(cudaStreamWaitEvent(st, ready[half], 0));
            experts_groups(ed, stage_tab[0], groups, nullptr, lat, rw, n, h_ws, y_ws, dma_batches[bi].first_g,
                           dma_batches[bi].end_g, st);
            CKT(cudaEventRecord(used[half], st));
            if (bi + 1 < dma_batches.size()) enqueue_dma(bi + 1);
        }
    }

    // Finish CPU experts, copy small [n][768] partial sum H2D, and fuse GPU+CPU combine.
    if (has_cpu) {
        cpu_pool->wait();
        CKT(cudaMemcpyAsync(cpu_out_d, cpu_out_h, (size_t) n * g.latent * sizeof(float), cudaMemcpyHostToDevice, st));
    }
    if (n_total_gpu_groups > 0) {
        CKT(cudaMemcpyAsync(gpu_mask_d, gpu_mask_h, (size_t) np * sizeof(uint8_t), cudaMemcpyHostToDevice, st));
        experts_combine_hybrid(ed, y_ws, gpu_mask_d, has_cpu ? cpu_out_d : nullptr, lat2, n, st);
    } else {
        // Every picked expert ran on CPU: just round cpu_out_d -> lat2!
        CKT(cudaMemcpyAsync(lat2, cpu_out_d, (size_t) n * g.latent * sizeof(float), cudaMemcpyDeviceToDevice, st));
        round_bf16(lat2, (int64_t) n * g.latent, st);
    }

    if (b.up.is_q8 && n <= kMaxWindow) {
        rms_norm_q8_sm86(lat2, b.routed_norm, x_q8_1, g.latent, n, wd.eps, true, st);
        q8_gemv_sm86(b.up.q8_planes, x_q8_1, routed, g.latent, g.hidden, n, Q8Epilogue::Bf16, g.clamp, st);
    } else {
        K::rms_norm_rows(lat2, b.routed_norm, n, g.latent, wd.eps, lat, st);
        round_bf16(lat, (int64_t) n * g.latent, st);
        linear_mat(lat, b.up, routed, n, true);
    }
}

void Engine::Impl::moe_router_down_d2h(BlockW& b, const float* shortcut, int n) {
    const int H = g.hidden;
    const int np = n * g.top_k;
    const int eb = b.expert_block;
    const size_t row = (size_t) eb * kExperts;
    K::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = H;
    ra.k = g.top_k;
    ra.weight_scale = g.routed_scale;
    ra.gate = K::RouterGate::Sigmoid;
    if (b.gate_bf) K::router_bf16(shortcut, b.gate_bf, b.bias, n, ra, rlog, ids, rw, st);
    else K::router(shortcut, b.gate_f, b.bias, n, ra, rlog, ids, rw, st);
    if (heat) count_experts(ids, np, heat + row, st);
    linear_mat(shortcut, b.down, lat, n, true);
    MappedD2hSlot& d2h_d = mapped_d2h_d[eb];
    moe_d2h_signal(ids, rw, lat, np, n * g.latent, d2h_d.ids, d2h_d.rw, d2h_d.lat, &d2h_d.flag, d_moe_seq + eb, st);
}

void Engine::Impl::moe_shared(BlockW& b, const float* in, int n) {
    if (b.sw1.is_q8 && n <= kMaxWindow) {
        q8_quantize_sm86(in, x_q8_1, b.sw1.cols, n, st);
        q8_gemv_sm86(b.sw1.q8_planes, x_q8_1, sh, b.sw1.cols, b.sw1.rows, n, Q8Epilogue::ClampedRelu2, g.clamp, st);
    } else {
        linear_mat(in, b.sw1, sh, n, true);
        clamped_relu2(sh, sh, (int64_t) n * g.shared_ffn, g.clamp, false, st);
    }
    linear_mat(sh, b.sw2, upd, n, true);
}

void Engine::Impl::moe_exec_decode_graph(BlockW& b, int n, cudaGraphExec_t shared_graph, bool count_prof) {
    using clk = std::chrono::steady_clock;
    const bool do_prof = prof_on && count_prof;
    const auto t0 = do_prof ? clk::now() : clk::time_point{};
    const int np = n * g.top_k;
    const int eb = b.expert_block;
    const size_t row = (size_t) eb * kExperts;
    MappedD2hSlot& d2h = mapped_d2h_h[eb];
    MappedH2dSlot& h2d_h = mapped_h2d_h[eb];
    MappedH2dSlot& h2d_d = mapped_h2d_d[eb];

    CKT(cudaGraphLaunch(shared_graph, st));
    (void) cudaStreamQuery(st);
    const uint32_t want = ++h_moe_seq[eb];
    std::atomic_ref<uint32_t> flag_ref(d2h.flag);
    while (flag_ref.load(std::memory_order_acquire) < want) cpu_pause_hint();
    const auto t1 = do_prof ? clk::now() : clk::time_point{};

    // O(np) grouping of the <= kMaxWindow * top_k routed picks (avoids clearing/scanning 512 buckets per layer).
    int uniq_e[kMaxWindow * 10];
    int uniq_cnt[kMaxWindow * 10];
    int uniq_pairs[kMaxWindow * 10][kExpertGroupRows];
    int n_uniq = 0;
    for (int p = 0; p < np; ++p) {
        const int e = d2h.ids[p];
        if (adapt_on) ema_heat[row + e] += 1.0f;
        int u = -1;
        for (int ki = 0; ki < n_uniq; ++ki) {
            if (uniq_e[ki] == e && uniq_cnt[ki] < kExpertGroupRows) {
                u = ki;
                break;
            }
        }
        if (u < 0) {
            u = n_uniq++;
            uniq_e[u] = e;
            uniq_cnt[u] = 0;
        }
        uniq_pairs[u][uniq_cnt[u]++] = p;
    }

    int n_vram_groups = 0;
    cpu_jobs.clear();
    for (int u = 0; u < n_uniq; ++u) {
        const int e = uniq_e[u];
        const int cnt = uniq_cnt[u];
        if (resident[row + e]) {
            ExpertGroup& gr = h2d_h.groups[n_vram_groups++];
            gr.expert = e;
            gr.n = cnt;
            for (int ki = 0; ki < cnt; ++ki) {
                const int p = uniq_pairs[u][ki];
                gr.pair[ki] = p;
                h2d_h.gpu_mask[p] = 1;
            }
        } else {
            CpuExpertJob job;
            job.blob = host_blk[eb] + (size_t) e * blob;
            job.n = cnt;
            for (int ki = 0; ki < cnt; ++ki) {
                const int p = uniq_pairs[u][ki];
                job.tok[ki] = p / g.top_k;
                job.weight[ki] = d2h.rw[p];
                h2d_h.gpu_mask[p] = 0;
            }
            cpu_jobs.push_back(job);
        }
    }

    const bool has_cpu = !cpu_jobs.empty();
    if (has_cpu) {
        cpu_pool->start(ed, cpu_jobs.data(), (int) cpu_jobs.size(), d2h.lat, n, h2d_h.cpu_out);
    }
    if (n_vram_groups > 0) {
        if (adapt_inflight) {
            CKT(cudaStreamWaitEvent(st, adapt_done_ev, 0));
            adapt_inflight = false;
        }
        std::atomic_thread_fence(std::memory_order_release);
        experts_groups(ed, dev_tabs + row, h2d_d.groups, nullptr, lat, rw, n, h_ws, y_ws, 0, n_vram_groups, st);
        (void) cudaStreamQuery(st);
    }
    const auto t2 = do_prof ? clk::now() : clk::time_point{};

    const size_t out_bytes = (size_t) n * g.latent * sizeof(float);
    if (has_cpu) {
        cpu_pool->wait();
    } else {
        std::memset(h2d_h.cpu_out, 0, out_bytes);
    }
    std::atomic_thread_fence(std::memory_order_release);
    const auto t3 = do_prof ? clk::now() : clk::time_point{};
    if (do_prof) {
        prof_lat_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        prof_cpu_start_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        prof_cpu_wait_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        prof_cpu_jobs += (int64_t) cpu_jobs.size();
        prof_vram_groups += n_vram_groups;
    }
}

void Engine::Impl::moe_tail_wr(BlockW& b, int n, const WideRead& next, const WideRead* next2) {
    const int eb = b.expert_block;
    experts_combine_hybrid(ed, y_ws, mapped_h2d_d[eb].gpu_mask, mapped_h2d_d[eb].cpu_out, lat2, n, st);
    if (b.up.is_q8 && n <= kMaxWindow) {
        rms_norm_q8_sm86(lat2, b.routed_norm, x_q8_1, g.latent, n, wd.eps, true, st);
        q8_gemv_sm86(b.up.q8_planes, x_q8_1, routed, g.latent, g.hidden, n, Q8Epilogue::Bf16, g.clamp, st);
    } else {
        K::rms_norm_rows(lat2, b.routed_norm, n, g.latent, wd.eps, lat, st);
        round_bf16(lat, (int64_t) n * g.latent, st);
        linear_mat(lat, b.up, routed, n, true);
    }
    const WideWrite wf{upd, routed, b.ffn.write, b.ffn.keep};
    wide_write_read(wd, n, S, &wf, next, next2, st);
}

void Engine::Impl::build_decode_graphs(int n, bool record) {
    DecodeGraphs& dg = dec_graphs[n - 1][record ? 1 : 0];
    if (dg.built) return;
    CKT(cudaStreamSynchronize(st));
    const size_t NB = B.size();
    dg.pre.assign(NB, nullptr);
    dg.post.assign(NB, nullptr);
    dg.shared.assign(NB, nullptr);

    auto attn_read = [&](size_t i) { return WideRead{B[i].attn.read, B[i].attn.norm, xn}; };
    const WideRead final_read{readout, out_norm, xo};
    const WideRead final_raw{readout, nullptr, extra};
    auto is_dyn = [&](size_t i) { return B[i].plan.mixer == Mixer::Attention || B[i].plan.ffn == Ffn::Moe; };

    size_t first_dyn = 0;
    while (first_dyn < NB && !is_dyn(first_dyn)) ++first_dyn;
    dg.first_dyn = (int) first_dyn;

    // Emit any plain (non-Attention, non-MoE) blocks [from, to) inside the currently capturing stream.
    auto emit_plain_range = [&](size_t from, size_t to) {
        for (size_t j = from; j < to; ++j) {
            BlockW& bj = B[j];
            gdp_mixer(bj, xn, n, record);
            const WideWrite wa{upd, nullptr, bj.attn.write, bj.attn.keep};
            const bool is_last = (j + 1 == NB);
            const WideRead nxt = !is_last ? attn_read(j + 1) : final_read;
            const WideRead* nxt2 = (is_last && mtp_on) ? &final_raw : nullptr;
            if (bj.plan.ffn == Ffn::None) {
                wide_write_read(wd, n, S, &wa, nxt, nxt2, st);
            } else {
                const WideRead r1{bj.ffn.read, bj.ffn.norm, xf};
                wide_write_read(wd, n, S, &wa, r1, nullptr, st);
                dense_ffn(bj, xf, n);
                const WideWrite wf{upd, nullptr, bj.ffn.write, bj.ffn.keep};
                wide_write_read(wd, n, S, &wf, nxt, nxt2, st);
            }
        }
    };

    dg.start = capture_exec([&] {
        wide_broadcast(embd_out_d, S, n, wd, st);
        wide_write_read(wd, n, S, nullptr, attn_read(0), nullptr, st);
        emit_plain_range(0, first_dyn);
    });

    bool has_prev_moe = false;
    size_t prev_moe_i = 0;
    size_t pending_plain_from = first_dyn;

    auto emit_pending_before = [&](size_t target_i) {
        if (has_prev_moe) {
            const size_t read_target = (pending_plain_from < target_i) ? pending_plain_from : target_i;
            moe_tail_wr(B[prev_moe_i], n, attn_read(read_target), nullptr);
            has_prev_moe = false;
        }
        if (pending_plain_from < target_i) {
            emit_plain_range(pending_plain_from, target_i);
        }
    };

    for (size_t i = first_dyn; i < NB; ++i) {
        if (!is_dyn(i)) continue;
        BlockW& b = B[i];
        if (b.plan.mixer == Mixer::Attention) {
            dg.pre[i] = capture_exec([&] {
                emit_pending_before(i);
                attn_mixer_pre(b, xn, n);
            });
            dg.post[i] = capture_exec([&] {
                attn_mixer_post(b, n);
                const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
                if (b.plan.ffn == Ffn::Moe) {
                    const WideRead r1{b.ffn.read, b.ffn.norm, xf};
                    const WideRead r2{b.shortcut.read, b.shortcut.norm, xs};
                    wide_write_read(wd, n, S, &wa, r1, &r2, st);
                    moe_router_down_d2h(b, xs, n);
                } else {
                    const bool is_last = (i + 1 == NB);
                    const WideRead nxt = !is_last ? attn_read(i + 1) : final_read;
                    const WideRead* nxt2 = (is_last && mtp_on) ? &final_raw : nullptr;
                    wide_write_read(wd, n, S, &wa, nxt, nxt2, st);
                }
            });
            if (b.plan.ffn == Ffn::Moe) {
                dg.shared[i] = capture_exec([&] { moe_shared(b, xf, n); });
                has_prev_moe = true;
                prev_moe_i = i;
            }
            pending_plain_from = i + 1;
        } else {
            // GDP + MoE
            dg.pre[i] = capture_exec([&] {
                emit_pending_before(i);
                gdp_mixer(b, xn, n, record);
                const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
                const WideRead r1{b.ffn.read, b.ffn.norm, xf};
                const WideRead r2{b.shortcut.read, b.shortcut.norm, xs};
                wide_write_read(wd, n, S, &wa, r1, &r2, st);
                moe_router_down_d2h(b, xs, n);
            });
            dg.shared[i] = capture_exec([&] { moe_shared(b, xf, n); });
            has_prev_moe = true;
            prev_moe_i = i;
            pending_plain_from = i + 1;
        }
    }

    dg.end = capture_exec([&] {
        if (has_prev_moe) {
            if (pending_plain_from < NB) {
                moe_tail_wr(B[prev_moe_i], n, attn_read(pending_plain_from), nullptr);
            } else {
                moe_tail_wr(B[prev_moe_i], n, final_read, mtp_on ? &final_raw : nullptr);
            }
            has_prev_moe = false;
        }
        if (pending_plain_from < NB) {
            emit_plain_range(pending_plain_from, NB);
        }
        head_rows(xo, n, logit);
    });
    dg.built = true;
}

void Engine::Impl::head_rows(const float* rows, int n, float* dst) {
    linear_mat(rows, head, dst, n, false);
}

bool Engine::Impl::run(const int32_t* tokens, int n, int64_t pos, bool record, int logit_rows, std::string& err) {
    if (n < 1 || n > kChunk || pos + n > opt.max_ctx) {
        err = "mistral5: " + std::to_string(n) + " rows at " + std::to_string(pos) + " do not fit the context";
        return false;
    }
    using clk = std::chrono::steady_clock;
    const bool prof_this = prof_on && n <= kMaxWindow;
    const auto tr0 = prof_this ? clk::now() : clk::time_point{};
    auto tr_tail = tr0;
    const bool use_graph = (n <= kMaxWindow && logit_rows == n);
    bool did_adapt = false;
    bool adapt_warmup = false;
    if (n <= kMaxWindow && adapt_on) {
        ++decode_steps;
        adapt_warmup = decode_steps <= kAdaptWarmupSteps;
        const int steady = opt.adapt_every > 0 ? opt.adapt_every : kAdaptSteadyEvery;
        const int every = adapt_warmup ? std::min(kAdaptWarmupEvery, steady) : steady;
        did_adapt = (decode_steps % every) == 0;
    }
    try {
        gather_embed(tokens, n, /*to_dev=*/!use_graph);
        if (use_graph) {
            DecodeGraphs& dg = dec_graphs[n - 1][record ? 1 : 0];
            if (!dg.built) build_decode_graphs(n, record);
            CKT(cudaGraphLaunch(dg.start, st));
            const size_t NB = B.size();
            for (size_t i = (size_t) dg.first_dyn; i < NB; ++i) {
                if (!dg.pre[i]) continue;
                BlockW& b = B[i];
                CKT(cudaGraphLaunch(dg.pre[i], st));
                if (b.plan.mixer == Mixer::Attention) {
                    attn_mixer_pos(b, n, pos);
                    CKT(cudaGraphLaunch(dg.post[i], st));
                }
                if (b.plan.ffn == Ffn::Moe) {
                    moe_exec_decode_graph(b, n, dg.shared[i]);
                }
            }
            if (did_adapt) CKT(cudaEventRecord(moe_done_ev, st));
            if (prof_this) tr_tail = clk::now();
            CKT(cudaGraphLaunch(dg.end, st));
            if (did_adapt) {
                (void) cudaStreamQuery(st);
                adapt_vram_slots(adapt_warmup);
            }
        } else {
            wide_broadcast(x, S, n, wd, st);
            const size_t NB = B.size();
            auto attn_read = [&](size_t i) { return WideRead{B[i].attn.read, B[i].attn.norm, xn}; };
            const WideRead final_read{readout, out_norm, xo};
            const WideRead final_raw{readout, nullptr, extra};
            wide_write_read(wd, n, S, nullptr, attn_read(0), nullptr, st);
            for (size_t i = 0; i < NB; ++i) {
                BlockW& b = B[i];
                if (b.plan.mixer == Mixer::Gdp) gdp_mixer(b, xn, n, record);
                else attn_mixer(b, xn, n, pos);
                const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
                const bool is_last = (i + 1 == NB);
                const WideRead next = !is_last ? attn_read(i + 1) : final_read;
                const WideRead* next2 = (is_last && mtp_on) ? &final_raw : nullptr;
                if (b.plan.ffn == Ffn::None) {
                    wide_write_read(wd, n, S, &wa, next, next2, st);
                    continue;
                }
                const WideRead r1{b.ffn.read, b.ffn.norm, xf};
                const WideRead r2{b.shortcut.read, b.shortcut.norm, xs};
                wide_write_read(wd, n, S, &wa, r1, b.plan.ffn == Ffn::Moe ? &r2 : nullptr, st);
                if (b.plan.ffn == Ffn::Dense) dense_ffn(b, xf, n);
                else moe_ffn(b, xf, xs, n);
                const WideWrite wf{upd, b.plan.ffn == Ffn::Moe ? routed : nullptr, b.ffn.write, b.ffn.keep};
                wide_write_read(wd, n, S, &wf, next, next2, st);
            }
            if (logit_rows > 0) head_rows(logit_rows == 1 ? xo + (size_t) (n - 1) * g.hidden : xo, logit_rows, logit);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (!use_graph || prof_this) {
        CK(cudaStreamSynchronize(st));
    }
    const auto tr_sync = prof_this ? clk::now() : clk::time_point{};
    if (!use_graph && did_adapt) {
        try {
            CKT(cudaEventRecord(moe_done_ev, st));
            adapt_vram_slots(adapt_warmup);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    if (prof_this) {
        const auto tr_end = clk::now();
        prof_wins += 1;
        prof_tail_ms += std::chrono::duration<double, std::milli>(tr_sync - tr_tail).count();
        prof_adapt_ms += std::chrono::duration<double, std::milli>(tr_end - tr_sync).count();
        prof_run_ms += std::chrono::duration<double, std::milli>(tr_end - tr0).count();
    }
    return true;
}

bool Engine::Impl::keep_rows(int rows, std::string& err) {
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
            if (D.pend) {
                if (!D.mtp_feed(tokens + at, D.pend_h, 1, pos + at - 1, false, err)) return false;
                D.pend = false;
            }
            const int rows = c - 1;
            if (rows > 0 && !D.mtp_feed(tokens + at + 1, D.extra, rows, pos + at, false, err)) return false;
            CK(cudaMemcpyAsync(D.pend_h, D.extra + (size_t) (c - 1) * D.g.hidden, D.g.hidden * 4, cudaMemcpyDeviceToDevice, D.st));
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
        CK(cudaMemcpyAsync(D.tap, D.extra, (size_t) n * D.g.hidden * 4, cudaMemcpyDeviceToDevice, D.st));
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
    d_->state_pos = 1;
    d_->settle(0, err);
}

// ----------------------------------------------------------------------------------------------------- drafter

void Engine::Impl::build_mtp_graphs(int n, bool from_dh) {
    MtpGraphs& mg = mtp_graphs[n - 1][from_dh ? 1 : 0];
    if (mg.built) return;
    CKT(cudaStreamSynchronize(st));
    const int H = g.hidden;
    const float* hid_ptr = from_dh ? dh : tap;
    const int eb = mtp.expert_block;

    mg.pre = capture_exec([&] {
        K::rms_norm_rows(embd_out_d, mtp_norm_e, n, H, wd.eps, xn, st);
        K::rms_norm_rows(hid_ptr, mtp_norm_h, n, H, wd.eps, xf, st);
        round_bf16(xn, (int64_t) n * H, st);
        round_bf16(xf, (int64_t) n * H, st);
        CKT(cudaMemcpy2DAsync(cat, 2 * H * 4, xn, H * 4, H * 4, n, cudaMemcpyDeviceToDevice, st));
        CKT(cudaMemcpy2DAsync(cat + H, 2 * H * 4, xf, H * 4, H * 4, n, cudaMemcpyDeviceToDevice, st));
        linear_mat(cat, mtp_linear, S, n, true);
        K::rms_norm_rows(S, mtp.attn_norm_f, n, H, wd.eps, xn, st);
        round_bf16(xn, (int64_t) n * H, st);
        attn_mixer_pre(mtp, xn, n);
    });
    mg.post = capture_exec([&] {
        attn_mixer_post(mtp, n);
        K::add_inplace(S, upd, (int64_t) n * H, st);
        K::rms_norm_rows(S, mtp.ffn_norm_f, n, H, wd.eps, xf, st);
        K::rms_norm_rows(S, mtp.shortcut_norm_f, n, H, wd.eps, xs, st);
        round_bf16(xf, (int64_t) n * H, st);
        round_bf16(xs, (int64_t) n * H, st);
        moe_router_down_d2h(mtp, xs, n);
    });
    mg.shared = capture_exec([&] { moe_shared(mtp, xf, n); });
    mg.end = capture_exec([&] {
        experts_combine_hybrid(ed, y_ws, mapped_h2d_d[eb].gpu_mask, mapped_h2d_d[eb].cpu_out, lat2, n, st);
        if (mtp.up.is_q8) {
            rms_norm_q8_sm86(lat2, mtp.routed_norm, x_q8_1, g.latent, n, wd.eps, true, st);
            q8_gemv_sm86(mtp.up.q8_planes, x_q8_1, routed, g.latent, H, n, Q8Epilogue::Bf16, g.clamp, st);
        } else {
            K::rms_norm_rows(lat2, mtp.routed_norm, n, g.latent, wd.eps, lat, st);
            round_bf16(lat, (int64_t) n * g.latent, st);
            linear_mat(lat, mtp.up, routed, n, true);
        }
        K::add_inplace(S, upd, (int64_t) n * H, st);
        K::add_inplace(S, routed, (int64_t) n * H, st);
        CKT(cudaMemcpyAsync(dh, S + (size_t) (n - 1) * H, H * 4, cudaMemcpyDeviceToDevice, st));
        if (head.is_q8) {
            rms_norm_q8_sm86(dh, mtp_norm, x_q8_1, H, 1, wd.eps, false, st);
            q8_gemv_sm86(head.q8_planes, x_q8_1, mtp_logit, H, g.vocab, 1, Q8Epilogue::Plain, g.clamp, st);
        } else {
            K::rms_norm_rows(dh, mtp_norm, 1, H, wd.eps, xo, st);
            head_rows(xo, 1, mtp_logit);
        }
        K::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.f;
        K::sample_tokens(mtp_logit, 1, g.vocab, nullptr, 0, sp, pick, st);
        pick_d2h_signal(pick, &mapped_pick_d->tok, &mapped_pick_d->flag, d_pick_seq, st);
    });
    mg.built = true;
}

bool Engine::Impl::mtp_feed(const int32_t* next_tok, const float* hidden, int n, int64_t pos0, bool draft, std::string& err) {
    const int H = g.hidden;
    try {
        if (draft && n <= kMaxWindow && (hidden == tap || hidden == dh)) {
            const bool from_dh = (hidden == dh);
            MtpGraphs& mg = mtp_graphs[n - 1][from_dh ? 1 : 0];
            if (!mg.built) build_mtp_graphs(n, from_dh);
            gather_embed(next_tok, n, /*to_dev=*/false);
            CKT(cudaGraphLaunch(mg.pre, st));
            attn_mixer_pos(mtp, n, pos0);
            CKT(cudaGraphLaunch(mg.post, st));
            moe_exec_decode_graph(mtp, n, mg.shared, /*count_prof=*/false);
            CKT(cudaGraphLaunch(mg.end, st));
            (void) cudaStreamQuery(st);
            const uint32_t want = ++h_pick_seq;
            std::atomic_ref<uint32_t> flag_ref(mapped_pick_h->flag);
            while (flag_ref.load(std::memory_order_acquire) < want) cpu_pause_hint();
            pin_pick[0] = mapped_pick_h->tok;
            return true;
        }
        gather_embed(next_tok, n);
        K::rms_norm_rows(x, mtp_norm_e, n, H, wd.eps, xn, st);
        K::rms_norm_rows(hidden, mtp_norm_h, n, H, wd.eps, xf, st);
        round_bf16(xn, (int64_t) n * H, st);
        round_bf16(xf, (int64_t) n * H, st);
        CK(cudaMemcpy2DAsync(cat, 2 * H * 4, xn, H * 4, H * 4, n, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpy2DAsync(cat + H, 2 * H * 4, xf, H * 4, H * 4, n, cudaMemcpyDeviceToDevice, st));
        linear_mat(cat, mtp_linear, S, n, true);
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
            if (head.is_q8) {
                rms_norm_q8_sm86(dh, mtp_norm, x_q8_1, H, 1, wd.eps, false, st);
                q8_gemv_sm86(head.q8_planes, x_q8_1, mtp_logit, H, g.vocab, 1, Q8Epilogue::Plain, g.clamp, st);
            } else {
                K::rms_norm_rows(dh, mtp_norm, 1, H, wd.eps, xo, st);
                head_rows(xo, 1, mtp_logit);
            }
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
    if (D.tap_n < 1 || pos - D.tap_pos < 1) return true;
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
