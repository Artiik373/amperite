// Mistral 5 Nano runtime (see basalt/models/mistral5/engine.hpp).
//
// Supports BF16, Q8_0 and raw native IQ/Q8_0/BF16 dense trunks/heads/MTP (pure Q8_0 uses zero-copy q8_planes shared
// between decode MMVQ and prefill INT8 tensor-core GEMM; native slices use iq_mmvq/native_mmvq decode and MMQ prompts).
// Routed experts use a hybrid GPU VRAM + AVX2 CPU execution model: resident experts run on GPU tensor cores while
// offloaded experts run on the CPU pool at full host RAM bandwidth overlapped with the shared expert and resident GPU
// experts; high-multiplicity prompt experts stream via double-buffered pinned DMA. An adaptive cache promotes hot
// experts into VRAM slots between decode steps, and every expert slot and RAM arena entry is sized compactly to its own
// block bytes.
#include "basalt/models/mistral5/engine.hpp"
#include "basalt/models/mistral5/image.hpp"
#include "basalt/models/mistral5/slot_plan.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/cpu_experts.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/models/mistral5/numerics.hpp"
#include "basalt/models/mistral5/weights.hpp"
#include "basalt/spec/draft_vocab.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <memory>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace {

namespace K = basalt::kernels;
namespace PQ8 = basalt::prefill::q8;
constexpr int kChunk = 320;       ///< rows of one forward call (300-token prompts fit one chunk)
constexpr int kAttnChunk = 64;    ///< sparse_mqa workspace chunk for prefill
constexpr int kExperts = 512;
constexpr int kStageHalf = 16;          ///< experts per DMA half on prefill
constexpr int kAdaptWarmupSteps = 64;   ///< cold-start promotion window
constexpr int kAdaptWarmupEvery = 1;
constexpr int kAdaptSteadyEvery = 1;
constexpr float kAdaptDecay = 0.96f;   ///< factor on the routing counts each round
constexpr int kAdaptWarmupSwaps = 24;   ///< async transfers on copy_st during warmup
constexpr int kAdaptSteadySwaps = 16;   ///< lower steady-state rate to avoid DRAM/PCIe contention
constexpr float kAdaptMinHot = 1.2f;    ///< promote only experts hit in more than one recent window
constexpr float kAdaptColdRatio = 1.5f; ///< hot heat must exceed this times the coldest resident's
constexpr float kAdaptColdBias = 0.8f;  ///< plus this absolute margin
constexpr float kAdaptMtpMinHot = 0.6f; ///< MTP draft gets one call per window, so its heat grows slower
constexpr int kPrefillRefillSwaps = 256;  ///< max cold->hot swaps right after a prompt part
constexpr int kBounceBlobs = 64;        ///< pinned bounce slots (>= max(2 * kStageHalf, kAdaptWarmupSwaps))
constexpr int kPartAuto = 16384;        ///< rows of one prompt part with --prefill auto (fits 16K prompts in 1 part)
constexpr int kPartMin = 512;           ///< shorter prompts take the per-chunk path
constexpr int kStreamSlots = 64;        ///< device slots the prompt part streams experts through (>= 2 * kStageHalf)
constexpr int kLendMax = 320;           ///< expert cache slots a prompt borrows for the stream at most
constexpr int kRingMax = kStreamSlots + kLendMax;
constexpr int kStreamBatch = 32;        ///< streamed experts per launch (<= kStreamSlots)
constexpr int kLaunchGroups = 128;      ///< wide groups per launch on the part path (h workspace rows / kExpertGroupRowsW)
constexpr int kStageThreads = 6;        ///< host threads copying streamed experts into pinned buffers

struct PartLayout {
    size_t S = 0, xn = 0, ush = 0, lat = 0, lat16 = 0, act = 0, rw = 0, y = 0, mask = 0, cpu_rows = 0, cpu_tok = 0,
           cpu_map = 0, extra = 0, ids = 0, h = 0, seq = 0, total = 0;
};

PartLayout part_layout(size_t R, size_t H, size_t latent, size_t ffn, int streams, int top_k, bool native_iq) {
    PartLayout p;
    const size_t TK = R * (size_t) top_k;
    size_t off = 0;
    auto add = [&](size_t bytes) {
        off = (off + 255) & ~(size_t) 255;
        const size_t at = off;
        off += bytes;
        return at;
    };
    p.S = add(R * (size_t) streams * H * sizeof(uint16_t));
    p.xn = add(R * H * sizeof(float));
    p.ush = add(R * H * sizeof(float));
    p.lat = add(R * latent * sizeof(float));
    if (native_iq) p.act = add(R * (latent / 32) * 36);
    else {
        p.lat16 = add(R * latent * sizeof(uint16_t));
        p.h = add((size_t) kLaunchGroups * kExpertGroupRowsW * ffn * sizeof(uint16_t));
    }
    p.rw = add(TK * sizeof(float));
    p.y = add(TK * latent * sizeof(uint16_t));
    p.mask = add(TK);
    p.cpu_rows = add(R * latent * sizeof(float));
    p.cpu_tok = add(R * sizeof(int32_t));
    p.cpu_map = add(R * sizeof(int32_t));
    p.extra = add((R + 1) * H * sizeof(float));
    p.ids = add(TK * sizeof(int32_t));
    p.seq = add(sizeof(uint32_t));
    if (off == 0) off = 1;
    p.total = (off + 255) & ~(size_t) 255;
    return p;
}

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

// ggml.h exposes only the quantized type ids; the raw float and BF16 ids are the GGUF numbers.
constexpr int kGgmlBf16 = 30, kGgmlF32 = 0, kGgmlF16 = 1, kGgmlQ4_1 = 3;

int ggml_type_of_dtype(const std::string& dt) {
    std::string l = dt;
    for (char& c : l) c = (char) std::tolower((unsigned char) c);
    if (l == "bf16" || l == "bfloat16") return kGgmlBf16;
    if (l == "f32" || l == "float32") return kGgmlF32;
    if (l == "f16") return kGgmlF16;
    if (l == "q8_0") return GGML_TYPE_Q8_0;
    if (l == "q4_0") return GGML_TYPE_Q4_0;
    if (l == "q4_1") return kGgmlQ4_1;
    if (l == "q5_0") return GGML_TYPE_Q5_0;
    if (l == "q5_1") return GGML_TYPE_Q5_1;
    if (l == "q2_k") return GGML_TYPE_Q2_K;
    if (l == "q3_k") return GGML_TYPE_Q3_K;
    if (l == "q4_k") return GGML_TYPE_Q4_K;
    if (l == "q5_k") return GGML_TYPE_Q5_K;
    if (l == "q6_k") return GGML_TYPE_Q6_K;
    if (l == "iq1_s") return GGML_TYPE_IQ1_S;
    if (l == "iq1_m") return GGML_TYPE_IQ1_M;
    if (l == "iq2_xxs") return GGML_TYPE_IQ2_XXS;
    if (l == "iq2_xs") return GGML_TYPE_IQ2_XS;
    if (l == "iq2_s") return GGML_TYPE_IQ2_S;
    if (l == "iq3_xxs") return GGML_TYPE_IQ3_XXS;
    if (l == "iq3_s") return GGML_TYPE_IQ3_S;
    if (l == "iq4_nl") return GGML_TYPE_IQ4_NL;
    if (l == "iq4_xs") return GGML_TYPE_IQ4_XS;
    if (l == "mxfp4") return GGML_TYPE_MXFP4;
    if (l == "q2_0") return GGML_TYPE_Q2_0;
    return -1;
}

bool is_dequant_dtype(const std::string& dt) {
    const int t = ggml_type_of_dtype(dt);
    return t >= 0 && !is_bf16(dt) && !is_f32(dt);
}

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

bool is_quant_native_type(int t) {
    switch (t) {
        case 6: case 7: case 8: case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 20: case 21: case 22:
        case 23: case 29: case 39: case 40: case 42: case 46:
            return true;
        default:
            return false;
    }
}

/// One raw GGUF source matrix inside a dense weight: BF16, Q8_0 or an i-quant/K-quant, at row offset row0.
struct MatSeg {
    const void* w = nullptr;
    int type = -1;
    int row0 = 0;
    int rows = 0;
};

/// A dense weight matrix on device. BF16-only and Q8_0-only matrices keep their fast single-format forms; a matrix with
/// native i-quant/K-quant slices (possibly joined with BF16 or Q8_0 slices) keeps every source slice in raw GGUF form.
struct MatW {
    bool is_q8 = false;
    bool is_native = false;
    int rows = 0;
    int cols = 0;
    const uint16_t* bf16 = nullptr;
    const void* q8_planes = nullptr;       // int8 codes [rows][cols] + fp16 scales [rows][cols/32]
    const uint16_t* q8_sc_t = nullptr;     // prefill::q8 transposed fp16 scales [cols/32][scale_plane_ld(rows)]
    int nseg = 0;
    MatSeg seg[8] = {};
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
    std::vector<float> bias_host;        // router biases on the host: initial VRAM slot ranking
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
    cudaEvent_t moe_done_ev = nullptr, adapt_done_ev = nullptr, adapt_d2h_ev = nullptr;
    struct PendingSwap {
        int hot_id;
        int cold_id;
        int cold_slot;
        int arena_slot;      ///< hot's arena slot; becomes the cold expert's when transfer_arena is set
        int stage_slot;      ///< VRAM staging slot holding the cold blob until commit copies it to RAM
        bool transfer_arena;
    };
    std::vector<PendingSwap> adapt_pending;
    bool adapt_inflight = false;
    bool adapt_d2h_inflight = false;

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
    // [vision] the image encoder; during a picture's prefill, its rows stand in for the placeholder ids' embeddings
    m5image::Encoder vis;
    bool vis_on = false;
    int32_t img_token = 0, img_break = 0, img_end = 0;
    const float* ext_rows = nullptr;
    std::vector<int32_t> ext_tok;
    float* embd_out_h = nullptr;    // mapped pinned [kChunk][hidden]
    float* embd_out_d = nullptr;    // device pointer to embd_out_h

    // globals
    MatW head;
    MatW draft_head;               // the MTP head's rows: the draft vocabulary subset, or head with the whole vocabulary
    int draft_vocab_rows = 0;
    int32_t* draft_map_d = nullptr;   // mapped row -> token ids when draft_head is a subset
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

    // experts: host copy in regular RAM, VRAM slots, CPU AVX2 pool, pinned bounce for prefill/adapt
    std::vector<std::vector<uint8_t>> host_experts;   // [block] full-block RAM copy (non-resident mode)
    std::vector<uint8_t> host_pinned;                  // [block] the block copy is page-locked (non-resident mode)
    std::vector<const uint8_t*> exp_src;               // [expert] RAM copy or mapped view of the blob
    std::vector<uint8_t> exp_mapped;                   // [expert] exp_src is the file view
    std::vector<uint8_t> exp_direct;                   // [expert] exp_src is page-locked: DMA copies straight from it
    std::vector<int> arena_slot;                       // [expert] index in host_arena of this expert's RAM copy, -1 if none
    std::unique_ptr<uint8_t[]> host_arena;             // --resident-experts: per-expert RAM cache
    size_t host_arena_bytes = 0;
    bool host_arena_pinned = false;
    platform::MappedFile experts_view;                  // --resident-experts: the file's experts section
    bool view_watched = false;                          // the RAM guard gives the view's pages back
    void* slots = nullptr;
    int n_slots = 0, n_eblocks = 0;
    size_t blob = 0;
    // Per-block expert geometry. Legacy packs have every block_bytes equal (blob); native-IQ packs keep raw GGUF slices
    // with a type and size per block.
    bool native_iq = false;
    std::vector<size_t> block_blob, block_off;
    // Compact expert slots/arena: every slot has its own aligned offset and capacity (its expert's block size), so
    // the MTP block's larger stride does not pad trunk slots and the RAM arena stores exact expert sizes.
    std::vector<size_t> slot_off, slot_cap, arena_off;
    size_t slot_bytes = 0;
    std::vector<basalt::kernels::NativeExpertLayout> native_gpu;
    std::vector<basalt::kernels::cpu::NativeFmt> native_cpu;
    // Native dense scratch and MMQ prompt products.
    bool native_dense = false;
    int native_max_cols = 0;
    size_t native_stage_rows = 0;
    std::set<int> native_dense_types;
    void* dense_q8_1 = nullptr;
    void* dense_mmq_act = nullptr;
    int32_t* dense_mmq_bounds = nullptr;
    int32_t* dense_mmq_ident = nullptr;
    float* dense_native_tmp = nullptr;
    std::unique_ptr<basalt::prefill::mmq::Context> mmq_ctx;
    std::set<std::pair<int, int>> mmq_loaded;
    void* native_scratch = nullptr;
    uint64_t* nat_grp_ptr_d = nullptr;
    int32_t *nat_grp_start_d = nullptr, *nat_ent_tok_d = nullptr, *nat_ent_dst_d = nullptr, *nat_ng_d = nullptr;
    static constexpr int kNatRing = 256;
    uint8_t* nat_ring_h = nullptr;       // kNatRing pinned metadata staging slots (one launch each)
    size_t nat_slot_bytes = 0;
    int nat_ring_next = 0, nat_max_pairs = 0;
    std::vector<cudaEvent_t> nat_ev;
    std::vector<uint8_t> nat_ev_set;
    uint8_t* native_act_q8 = nullptr;
    int32_t* nat_ent_pair_d = nullptr;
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
        float prob;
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

    // Prompt parts: the trunk runs a part in kChunk sub-chunks, the routed experts run once per layer over the whole part.
    // The workspace is allocated on the first long prompt so the expert tier can use that VRAM until then.
    int part_plan_cap = 0;                // 0: per-chunk path only
    int part_plan_rows = 0;               // requested rows per part (before kChunk rounding), clamped to max_ctx
    int part_cap = 0;                     // 0: workspace not allocated
    bool part_alloc_failed = false;
    int n_slots_base = 0;                 // resident slots outside the prompt-part workspace (the rest share its VRAM)
    size_t part_hole_off = 0, part_hole_bytes = 0;
    bool part_hole_evicted = false;
    std::vector<std::pair<int32_t, int32_t>> part_evicted;   // (slot, expert id) occupying the tail until a prompt works there
    std::vector<uint8_t> part_evicted_mask;                  // [blocks][experts]: tail experts waiting for restore, not promotable
    uint16_t* p_S = nullptr;              // [part_cap][streams][hidden] bf16 stream values (exact bf16-rounded)
    float *p_xn = nullptr, *p_ush = nullptr, *p_lat = nullptr, *p_rw = nullptr;
    uint8_t* p_act_q8 = nullptr;          // native-IQ part activations [part_cap][latent / 32] q8_1 blocks
    float* p_rw_h = nullptr;              // mapped pinned [part_cap * top_k] router weights
    float* p_lat_h = nullptr;             // pinned [part_cap][latent] latent copy for CPU experts
    float* p_cpu_out_h = nullptr;         // pinned [part_cap][latent] CPU expert partial sums
    uint8_t* p_gpu_mask = nullptr;        // device [part_cap * top_k] GPU/CPU pair mask
    uint8_t* p_gpu_mask_h = nullptr;      // pinned [part_cap * top_k]
    float* p_cpu_rows_d = nullptr;        // device [part_cap][latent]: gathered CPU input rows / compact CPU output
    int32_t* p_cpu_tok_h = nullptr;       // pinned [part_cap] CPU token ids for gathering
    int32_t* p_cpu_tok_d = nullptr;       // device [part_cap]
    int32_t* p_cpu_map_h = nullptr;       // pinned [part_cap] dense token -> compact CPU row, -1 if none
    int32_t* p_cpu_map_d = nullptr;       // device [part_cap]
    bool part_cpu_used = false;           // last part_experts ran at least one CPU job
    uint16_t* p_y = nullptr;              // [part_cap * top_k][latent] bf16-rounded expert outputs
    uint16_t* p_lat16 = nullptr;          // [part_cap][latent] fp16 of the bf16-rounded latent: the wide groups' input
    float* p_extra = nullptr;             // [part_cap + 1][hidden]: row 0 the MTP's pending row, then the part's
    int32_t* p_ids = nullptr;
    int32_t* p_ids_h = nullptr;           // mapped pinned [part_cap * top_k], written by ids_d2h_signal
    int32_t* p_ids_hd = nullptr;          // its device address
    uint32_t* p_flag_h = nullptr;         // mapped flag ids_d2h_signal raises, its device address and the sequence
    uint32_t* p_flag_hd = nullptr;
    uint32_t* p_seq_d = nullptr;
    uint32_t p_seq = 0;
    ExpertGroupW* p_groups = nullptr;     // device address of p_groups_h: the kernels read the groups from host memory
    ExpertGroupW* p_groups_h = nullptr;   // mapped pinned
    size_t p_groups_cap = 0;
    uint16_t* p_h = nullptr;              // [kLaunchGroups * kExpertGroupRowsW][ffn]
    const uint8_t** slot_tab = nullptr;   // device [kRingMax]: the stream ring's slots (ring_ptr)
    std::vector<uint8_t*> ring_ptr;       // the staging slots, then the lent cache slots
    int ring_n = kStreamSlots;
    int lend_n = 0;                       // cache slots a prompt borrows (the cache's tail)
    bool lent = false;                    // the tail's experts are out of their slots until restore_lent()
    std::vector<int> lent_ids;
    cudaEvent_t s_copied[kRingMax] = {}, s_free[kRingMax] = {}, s_dma[kBounceBlobs] = {}, p_ids_ev = nullptr;

    // Streams only the hit non-resident experts each MoE layer publishes after routing: host threads copy each blob into a
    // pinned buffer (entry j in buffer j % kBounceBlobs), one thread queues copies to the device (entry j in ring slot j % ring_n).
    struct Streamer {
        Impl* D = nullptr;
        static constexpr int64_t kAhead = 64;  // entries ahead of the copy whose mapped pages the OS is asked to read
        std::vector<const uint8_t*> src;      // entry -> host blob (pre-reserved to max_n)
        std::vector<uint8_t> mapped;          // entry -> read through the file view
        std::vector<uint8_t> pinned;          // entry -> page-locked: copied to the device from where it is
        std::vector<size_t> bytes;
        std::atomic<int64_t> ns_ram{0}, ns_map{0}, n_map{0}, ns_wait_ready{0}, ns_wait_slot{0};
        static int64_t now_ns() {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }
        std::unique_ptr<std::atomic<uint8_t>[]> ready;
        std::atomic<int64_t> count{0}, next{0}, issued{0}, consumed{0}, prefetched{0};
        std::atomic<bool> done{false}, stop{false};
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::thread> threads;
        int64_t wait_for_avail(int64_t need) {
            int64_t avail = count.load(std::memory_order_acquire);
            if (avail > need) return avail;
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] {
                avail = count.load(std::memory_order_acquire);
                return avail > need || stop.load(std::memory_order_acquire) || done.load(std::memory_order_acquire);
            });
            return avail;
        }
        void copier() {
            for (;;) {
                if (stop.load(std::memory_order_acquire)) return;
                int64_t j = next.load(std::memory_order_acquire);
                int64_t avail = count.load(std::memory_order_acquire);
                if (j >= avail) {
                    if (done.load(std::memory_order_acquire)) return;
                    avail = wait_for_avail(j);
                    if (j >= avail) {
                        if (stop.load(std::memory_order_acquire) || done.load(std::memory_order_acquire)) return;
                        continue;
                    }
                }
                if (!next.compare_exchange_weak(j, j + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) continue;
                // Prefetch mapped entries up to kAhead beyond j off the GPU-launch thread.
                while (true) {
                    int64_t pf = prefetched.load(std::memory_order_relaxed);
                    const int64_t lim = std::min(avail, j + kAhead);
                    if (pf >= lim) break;
                    if (prefetched.compare_exchange_weak(pf, pf + 1, std::memory_order_relaxed)) {
                        if (mapped[(size_t) pf]) platform::advise_willneed(src[(size_t) pf], D->blob);
                    }
                }
                if (pinned[(size_t) j]) continue;
                const int b = (int) (j % kBounceBlobs);
                if (j >= kBounceBlobs) {
                    while (issued.load(std::memory_order_acquire) <= j - kBounceBlobs)
                        if (stop.load(std::memory_order_acquire)) return;
                        else cpu_pause_hint();
                    cudaEventSynchronize(D->s_dma[b]);
                }
                const int64_t t0 = now_ns();
                std::memcpy(D->dma_bounce_h + (size_t) b * D->blob, src[(size_t) j], bytes[(size_t) j]);
                (mapped[(size_t) j] ? ns_map : ns_ram) += now_ns() - t0;
                if (mapped[(size_t) j]) ++n_map;
                ready[(size_t) j].store(1, std::memory_order_release);
            }
        }
        void issuer(int device) {
            cudaSetDevice(device);
            for (int64_t j = 0;; ++j) {
                if (j >= count.load(std::memory_order_acquire)) {
                    const int64_t avail = wait_for_avail(j);
                    if (j >= avail) return;
                }
                const int sl = (int) (j % D->ring_n);
                const int64_t t0 = now_ns();
                while (consumed.load(std::memory_order_acquire) <= j - D->ring_n) {
                    if (stop.load(std::memory_order_acquire)) return;
                    std::this_thread::yield();
                }
                const int64_t t1 = now_ns();
                while (!ready[(size_t) j].load(std::memory_order_acquire)) {
                    if (stop.load(std::memory_order_acquire)) return;
                    cpu_pause_hint();
                }
                ns_wait_slot += t1 - t0;
                ns_wait_ready += now_ns() - t1;
                if (j >= D->ring_n) cudaStreamWaitEvent(D->copy_st, D->s_free[sl], 0);
                const bool direct = pinned[(size_t) j] != 0;
                cudaMemcpyAsync(D->ring_ptr[(size_t) sl],
                                direct ? src[(size_t) j] : D->dma_bounce_h + (size_t) (j % kBounceBlobs) * D->blob,
                                bytes[(size_t) j], cudaMemcpyHostToDevice, D->copy_st);
                cudaEventRecord(D->s_copied[sl], D->copy_st);
                if (!direct) cudaEventRecord(D->s_dma[j % kBounceBlobs], D->copy_st);
                (void) cudaStreamQuery(D->copy_st);
                issued.store(j + 1, std::memory_order_release);
            }
        }
        void start(int device, size_t max_n) {
            count = 0;
            next = 0;
            issued = 0;
            consumed = 0;
            prefetched = 0;
            done = false;
            stop = false;
            src.resize(max_n);
            mapped.resize(max_n);
            pinned.resize(max_n);
            bytes.resize(max_n);
            ready.reset(new std::atomic<uint8_t>[std::max<size_t>(1, max_n)]);
            if (max_n == 0) return;
            threads.emplace_back([this, device] { issuer(device); });
            for (int t = 0; t < kStageThreads; ++t) threads.emplace_back([this] { copier(); });
        }
        void publish(int64_t k1) {
            {
                std::lock_guard<std::mutex> lk(mu);
                count.store(k1, std::memory_order_release);
            }
            cv.notify_all();
        }
        /// Waits until entry j's copy is queued (its slot then holds it once s_copied[slot] fires).
        void wait_issued(int64_t j) {
            while (issued.load(std::memory_order_acquire) <= j) cpu_pause_hint();
        }
        void finish() {
            {
                std::lock_guard<std::mutex> lk(mu);
                done.store(true, std::memory_order_release);
                stop.store(true, std::memory_order_release);
            }
            cv.notify_all();
            for (auto& t : threads) t.join();
            threads.clear();
            src.clear();
            mapped.clear();
            pinned.clear();
            bytes.clear();
        }
        ~Streamer() { finish(); }
    };
    Streamer streamer;

    // Optional per-phase decode profiler (M5_PROFILE=1).
    bool prof_on = false;
    int prof_wins = 0;
    double prof_lat_ms = 0, prof_cpu_start_ms = 0, prof_cpu_wait_ms = 0, prof_tail_ms = 0, prof_adapt_ms = 0, prof_run_ms = 0;
    int64_t prof_cpu_jobs = 0, prof_vram_groups = 0;

    enum DReg { DP_START, DP_ROUTE, DP_PRE_GDP, DP_PRE_ATT, DP_ATT_POS, DP_POST_ATT, DP_VRAM_EXP, DP_CPU_GAP, DP_END, DP_MTP, DP_N };
    bool dp_on = false;
    std::vector<cudaEvent_t> dp_ev;
    std::vector<int> dp_reg;
    double dp_ms[DP_N] = {};
    double dp_span_ms = 0;
    double prof_draft_ms = 0;
    int64_t prof_drafts = 0;
    void dmark(int r) {
        if (!dp_on) return;
        const size_t i = dp_reg.size();
        if (i == dp_ev.size()) {
            cudaEvent_t ev = nullptr;
            CKT(cudaEventCreate(&ev));
            dp_ev.push_back(ev);
        }
        CKT(cudaEventRecord(dp_ev[i], st));
        dp_reg.push_back(r);
    }
    void dp_collect() {
        for (size_t i = 0; i + 1 < dp_reg.size(); ++i) {
            float ms = 0;
            if (dp_reg[i] < DP_N && cudaEventElapsedTime(&ms, dp_ev[i], dp_ev[i + 1]) == cudaSuccess) dp_ms[dp_reg[i]] += ms;
            else (void) cudaGetLastError();
        }
        float span = 0;
        if (dp_reg.size() > 1 && cudaEventElapsedTime(&span, dp_ev[0], dp_ev[dp_reg.size() - 1]) == cudaSuccess) dp_span_ms += span;
        dp_reg.clear();
    }

    // Prompt profiler (M5_PROFILE): an event on `st` marks where each region starts; the GPU time up to the next mark,
    // idle gaps included, is that region's.
    enum PReg { P_EMBED, P_WIDE, P_GDP_PROJ, P_GDP_RECUR, P_GDP_OUT, P_ATT_PROJ, P_ATT_INDEX, P_ATT_MQA, P_ATT_OUT,
                P_DENSE, P_MOE_ROUTE, P_MOE_SHARED, P_MOE_PLAN, P_MOE_VRAM, P_MOE_DMA, P_MOE_CPU, P_MOE_UP, P_HEAD, P_N };
    bool pp_on = false;                       // this forward is profiled
    std::vector<cudaEvent_t> pp_ev;           // event pool
    std::vector<int> pp_reg;                  // region of each recorded mark
    double pp_ms[P_N] = {};
    double pp_host_stage_ms = 0, pp_host_wait_ms = 0, pp_wall_ms = 0;
    int64_t pp_dma = 0, pp_cpu = 0, pp_vram = 0, pp_chunks = 0, pp_tokens = 0;
    void pmark(int r) {
        if (!pp_on) return;
        const size_t i = pp_reg.size();
        if (i == pp_ev.size()) {
            cudaEvent_t ev = nullptr;
            CKT(cudaEventCreate(&ev));
            pp_ev.push_back(ev);
        }
        CKT(cudaEventRecord(pp_ev[i], st));
        pp_reg.push_back(r);
    }
    double pp_span_ms = 0;
    int64_t pp_fail = 0;
    void pp_collect() {
        for (size_t i = 0; i + 1 < pp_reg.size(); ++i) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, pp_ev[i], pp_ev[i + 1]) == cudaSuccess) pp_ms[pp_reg[i]] += ms;
            else ++pp_fail, (void) cudaGetLastError();
        }
        float span = 0;
        if (pp_reg.size() > 1 && cudaEventElapsedTime(&span, pp_ev[0], pp_ev[pp_reg.size() - 1]) == cudaSuccess) pp_span_ms += span;
        pp_reg.clear();
    }

    // CUDA graphs for decode windows (indexed by [n - 1][record ? 1 : 0]).
    struct DecodeGraphs {
        bool built = false;
        int first_dyn = 0;
        cudaGraphExec_t start = nullptr;
        cudaGraphExec_t end = nullptr;
        std::vector<cudaGraphExec_t> route;
        std::vector<cudaGraphExec_t> pre;
        std::vector<cudaGraphExec_t> post;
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
    float mtp_pick_prob = 0.f;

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
    bool load_native_mat(const std::vector<std::string>& names, int rows, int cols, MatW& out, std::string& err);
    void linear_native_range(const MatW& w, int row_lo, int row_hi, const float* in, int n, float* out, int ld_out,
                             int dst_col0, bool* q8_ready = nullptr);
    void ensure_mmq(int type, int rows);
    size_t block_size_of(int id) const { return block_blob[(size_t) (id / kExperts)]; }
    size_t block_file_off(int id) const {
        return block_off[(size_t) (id / kExperts)] + (size_t) (id % kExperts) * block_blob[(size_t) (id / kExperts)];
    }
    uint8_t* slot_ptr(int s) const { return (uint8_t*) slots + slot_off[(size_t) s]; }
    size_t slot_cap_of(int s) const { return slot_cap[(size_t) s]; }
    uint8_t* arena_ptr(int a) const { return host_arena.get() + arena_off[(size_t) a]; }
    size_t arena_cap_of(int a) const { return arena_off[(size_t) a + 1] - arena_off[(size_t) a]; }
    bool native_expert_launch(int eb, const ExpertGroup* groups, int ng, const uint8_t* const* ptrs, int n_tokens);
    void native_part_groups(int eb, const ExpertGroupW* groups, int ng, const uint8_t* const* ptrs, int n_tokens,
                            const uint8_t* act_q8, const float* rw, uint16_t* y16);
    bool load_block(BlockW& b, std::string& err);
    bool load_mtp(std::string& err);
    bool load_draft_head(std::string& err);
    bool load_experts(std::string& err);

    // --------------------------------------------------------------------------------------------------- forward
    void gather_embed(const int32_t* tokens, int n, bool to_dev = true);
    void embed_row(int32_t token, float* dst) const;   ///< one token's embedding row on the host
    bool load_vision(std::string& err);
    void linear_mat(const float* in, const MatW& w, float* out, int n, bool round_out);
    void gdp_mixer(BlockW& b, const float* in, int n, bool record);
    void attn_mixer_pre(BlockW& b, const float* in, int n);
    void attn_mixer_pos(BlockW& b, int n, int64_t pos);
    void attn_mixer_post(BlockW& b, int n);
    void attn_mixer(BlockW& b, const float* in, int n, int64_t pos);
    void mtp_kv_update(BlockW& b, const float* in, int n, int64_t pos);
    void dense_ffn(BlockW& b, const float* in, int n);
    void moe_router_down_d2h(BlockW& b, const float* shortcut, int n);
    void moe_shared(BlockW& b, const float* in, int n);
    void moe_exec_decode_graph(BlockW& b, int n, cudaGraphExec_t shared_graph, bool count_prof = true);
    void moe_tail_wr(BlockW& b, int n, const WideRead& next, const WideRead* next2);
    void moe_ffn(BlockW& b, const float* in, const float* shortcut, int n);
    void build_decode_graphs(int n, bool record);
    void build_mtp_graphs(int n, bool from_dh);
    void commit_adapt_if_ready(bool wait);
    void adapt_vram_slots(bool warmup);
    bool copy_host_block(const core::FileRange& erange, int e, uint64_t file_off, size_t bytes, std::string& err);
    bool place_host_experts(const core::FileRange& erange, const std::vector<int>& order, std::string& err);
    void save_profile();
    bool run(const int32_t* tokens, int n, int64_t pos, bool record, int logit_rows, std::string& err);
    bool alloc_part(std::string& err);
    bool evict_part_slots(std::string& err);
    bool restore_part_slots(std::string& err);
    void lend_slots();
    void restore_lent();
    void part_experts(BlockW& b, int n);
    bool run_part(const int32_t* tokens, int n, int64_t pos, std::string& err);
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
                  "profile (%d wins): run=%.2fms (lat=%.2f cpu_s=%.2f cpu_w=%.2f tail=%.2f adapt=%.2f other=%.2f) cpu=%.1f vram=%.1f draft=%.2fms",
                  d_->prof_wins, d_->prof_run_ms / w, d_->prof_lat_ms / w, d_->prof_cpu_start_ms / w,
                  d_->prof_cpu_wait_ms / w, d_->prof_tail_ms / w, d_->prof_adapt_ms / w, other / w,
                  (double) d_->prof_cpu_jobs / w, (double) d_->prof_vram_groups / w,
                  d_->prof_drafts > 0 ? d_->prof_draft_ms / (double) d_->prof_drafts : 0.0);
        log::info("mistral5",
                  "gpu-phase: span=%.2fms start=%.2f route=%.2f pre_gdp=%.2f pre_att=%.2f att_pos=%.2f post_att=%.2f vram_exp=%.2f cpu_gap=%.2f end=%.2f mtp=%.2f",
                  d_->dp_span_ms / w, d_->dp_ms[Impl::DP_START] / w, d_->dp_ms[Impl::DP_ROUTE] / w,
                  d_->dp_ms[Impl::DP_PRE_GDP] / w, d_->dp_ms[Impl::DP_PRE_ATT] / w, d_->dp_ms[Impl::DP_ATT_POS] / w,
                  d_->dp_ms[Impl::DP_POST_ATT] / w, d_->dp_ms[Impl::DP_VRAM_EXP] / w, d_->dp_ms[Impl::DP_CPU_GAP] / w,
                  d_->dp_ms[Impl::DP_END] / w, d_->dp_ms[Impl::DP_MTP] / w);
    }
    d_->save_profile();
    for (cudaEvent_t ev : d_->pp_ev) cudaEventDestroy(ev);
    for (cudaEvent_t ev : d_->dp_ev) cudaEventDestroy(ev);
    d_->cpu_pool.reset();
    if (d_->view_watched) platform::ram_guard_reclaim_view(nullptr, 0);   // before the view is unmapped
    if (d_->st) cudaStreamSynchronize(d_->st);
    if (d_->copy_st) cudaStreamSynchronize(d_->copy_st);
    if (d_->ids_st) cudaStreamSynchronize(d_->ids_st);
    if (d_->host_arena_pinned) cudaHostUnregister(d_->host_arena.get());
    for (size_t e = 0; e < d_->host_pinned.size(); ++e)
        if (d_->host_pinned[e]) cudaHostUnregister(d_->host_experts[e].data());
    for (cudaGraphExec_t ex : d_->graph_execs)
        if (ex) cudaGraphExecDestroy(ex);
    d_->streamer.finish();
    for (cudaEvent_t ev : d_->nat_ev) if (ev) cudaEventDestroy(ev);
    for (cudaEvent_t ev : {d_->ready[0], d_->ready[1], d_->used[0], d_->used[1], d_->ids_ev, d_->lat_ev, d_->lat_done,
                           d_->moe_done_ev, d_->adapt_done_ev, d_->adapt_d2h_ev, d_->p_ids_ev})
        if (ev) cudaEventDestroy(ev);
    for (cudaEvent_t ev : d_->s_copied) if (ev) cudaEventDestroy(ev);
    for (cudaEvent_t ev : d_->s_free) if (ev) cudaEventDestroy(ev);
    for (cudaEvent_t ev : d_->s_dma) if (ev) cudaEventDestroy(ev);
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
int Engine::chunk_rows() const {
    if (d_->part_cap > 0) return d_->part_cap;
    return d_->part_plan_cap >= kPartMin && !d_->part_alloc_failed ? d_->part_plan_cap : kChunk;
}
bool Engine::mtp_active() const { return d_->mtp_on; }
int Engine::cached_experts() const { return d_->n_slots; }
int64_t Engine::cached_expert_bytes() const { return (int64_t) d_->slot_bytes; }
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

bool Engine::Impl::load_native_mat(const std::vector<std::string>& names, int rows, int cols, MatW& out,
                                   std::string& err) {
    out = {};
    out.is_native = true;
    out.rows = rows;
    out.cols = cols;
    if (names.empty() || names.size() > 8) {
        err = "native dense matrix has an unsupported number of source slices";
        return false;
    }
    struct Src {
        const Info* in = nullptr;
        int type = -1;
        size_t row_bytes = 0;
        int rows = 0;
        size_t off = 0;
    };
    std::vector<Src> srcs;
    srcs.reserve(names.size());
    int rows_sum = 0;
    size_t total = 0;
    const int64_t nc = cols;
    if (nc <= 0 || nc % 32 != 0) {
        err = "native dense matrix has unsupported column count " + std::to_string(cols);
        return false;
    }
    for (const std::string& n : names) {
        auto it = tab.find(n);
        if (it == tab.end()) {
            err = "tensor " + n + " is not in the pack";
            return false;
        }
        const Info& in = it->second;
        int type = -1;
        size_t rb = 0;
        if (is_bf16(in.dtype)) {
            type = kGgmlBf16;
            rb = (size_t) cols * 2;
        } else if (is_q8_0(in.dtype)) {
            type = 8;
            rb = K::iq_row_bytes(type, nc);
            native_dense_types.insert(type);
        } else {
            type = ggml_type_of_dtype(in.dtype);
            if (!is_quant_native_type(type)) {
                err = "tensor " + n + " has unsupported dense matrix dtype " + in.dtype;
                return false;
            }
            rb = K::iq_row_bytes(type, nc);
            native_dense_types.insert(type);
        }
        if (rb == 0 || in.bytes % rb != 0) {
            err = "native dense matrix " + n + " (" + in.dtype + ") bytes " + std::to_string(in.bytes) +
                  " do not match row width " + std::to_string(cols);
            return false;
        }
        const int r = (int) (in.bytes / rb);
        if (r <= 0) {
            err = "native dense matrix " + n + " has no rows";
            return false;
        }
        Src s;
        s.in = &in;
        s.type = type;
        s.row_bytes = rb;
        s.rows = r;
        s.off = total;
        total += (in.bytes + kExpertSlotAlign - 1) & ~(kExpertSlotAlign - 1);
        rows_sum += r;
        srcs.push_back(s);
    }
    if (rows_sum != rows) {
        err = "native dense matrix starting at " + names.front() + " has " + std::to_string(rows_sum) + " rows, expected " +
              std::to_string(rows);
        return false;
    }
    if (!stage && cudaHostAlloc(&stage, kStage, cudaHostAllocPortable) != cudaSuccess) {
        err = "cannot allocate the load staging buffer";
        return false;
    }
    uint8_t* dev = nullptr;
    if (cudaMalloc((void**) &dev, total) != cudaSuccess) {
        err = "out of VRAM loading native dense matrix starting at " + names.front();
        return false;
    }
    allocs.push_back(dev);
    for (const Src& s : srcs) {
        const Info& in = *s.in;
        for (uint64_t done = 0; done < in.bytes; done += kStage) {
            const uint64_t c = std::min<uint64_t>(kStage, in.bytes - done);
            if (!core::read_range_at(mf.range(in.section), in.off + done, stage, c, err)) return false;
            if (cudaMemcpyAsync(dev + s.off + done, stage, c, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                err = "upload of native dense matrix starting at " + names.front() + " failed";
                return false;
            }
        }
    }
    out.nseg = (int) srcs.size();
    for (int i = 0; i < out.nseg; ++i) {
        out.seg[i].w = dev + srcs[(size_t) i].off;
        out.seg[i].type = srcs[(size_t) i].type;
        out.seg[i].row0 = i == 0 ? 0 : out.seg[i - 1].row0 + out.seg[i - 1].rows;
        out.seg[i].rows = srcs[(size_t) i].rows;
    }
    native_dense = true;
    native_max_cols = std::max(native_max_cols, cols);
    return true;
}

bool Engine::Impl::take_mat(std::initializer_list<std::string> names, int rows, int cols, bool need_prefill, MatW& out,
                            std::string& err) {
    out = {};
    out.rows = rows;
    out.cols = cols;
    bool any_q8 = false, any_bf = false, any_quant = false;
    uint64_t total = 0;
    for (const std::string& n : names) {
        auto it = tab.find(n);
        if (it == tab.end()) {
            err = "tensor " + n + " is not in the pack";
            return false;
        }
        if (is_q8_0(it->second.dtype)) any_q8 = true;
        else if (is_bf16(it->second.dtype)) any_bf = true;
        else if (is_dequant_dtype(it->second.dtype)) any_quant = true;
        else {
            err = "tensor " + n + " has unsupported matrix dtype " + it->second.dtype;
            return false;
        }
        total += it->second.bytes;
    }
    if (any_quant || (any_q8 && any_bf)) {
        std::vector<std::string> list(names.begin(), names.end());
        return load_native_mat(list, rows, cols, out, err);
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
    bool any_q8 = false, any_bf = false, any_quant = false;
    uint64_t total_bytes = 0;
    for (const std::string& n : flat) {
        auto it = tab.find(n);
        if (it == tab.end()) {
            err = "tensor " + n + " is not in the pack";
            return false;
        }
        if (is_q8_0(it->second.dtype)) any_q8 = true;
        else if (is_bf16(it->second.dtype)) any_bf = true;
        else if (is_dequant_dtype(it->second.dtype)) any_quant = true;
        else {
            err = "tensor " + n + " has unsupported matrix dtype " + it->second.dtype;
            return false;
        }
        total_bytes += it->second.bytes;
    }
    if (!stage && cudaHostAlloc(&stage, kStage, cudaHostAllocPortable) != cudaSuccess) {
        err = "cannot allocate the load staging buffer";
        return false;
    }
    if (any_quant || (any_q8 && any_bf)) {
        if (!load_native_mat(flat, total_rows, cols, out.all, err)) return false;
        out.all.rows = total_rows;
        out.all.cols = cols;
        // A merged same-format run can cover every row of the joined matrix.
        native_stage_rows = std::max(native_stage_rows, (size_t) total_rows);
        return true;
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
            b.bias_host.resize(kExperts);
            if (b.bias &&
                cudaMemcpy(b.bias_host.data(), b.bias, (size_t) kExperts * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "router bias readback failed";
                return false;
            }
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
    mtp.bias_host.resize(kExperts);
    if (mtp.bias &&
        cudaMemcpy(mtp.bias_host.data(), mtp.bias, (size_t) kExperts * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "router bias readback failed";
        return false;
    }
    if (!take_mat({a + "routed_expert_down_proj.weight"}, g.latent, H, true, mtp.down, err)) return false;
    if (!take_mat({a + "routed_expert_up_proj.weight"}, H, g.latent, true, mtp.up, err)) return false;
    if (!take_mat({a + "shared_experts.w1.weight"}, g.shared_ffn, H, true, mtp.sw1, err)) return false;
    if (!take_mat({a + "shared_experts.w2.weight"}, H, g.shared_ffn, true, mtp.sw2, err)) return false;
    const size_t cap = (size_t) opt.max_ctx;
    return alloc_kv(mtp, err) && alloc(mtp.kcodes, cap * g.index_dim, err) && alloc(mtp.kscale, cap, err);
}

bool Engine::Impl::load_draft_head(std::string& err) {
    draft_head = head;
    draft_vocab_rows = g.vocab;
    draft_map_d = nullptr;
    std::string path = opt.draft_vocab;
    if (path == "none") return true;
    const bool given = !path.empty();
    if (path.empty()) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    std::vector<int32_t> ids;
    std::string note;
    const std::string e = spec::read_draft_vocab(path, given, g.vocab, g.vocab, 16, ids, note);
    if (!e.empty()) {
        if (given) {
            err = "--draft-vocab " + path + ": " + e;
            return false;
        }
        log::warn("mistral5", "draft vocab %s ignored: %s", path.c_str(), e.c_str());
        ids.clear();
    } else if (!note.empty()) {
        log::warn("mistral5", "draft vocab %s ignored: %s", path.c_str(), note.c_str());
    }
    if (ids.empty()) {
        log::info("mistral5", "draft head: the whole vocabulary (%d rows)", g.vocab);
        return true;
    }
    const int D = (int) ids.size();
    if (D <= 0 || D >= g.vocab) {
        log::info("mistral5", "draft head: the whole vocabulary (%d rows)", g.vocab);
        return true;
    }
    if (!alloc(draft_map_d, (size_t) D, err)) return false;
    CK(cudaMemcpyAsync(draft_map_d, ids.data(), (size_t) D * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    bool built = false;
    size_t bytes = 0;
    if (head.is_q8) {
        const size_t nb = (size_t) head.cols / 32;
        const size_t code_bytes = (size_t) D * (size_t) head.cols, sc_bytes = (size_t) D * nb * 2;
        void* buf = nullptr;
        CK(cudaMalloc(&buf, code_bytes + sc_bytes));
        allocs.push_back(buf);
        gather_rows_bytes(head.q8_planes, (size_t) head.cols, draft_map_d, buf, D, (size_t) head.cols, st);
        const uint8_t* scales = static_cast<const uint8_t*>(head.q8_planes) +
                                (size_t) head.rows * (size_t) head.cols;
        gather_rows_bytes(scales, nb * 2, draft_map_d, static_cast<uint8_t*>(buf) + code_bytes, D, nb * 2, st);
        CK(cudaStreamSynchronize(st));
        draft_head = head;
        draft_head.rows = D;
        draft_head.q8_planes = buf;
        draft_head.q8_sc_t = nullptr;
        bytes = code_bytes + sc_bytes;
        built = true;
    } else if (head.is_native && head.nseg == 1) {
        const MatSeg& s = head.seg[0];
        const size_t rb = s.type == kGgmlBf16 ? (size_t) head.cols * 2 : K::iq_row_bytes(s.type, head.cols);
        if (rb > 0) {
            void* buf = nullptr;
            CK(cudaMalloc(&buf, (size_t) D * rb));
            allocs.push_back(buf);
            gather_rows_bytes(s.w, rb, draft_map_d, buf, D, rb, st);
            CK(cudaStreamSynchronize(st));
            draft_head = head;
            draft_head.rows = D;
            draft_head.nseg = 1;
            draft_head.seg[0].w = buf;
            draft_head.seg[0].rows = D;
            draft_head.seg[0].row0 = 0;
            bytes = (size_t) D * rb;
            built = true;
        }
    } else if (!head.is_native && head.bf16) {
        const size_t rb = (size_t) head.cols * 2;
        void* buf = nullptr;
        CK(cudaMalloc(&buf, (size_t) D * rb));
        allocs.push_back(buf);
        gather_rows_bytes(head.bf16, rb, draft_map_d, buf, D, rb, st);
        CK(cudaStreamSynchronize(st));
        draft_head = head;
        draft_head.rows = D;
        draft_head.bf16 = static_cast<const uint16_t*>(buf);
        bytes = (size_t) D * rb;
        built = true;
    }
    if (!built) {
        draft_head = head;
        draft_vocab_rows = g.vocab;
        draft_map_d = nullptr;
        log::warn("mistral5", "draft vocab %s: unsupported head layout; scoring the whole vocabulary", path.c_str());
        return true;
    }
    draft_vocab_rows = D;
    log::info("mistral5", "draft head: %d of %d tokens (%.0f MiB)", D, g.vocab, (double) bytes / 1048576.0);
    return true;
}

bool Engine::Impl::load_vision(std::string& err) {
    const core::Json* tens = mf.meta().get("tensors");
    const core::Json* vt = tens ? tens->get("vision") : nullptr;
    const core::Json* cfg = mf.meta().get("config");
    const core::Json* vc = cfg ? cfg->get("vision_encoder") : nullptr;
    const core::ModelFile::Section* sec = mf.find("vision");
    if (!vt || !vt->is_object() || !vc || !sec) {
        err = "--vision: the pack has no image encoder";
        return false;
    }
    auto num = [&](const char* k) {
        const core::Json* j = vc->get(k);
        return j && j->is_number() ? j->num() : 0.0;
    };
    m5image::Shape s;
    s.layers = (int) num("num_hidden_layers");
    s.width = (int) num("hidden_size");
    s.ff = (int) num("intermediate_size");
    s.heads = (int) num("num_attention_heads");
    s.patch = (int) num("patch_size");
    s.image = (int) num("image_size");
    s.merge = (int) num("spatial_merge_size");
    s.theta = (float) num("rope_theta");
    s.text_width = g.hidden;
    s.text_eps = wd.eps;
    img_token = (int32_t) num("image_token_id");
    img_break = (int32_t) num("image_break_token_id");
    img_end = (int32_t) num("image_end_token_id");
    if (s.layers <= 0 || s.width <= 0 || s.width % 256 != 0 || s.ff <= 0 || s.heads <= 0 || s.width % s.heads != 0 ||
        s.width / s.heads != 128 || s.patch <= 0 || s.image <= 0 || s.merge != 2) {
        err = "vision: unsupported or malformed vision_encoder shape";
        return false;
    }
    if (img_token < 0 || img_token >= g.vocab || img_break < 0 || img_break >= g.vocab || img_end < 0 || img_end >= g.vocab) {
        err = "vision: image token id is out of vocab range";
        return false;
    }
    std::vector<m5image::Tensor> list;
    for (const auto& [name, t] : vt->members) {
        const core::Json *dt = t.get("dtype"), *off = t.get("offset"), *by = t.get("bytes");
        if (!dt || !off || !by) {
            err = "tensor " + name + " has no dtype, offset or bytes";
            return false;
        }
        list.push_back({name, dt->s, sec->offset + (uint64_t) off->i64(), (uint64_t) by->i64()});
    }
    if (!vis.stage(opt.pack, s, list, err)) {
        err = "vision: " + err;
        return false;
    }
    opt.vram_reserve += vis.region_bytes();
    vis_on = true;
    log::info("mistral5", "image encoder: %.2f GiB staged, a picture takes %.2f GiB of the card", vis.weights_bytes() / 1073741824.0,
              vis.region_bytes() / 1073741824.0);
    return true;
}

bool Engine::Impl::load_experts(std::string& err) {
    const core::Json* ex = mf.meta().get("experts");
    const core::Json* blocks = ex ? ex->get("blocks") : nullptr;
    const core::Json* fmt = ex ? ex->get("format") : nullptr;
    if (!blocks || !blocks->is_array()) {
        err = "the pack's meta has no experts.blocks";
        return false;
    }
    native_iq = fmt && fmt->is_string() && fmt->s == "iq_native";
    const int file_eblocks = (int) blocks->items.size();
    block_blob.clear();
    block_off.clear();
    native_gpu.clear();
    native_cpu.clear();
    const core::ModelFile::Section* sec = mf.find("experts");
    if (!sec) {
        err = "the pack has no experts section";
        return false;
    }
    if (native_iq) {
        const core::Json* bbs = ex->get("block_bytes");
        const core::Json* uts = ex->get("up_types");
        const core::Json* dts = ex->get("down_types");
        if (!bbs || !bbs->is_array() || !uts || !uts->is_array() || !dts || !dts->is_array() ||
            (int) bbs->items.size() != file_eblocks || (int) uts->items.size() != file_eblocks ||
            (int) dts->items.size() != file_eblocks) {
            err = "the native IQ experts meta needs block_bytes, up_types and down_types for every block";
            return false;
        }
        size_t off = 0;
        for (int l = 0; l < file_eblocks; ++l) {
            const uint64_t nb = (uint64_t) bbs->items[(size_t) l].i64();
            const int ut = (int) uts->items[(size_t) l].i64();
            const int dt = (int) dts->items[(size_t) l].i64();
            if (nb == 0 || !K::native_expert_supported(ut, dt, ed.latent, ed.ffn)) {
                err = "native IQ expert block " + std::to_string(l) + " has unsupported types " + std::to_string(ut) +
                      "/" + std::to_string(dt);
                return false;
            }
            K::NativeExpertLayout L = K::native_expert_layout(ut, dt, ed.latent, ed.ffn);
            K::native_expert_gateless(L, ed.clamp);
            K::cpu::NativeFmt cf;
            std::string ferr;
            if (!K::cpu::native_fmt(ut, dt, ed.latent, ed.ffn, cf, ferr)) {
                err = "native IQ expert block " + std::to_string(l) + ": " + ferr;
                return false;
            }
            K::cpu::native_fmt_gateless(cf, ed.clamp);
            if (L.bytes != nb || cf.bytes != nb) {
                err = "native IQ expert block " + std::to_string(l) + " is " + std::to_string(L.bytes) + " / " +
                      std::to_string(cf.bytes) + " bytes, the pack's layout says " + std::to_string(nb);
                return false;
            }
            block_blob.push_back((size_t) nb);
            block_off.push_back(off);
            native_gpu.push_back(L);
            native_cpu.push_back(cf);
            off += (size_t) nb * kExperts;
        }
        blob = 0;
        for (size_t nb : block_blob) blob = std::max(blob, nb);
        if (sec->bytes != (uint64_t) off) {
            err = "the native experts section holds " + std::to_string(sec->bytes) + " bytes, expected " +
                  std::to_string(off);
            return false;
        }
    } else {
        const core::Json* bb = ex ? ex->get("blob_bytes") : nullptr;
        if (!bb) {
            err = "the pack's meta has no experts.blob_bytes";
            return false;
        }
        blob = expert_blob_bytes(ed);
        if ((uint64_t) bb->i64() != blob) {
            err = "expert blob is " + std::to_string(bb->i64()) + " bytes, expected " + std::to_string(blob);
            return false;
        }
        if (sec->bytes != (uint64_t) file_eblocks * kExperts * blob) {
            err = "the experts section does not hold " + std::to_string(file_eblocks) + " blocks of 512 blobs";
            return false;
        }
        size_t off = 0;
        for (int l = 0; l < file_eblocks; ++l) {
            block_blob.push_back(blob);
            block_off.push_back(off);
            off += blob * kExperts;
        }
    }
    std::map<std::string, int> at;
    for (int i = 0; i < file_eblocks; ++i) at[blocks->items[(size_t) i].s] = i;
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
    for (cudaEvent_t* ev : {&ready[0], &ready[1], &used[0], &used[1], &ids_ev, &lat_ev, &lat_done, &moe_done_ev, &adapt_done_ev, &adapt_d2h_ev})
        CK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));

    CK(cudaMalloc((void**) &staging, (size_t) kStreamSlots * blob));
    allocs.push_back((void*) staging);
    {
        ring_ptr.clear();
        for (int i = 0; i < kStreamSlots; ++i) ring_ptr.push_back(staging + (size_t) i * blob);
        CK(cudaMalloc((void**) &slot_tab, kRingMax * sizeof(void*)));
        allocs.push_back((void*) slot_tab);
        CK(cudaMemcpy((void*) slot_tab, ring_ptr.data(), kStreamSlots * sizeof(void*), cudaMemcpyHostToDevice));
        for (cudaEvent_t& ev : s_copied) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        for (cudaEvent_t& ev : s_free) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        for (cudaEvent_t& ev : s_dma) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&p_ids_ev, cudaEventDisableTiming));
    }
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
    if (native_iq) {
        const size_t max_pairs = (size_t) kChunk * (size_t) g.top_k;
        size_t scratch = 0;
        for (int l = 0; l < n_eblocks; ++l)
            scratch = std::max(scratch, K::native_expert_fused_scratch_bytes(native_gpu[(size_t) l], (int64_t) max_pairs));
        if (cudaMalloc(&native_scratch, std::max<size_t>(scratch, 1)) != cudaSuccess) {
            err = "out of VRAM allocating native expert scratch";
            return false;
        }
        allocs.push_back(native_scratch);
        const size_t act_bytes = (size_t) kChunk * (size_t) (g.latent / 32) * 36;
        if (cudaMalloc((void**) &native_act_q8, act_bytes) != cudaSuccess) {
            err = "out of VRAM allocating native expert activations";
            return false;
        }
        allocs.push_back(native_act_q8);
        CK(cudaMalloc((void**) &nat_grp_ptr_d, max_pairs * sizeof(uint64_t)));
        allocs.push_back(nat_grp_ptr_d);
        CK(cudaMalloc((void**) &nat_grp_start_d, (max_pairs + 1) * sizeof(int32_t)));
        allocs.push_back(nat_grp_start_d);
        CK(cudaMalloc((void**) &nat_ent_tok_d, max_pairs * sizeof(int32_t)));
        allocs.push_back(nat_ent_tok_d);
        CK(cudaMalloc((void**) &nat_ent_dst_d, max_pairs * sizeof(int32_t)));
        allocs.push_back(nat_ent_dst_d);
        CK(cudaMalloc((void**) &nat_ent_pair_d, max_pairs * sizeof(int32_t)));
        allocs.push_back(nat_ent_pair_d);
        CK(cudaMalloc((void**) &nat_ng_d, sizeof(int32_t)));
        allocs.push_back(nat_ng_d);
        nat_max_pairs = (int) max_pairs;
        const size_t raw_slot = max_pairs * sizeof(uint64_t) + (max_pairs + 1) * sizeof(int32_t) +
                                3 * max_pairs * sizeof(int32_t) + sizeof(int32_t);
        nat_slot_bytes = (raw_slot + 63) & ~(size_t) 63;
        CK(cudaHostAlloc((void**) &nat_ring_h, (size_t) kNatRing * nat_slot_bytes, cudaHostAllocPortable));
        host_allocs.push_back(nat_ring_h);
        nat_ev.assign(kNatRing, nullptr);
        nat_ev_set.assign(kNatRing, 0);
        for (int i = 0; i < kNatRing; ++i) CK(cudaEventCreateWithFlags(&nat_ev[(size_t) i], cudaEventDisableTiming));
    }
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

    // Experts in regular host RAM; --resident-experts keeps a per-expert RAM cache and maps the rest.
    const core::FileRange erange = mf.range("experts");
    const size_t total_exp = (size_t) n_eblocks * kExperts;
    host_experts.assign((size_t) n_eblocks, {});
    exp_src.assign(total_exp, nullptr);
    exp_mapped.assign(total_exp, 0);
    exp_direct.assign(total_exp, 0);
    arena_slot.assign(total_exp, -1);
    if (!opt.resident_experts)
        for (int e = 0; e < n_eblocks; ++e)
            if (!copy_host_block(erange, e, block_off[(size_t) e], block_blob[(size_t) e] * kExperts, err)) return false;

    std::string perr;
    std::string src = opt.profile;
    uint64_t sz = 0;
    if (!opt.profile_save.empty() && platform::file_size(opt.profile_save, sz) && sz > 0) src = opt.profile_save;
    if (src.empty()) {
        const std::string root = platform::install_root();
        const std::string shipped = root + "/data/profiles/mistral5-72x512.prof";
        uint64_t sb = 0;
        if (!root.empty() && platform::file_size(shipped, sb) && sb > 0) src = shipped;
    }
    int64_t prof_slots = 0;
    if (!src.empty()) {
        const core::FileRange prange(src);
        bool ok = core::read_expert_profile(prange, n_eblocks, kExperts, prior, prof_slots, perr);
        if (!ok && n_eblocks != file_eblocks)
            ok = core::read_expert_profile(prange, file_eblocks, kExperts, prior, prof_slots, perr);
        if (ok) log::info("mistral5", "expert profile: %s (%zu ranked pairs)", src.c_str(), prior.size());
        else {
            log::warn("mistral5", "profile %s not used: %s", src.c_str(), perr.c_str());
            prior.clear();
        }
    }
    // Default placement ranks each block's experts by router bias (descending, id ties); a profile ranks each block's
    // experts in the order it lists them and bias order fills the remaining ranks. Ranks are interleaved across blocks
    // so every block's hottest experts are placed before any block's deeper ranks.
    std::vector<std::vector<int>> bias_rank((size_t) n_eblocks);
    for (int l = 0; l < n_eblocks; ++l) {
        const std::vector<float>* bh = nullptr;
        for (const BlockW& b : B)
            if (b.expert_block == l) {
                bh = &b.bias_host;
                break;
            }
        if (has_mtp && l == mtp.expert_block) bh = &mtp.bias_host;
        if (!bh || (int) bh->size() != kExperts) {
            for (int e = 0; e < kExperts; ++e) bias_rank[(size_t) l].push_back(e);
            continue;
        }
        bias_rank[(size_t) l].resize(kExperts);
        for (int e = 0; e < kExperts; ++e) bias_rank[(size_t) l][(size_t) e] = e;
        std::stable_sort(bias_rank[(size_t) l].begin(), bias_rank[(size_t) l].end(), [&](int x, int y) {
            return (*bh)[(size_t) x] > (*bh)[(size_t) y];
        });
    }
    const std::vector<int> order = plan_expert_order(n_eblocks, kExperts, prior, bias_rank);

    // VRAM slots sized from remaining free memory. Each chosen expert gets a compact aligned span of its own block size;
    // the MTP block's larger stride pads neither trunk nor MTP slots. When prompt parts are planned, the last slots share
    // their bytes with the part workspace until a long prompt evicts them and reuse that region.
    const PartLayout play = part_plan_cap >= kPartMin
                                ? part_layout((size_t) part_plan_cap, (size_t) g.hidden, (size_t) g.latent,
                                              (size_t) ed.ffn, g.streams, g.top_k, native_iq)
                                : PartLayout{};
    const size_t part_ws = play.total;
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t room = free_b > opt.vram_reserve ? free_b - opt.vram_reserve : 0;
    std::vector<size_t> raw_bytes(total_exp);
    for (int l = 0; l < n_eblocks; ++l)
        for (int e = 0; e < kExperts; ++e) raw_bytes[(size_t) l * kExperts + (size_t) e] = block_blob[(size_t) l];
    const CompactSlots slot_plan = plan_compact_slots(order, raw_bytes, room);
    n_slots = (int) slot_plan.ids.size();
    slot_off = slot_plan.off;
    slot_cap = slot_plan.cap;
    slot_bytes = slot_plan.total;
    n_slots_base = n_slots;
    size_t slots_alloc = slot_bytes;
    if (part_ws > 0) {
        if (slot_bytes >= part_ws) {
            int k = n_slots;
            while (k > 0) {
                --k;
                if (slot_bytes - slot_off[(size_t) k] >= part_ws) {
                    n_slots_base = k;
                    part_hole_off = slot_off[(size_t) k];
                    part_hole_bytes = slot_bytes - part_hole_off;
                    break;
                }
            }
        } else {
            n_slots_base = 0;
            part_hole_off = 0;
            part_hole_bytes = slots_alloc = part_ws;
        }
    }
    if (slots_alloc > 0) CK(cudaMalloc(&slots, slots_alloc));
    lend_n = part_ws > 0 && n_slots_base > 0 ? std::min(kLendMax, n_slots_base / 4) : 0;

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

    for (int s = 0; s < n_slots; ++s) {
        const int id = slot_plan.ids[(size_t) s];
        tab_host[(size_t) id] = slot_ptr(s);
        resident[(size_t) id] = 1;
        slot_of_exp[(size_t) id] = s;
        exp_in_slot[s] = id;
        ++block_res_cnt[(size_t) (id / kExperts)];
    }
    if (opt.resident_experts && !place_host_experts(erange, order, err)) return false;

    // Upload initial resident experts via pinned bounce buffer.
    for (int s = 0; s < n_slots; s += kStageHalf) {
        const int cnt = std::min(kStageHalf, n_slots - s);
        for (int i = 0; i < cnt; ++i) {
            const int id = slot_plan.ids[(size_t) (s + i)];
            const size_t copy_sz = block_size_of(id);
            uint8_t* to = dma_bounce_h + (size_t) i * blob;
            if (exp_mapped[(size_t) id]) {
                if (!core::read_range_at(erange, (uint64_t) block_file_off(id), to, copy_sz, err)) return false;
            } else {
                std::memcpy(to, exp_src[(size_t) id], copy_sz);
            }
        }
        for (int i = 0; i < cnt; ++i) {
            const int id = slot_plan.ids[(size_t) (s + i)];
            CK(cudaMemcpyAsync(slot_ptr(s + i), dma_bounce_h + (size_t) i * blob, block_size_of(id),
                               cudaMemcpyHostToDevice, st));
        }
        CK(cudaStreamSynchronize(st));
    }
    CK(cudaMemcpyAsync((void*) dev_tabs, tab_host.data(), total_exp * sizeof(void*), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    host_pinned.assign((size_t) n_eblocks, 0);
    int n_pinned = 0, n_copies = 0;
    for (int e = 0; e < n_eblocks; ++e) {
        if (host_experts[(size_t) e].empty()) continue;
        ++n_copies;
        if (cudaHostRegister(host_experts[(size_t) e].data(), host_experts[(size_t) e].size(), cudaHostRegisterPortable) == cudaSuccess) {
            host_pinned[(size_t) e] = 1;
            for (int i = 0; i < kExperts; ++i) exp_direct[(size_t) e * kExperts + i] = 1;
            ++n_pinned;
        } else {
            (void) cudaGetLastError();
        }
    }
    if (n_copies > 0) log::info("mistral5", "expert RAM copy: %d of %d blocks page-locked", n_pinned, n_copies);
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
    {
        const core::Json* exm = meta.get("experts");
        const core::Json* fmt = exm ? exm->get("format") : nullptr;
        D.native_iq = fmt && fmt->is_string() && fmt->s == "iq_native";
    }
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
    D.draft_head = D.head;
    D.draft_vocab_rows = g.vocab;
    if (D.has_mtp) {
        std::string e;
        if (!D.load_mtp(e)) {
            log::warn("mistral5", "drafter off: %s", e.c_str());
            D.has_mtp = false;
        } else if (!D.load_draft_head(e)) {
            err = o.pack + ": " + e;
            return false;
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
    if (D.native_dense) {
        D.mmq_ctx = std::make_unique<basalt::prefill::mmq::Context>();
        const int max_cols = std::max(1, D.native_max_cols);
        const size_t q8_bytes = (size_t) kMaxWindow * (size_t) max_cols / 32 * 36;
        CK(cudaMalloc(&D.dense_q8_1, q8_bytes));
        D.allocs.push_back(D.dense_q8_1);
        const size_t mmq_bytes = basalt::prefill::mmq::q8_bytes(R, max_cols);
        CK(cudaMalloc(&D.dense_mmq_act, mmq_bytes));
        D.allocs.push_back(D.dense_mmq_act);
        const size_t stage_rows = std::max<size_t>(1, D.native_stage_rows);
        CK(cudaMalloc(&D.dense_native_tmp, (size_t) kMaxWindow * stage_rows * sizeof(float)));
        // A single raw matrix loads only through linear_mat (direct layout); joined parts need the staging buffer.
        D.allocs.push_back(D.dense_native_tmp);
        CK(cudaMalloc((void**) &D.dense_mmq_bounds, 2 * (size_t) (R + 1) * sizeof(int32_t)));
        D.allocs.push_back(D.dense_mmq_bounds);
        std::vector<int32_t> bounds(2 * (size_t) (R + 1), 0);
        for (int n = 1; n <= R; ++n) {
            bounds[(size_t) 2 * n] = 0;
            bounds[(size_t) 2 * n + 1] = n;
        }
        CK(cudaMemcpyAsync(D.dense_mmq_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice, D.st));
        CK(cudaMalloc((void**) &D.dense_mmq_ident, (size_t) R * sizeof(int32_t)));
        D.allocs.push_back(D.dense_mmq_ident);
        basalt::prefill::mmq::iota(D.dense_mmq_ident, R, D.st);
        CK(cudaStreamSynchronize(D.st));
    }
    {
        int rows = o.prefill_rows > 0 ? o.prefill_rows : kPartAuto;
        rows = (int) std::min<int64_t>(rows, o.max_ctx);
        if (rows >= kPartMin) {
            D.part_plan_rows = rows;
            D.part_plan_cap = (rows + kChunk - 1) / kChunk * kChunk;
        }
    }
    if (o.vision && !D.load_vision(err)) return false;   // before the slots: an encode's buffers come out of the reserve
    if (!D.load_experts(err)) return false;
    D.mtp_on = D.has_mtp && D.mtp.expert_block >= 0;
    CK(cudaHostAlloc((void**) &D.embd_out_h, (size_t) R * H * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable));
    D.host_allocs.push_back(D.embd_out_h);
    CK(cudaHostGetDevicePointer((void**) &D.embd_out_d, (void*) D.embd_out_h, 0));
    CK(cudaHostAlloc((void**) &D.pin_pick, kMaxWindow * sizeof(int32_t), cudaHostAllocPortable));
    D.host_allocs.push_back(D.pin_pick);
    CK(cudaStreamSynchronize(D.st));
    // Capture the decode windows the active speculative depth uses, so a first verify window runs its graphs directly,
    // and load the prompt MMQ tiles of the dense formats this pack carries.
    try {
        if (D.mtp_on) {
            const int top = std::min(o.spec, kMaxWindow);
            D.build_decode_graphs(1, false);
            if (top > 1) D.build_decode_graphs(top, true);
            for (int n = 1; n <= top; ++n) D.build_mtp_graphs(n, false);
            D.build_mtp_graphs(1, true);
        } else {
            D.build_decode_graphs(1, false);
        }
        if (basalt::prefill::mmq::built())
            for (int ty : D.native_dense_types)
                if (basalt::prefill::mmq::supported(ty)) {
                    basalt::prefill::mmq::load(ty, 128);
                    basalt::prefill::mmq::load(ty, 1);
                }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    log::info("mistral5", "trunk %s, experts: %d of %d in VRAM (%.2f GiB, %.0f KiB avg slot), cpu pool %dT, kv %s %.2f GiB, drafter %s",
              D.head.is_native ? "native" : (D.head.is_q8 ? "Q8_0" : "BF16"), D.n_slots, D.n_eblocks * kExperts,
              (double) D.slot_bytes / (1 << 30), D.n_slots > 0 ? (double) D.slot_bytes / (double) D.n_slots / 1024.0 : 0.0,
              D.cpu_pool->threads(), o.kv_int8 ? "int8" : "bf16", (double) kv_bytes() / (1 << 30), D.mtp_on ? "on" : "off");
    return true;
}

// ------------------------------------------------------------------------------------------------------ forward

void Engine::Impl::embed_row(int32_t token, float* dst) const {
    const int H = g.hidden;
    if (embd_is_q8) {
        const size_t nblk = (size_t) (H / 32);
        const uint8_t* src = embd_host.data() + (size_t) token * nblk * 34;
        for (size_t b = 0; b < nblk; ++b) {
            const uint8_t* blk = src + b * 34;
            uint16_t d16;
            std::memcpy(&d16, blk, 2);
            const float d = fp16_to_f32(d16);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            float* o = dst + b * 32;
            for (int i = 0; i < 32; ++i) o[i] = bf16r((float) qs[i] * d);
        }
    } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embd_host.data()) + (size_t) token * H;
        for (int i = 0; i < H; ++i) dst[i] = bf16_to_f32(src[i]);
    }
}

// `tokens` inside the image block's placeholder ids take the block's rows instead of embeddings
void Engine::Impl::gather_embed(const int32_t* tokens, int n, bool to_dev) {
    const int H = g.hidden;
    const uintptr_t p = reinterpret_cast<uintptr_t>(tokens);
    const uintptr_t base = reinterpret_cast<uintptr_t>(ext_tok.data());
    const uintptr_t end = base + ext_tok.size() * sizeof(int32_t);
    if (ext_rows && !ext_tok.empty() && p >= base && p < end) {
        const size_t ext_idx = (size_t) (tokens - ext_tok.data());
        if (ext_idx + (size_t) n <= ext_tok.size()) {
            const float* src = ext_rows + ext_idx * H;
            for (size_t i = 0; i < (size_t) n * H; ++i) embd_out_h[i] = bf16r(src[i]);
        } else {
            for (int t = 0; t < n; ++t) embed_row(tokens[t], embd_out_h + (size_t) t * H);
        }
    } else {
        for (int t = 0; t < n; ++t) embed_row(tokens[t], embd_out_h + (size_t) t * H);
    }
    if (to_dev) {
        CKT(cudaMemcpyAsync(x, embd_out_h, (size_t) n * H * sizeof(float), cudaMemcpyHostToDevice, st));
    } else {
        std::atomic_thread_fence(std::memory_order_release);
    }
}

void Engine::Impl::ensure_mmq(int type, int rows) {
    if (!mmq_ctx) mmq_ctx = std::make_unique<basalt::prefill::mmq::Context>();
    if (!mmq_loaded.emplace(type, rows).second) return;
    if (!basalt::prefill::mmq::fits(type, rows))
        throw std::runtime_error("mistral5: MMQ has no tile for dense type " + std::to_string(type) + " with " +
                                 std::to_string(rows) + " rows");
    basalt::prefill::mmq::load(type, rows);
}

void Engine::Impl::linear_native_range(const MatW& w, int row_lo, int row_hi, const float* in, int n, float* out,
                                       int ld_out, int dst_col0, bool* q8_ready) {
    if (!w.is_native || row_hi <= row_lo || n <= 0) return;
    const bool prompt = n > kMaxWindow;
    bool q_ready = q8_ready && *q8_ready;
    int last_mmq_type = -1;
    for (int i = 0; i < w.nseg;) {
        const MatSeg& s = w.seg[i];
        if (s.row0 + s.rows <= row_lo || s.row0 >= row_hi) {
            ++i;
            continue;
        }
        if (s.row0 < row_lo || s.row0 + s.rows > row_hi) {
            throw std::runtime_error("mistral5: native dense segment does not align with a joined part");
        }
        // Adjacent same-format slices are contiguous rows (every loaded slice is 256-byte aligned): one product.
        int nrows = s.rows, j = i + 1;
        const size_t rb = s.type == kGgmlBf16 ? (size_t) w.cols * 2 : K::iq_row_bytes(s.type, w.cols);
        while (j < w.nseg) {
            const MatSeg& t = w.seg[j];
            if (t.type != s.type || t.row0 != s.row0 + nrows || t.row0 + t.rows > row_hi) break;
            if ((const uint8_t*) t.w != (const uint8_t*) s.w + (size_t) nrows * rb) break;
            if (prompt && s.type != kGgmlBf16 &&
                (!basalt::prefill::mmq::built() || !basalt::prefill::mmq::supported(s.type) ||
                 !basalt::prefill::mmq::fits(s.type, nrows + t.rows)))
                break;
            nrows += t.rows;
            ++j;
        }
        const int col = dst_col0 + (s.row0 - row_lo);
        float* seg_dst = out + col;
        if (s.type == kGgmlBf16) {
            if (!prompt)
                K::bf16_gemv_fp32_mmvf_multi(in, w.cols, (const uint16_t*) s.w, seg_dst, ld_out, w.cols, nrows, n, st);
            else
                bf16_linear_strided(in, (const uint16_t*) s.w, seg_dst, n, w.cols, nrows, ld_out, false, st);
            i = j;
            continue;
        }
        if (!prompt) {
            if (!q_ready) {
                K::quantize_q8_1_rows(in, n, w.cols, dense_q8_1, st, false);
                q_ready = true;
                if (q8_ready) *q8_ready = true;
            }
            auto run_quant = [&](float* dst) {
                if (s.type == 14)
                    K::native_mmvq(s.type, s.w, dense_q8_1, dst, w.cols, nrows, n, st);
                else
                    K::iq_mmvq(s.type, s.w, dense_q8_1, dst, w.cols, nrows, n, st);
            };
            if (n == 1 || (ld_out == nrows && col == 0)) {
                run_quant(seg_dst);
            } else {
                run_quant(dense_native_tmp);
                if (cudaMemcpy2DAsync(seg_dst, (size_t) ld_out * sizeof(float), dense_native_tmp,
                                      (size_t) nrows * sizeof(float), (size_t) nrows * sizeof(float), (size_t) n,
                                      cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    throw std::runtime_error("mistral5: native dense output copy failed");
                }
            }
            i = j;
            continue;
        }
        ensure_mmq(s.type, nrows);
        if (s.type != last_mmq_type) {
            basalt::prefill::mmq::quantize(in, nullptr, dense_mmq_act, s.type, w.cols, w.cols, n, st);
            last_mmq_type = s.type;
        }
        basalt::prefill::mmq::Product p;
        p.w = s.w;
        p.type = s.type;
        p.w_rows = nrows;
        p.w_cols = w.cols;
        p.expert_bytes = basalt::prefill::mmq::matrix_bytes(s.type, nrows, w.cols);
        p.n = 1;
        p.xq = dense_mmq_act;
        p.bounds = dense_mmq_bounds + 2 * n;
        p.ids = dense_mmq_ident;
        p.total_rows = n;
        p.max_rows = n;
        p.opt_rows = n;
        p.dst = seg_dst;
        p.ld_dst = ld_out;
        mmq_ctx->run(p, st);
        i = j;
    }
}

void Engine::Impl::linear_mat(const float* in, const MatW& w, float* out, int n, bool round_out) {
    if (w.is_native) {
        linear_native_range(w, 0, w.rows, in, n, out, w.rows, 0);
        if (round_out) round_bf16(out, (int64_t) n * w.rows, st);
        return;
    }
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
    pmark(P_GDP_PROJ);
    if (b.gdp_in.all.is_native) {
        if (n == 1) {
            const int total = b.gdp_in.all.rows;
            linear_native_range(b.gdp_in.all, 0, total, in, 1, gdp_fuse, total, 0);
            round_bf16(gdp_fuse, total, st);
            qkv_p = gdp_fuse;
            z_p = gdp_fuse + C;
            db_p = gdp_fuse + C + Z;
        } else {
            bool q8_done = false;
            linear_native_range(b.gdp_in.all, b.gdp_in.part_row0[0], b.gdp_in.part_row0[0] + b.gdp_in.part_rows[0],
                                in, n, qkv, C, 0, &q8_done);
            round_bf16(qkv, (int64_t) n * C, st);
            linear_native_range(b.gdp_in.all, b.gdp_in.part_row0[1], b.gdp_in.part_row0[1] + b.gdp_in.part_rows[1],
                                in, n, z, Z, 0, &q8_done);
            round_bf16(z, (int64_t) n * Z, st);
            linear_native_range(b.gdp_in.all, b.gdp_in.part_row0[2], b.gdp_in.part_row0[2] + b.gdp_in.part_rows[2],
                                in, n, db, DB, 0, &q8_done);
            round_bf16(db, (int64_t) n * DB, st);
        }
    } else if (n == 1) {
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
    pmark(P_GDP_RECUR);
    gdp_conv(gd, qkv_p, b.conv, b.hist, b.hist, n, cv, n, st);
    gdp_recur(gd, cv, db_p, z_p, b.a_log, b.dt_bias, b.o_norm, b.state, b.state, n, go, n, st);
    pmark(P_GDP_OUT);
    linear_mat(go, b.wo, upd, n, true);
}

void Engine::Impl::attn_mixer_pre(BlockW& b, const float* in, int n) {
    const int H = g.hidden, QD = g.attn_heads * g.attn_dim;
    float* iw_p = iw;
    pmark(P_ATT_PROJ);
    if (b.attn_in.all.is_native) {
        const int total = b.attn_in.all.rows;
        if (n == 1) {
            linear_native_range(b.attn_in.all, 0, total, in, 1, attn_fuse, total, 0);
            round_bf16(attn_fuse, total, st);
            iw_p = attn_fuse + QD + 2 * g.attn_dim;
        } else {
            float* const dsts[5] = {q, k, v, iw, ik};
            const int lds[5] = {QD, g.attn_dim, g.attn_dim, g.index_heads, g.index_dim};
            bool q8_done = false;
            for (int i = 0; i < 5; ++i) {
                const int r0 = b.attn_in.part_row0[i], nr = b.attn_in.part_rows[i];
                linear_native_range(b.attn_in.all, r0, r0 + nr, in, n, dsts[i], lds[i], 0, &q8_done);
                round_bf16(dsts[i], (int64_t) n * lds[i], st);
            }
            iw_p = iw;
        }
    } else if (n == 1) {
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
    pmark(P_ATT_INDEX);
    if (opt.kv_int8) kv_store_int8(k_p, v_p, b.kq, b.ksc, b.vq, b.vsc, (int) pos, n, g.attn_dim, st);
    else kv_store(k_p, v_p, b.kc, b.vc, (int) pos, n, g.attn_dim, st);
    index_k_write(ixd, ik_p, b.ik_ln_w, b.ik_ln_b, b.kcodes, b.kscale, (int) pos, n, st);
    for (int t0 = 0; t0 < n; t0 += idx_rows) {
        const int nt = std::min(idx_rows, n - t0);
        index_topk(ixd, q8 + (size_t) t0 * IQ, wq8 + (size_t) t0 * g.index_heads, b.kcodes, b.kscale, (int) pos + t0, nt, idx_ws,
                   opt.max_ctx, idx + (size_t) t0 * g.index_topk, st);
    }
    pmark(P_ATT_MQA);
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
    pmark(P_ATT_OUT);
    linear_mat(att, b.ao, upd, n, true);
}

void Engine::Impl::attn_mixer(BlockW& b, const float* in, int n, int64_t pos) {
    attn_mixer_pre(b, in, n);
    attn_mixer_pos(b, n, pos);
    attn_mixer_post(b, n);
}

// MTP cache catch-up: the drafter's K/V and indexer-key entries only, without the attention query, top-k, MQA or output
// projection the block itself would discard. The per-part projections and the stores are the attention block's.
void Engine::Impl::mtp_kv_update(BlockW& b, const float* in, int n, int64_t pos) {
    const int H = g.hidden, QD = g.attn_heads * g.attn_dim, D = g.attn_dim;
    if (b.attn_in.all.is_native) {
        bool q8_done = false;
        const int parts[3] = {1, 2, 4};
        float* dsts[3] = {k, v, ik};
        const int lds[3] = {D, D, g.index_dim};
        for (int i = 0; i < 3; ++i) {
            const int r0 = b.attn_in.part_row0[parts[i]], nr = b.attn_in.part_rows[parts[i]];
            linear_native_range(b.attn_in.all, r0, r0 + nr, in, n, dsts[i], lds[i], 0, &q8_done);
            round_bf16(dsts[i], (int64_t) n * lds[i], st);
        }
    } else if (b.attn_in.all.is_q8) {
        const int8_t* codes = static_cast<const int8_t*>(b.attn_in.all.q8_planes);
        if (n <= kMaxWindow) {
            q8_quantize_sm86(in, x_q8_1, H, n, st);
            Q8Seg5 seg;
            seg.n = 3;
            const int parts[3] = {1, 2, 4};
            float* dsts[3] = {k, v, ik};
            for (int i = 0; i < 3; ++i) {
                seg.row0[i] = b.attn_in.part_row0[parts[i]];
                seg.n_out[i] = b.attn_in.part_rows[parts[i]];
                seg.y[i] = dsts[i];
            }
            q8_gemv_sm86_segments(b.attn_in.all.q8_planes, b.attn_in.all.rows, seg, x_q8_1, H, n,
                                  Q8Epilogue::Bf16, g.clamp, st);
        } else {
            PQ8::quantize(in, n, H, H, pq8_act, st);
            const PQ8::Segment segs[3] = {
                {codes + (size_t) b.attn_in.part_row0[1] * H, D, b.attn_in.part_sc_t[1], k, D},
                {codes + (size_t) b.attn_in.part_row0[2] * H, D, b.attn_in.part_sc_t[2], v, D},
                {codes + (size_t) b.attn_in.part_row0[4] * H, g.index_dim, b.attn_in.part_sc_t[4], ik, g.index_dim},
            };
            PQ8::gemm_segmented(segs, 3, H, pq8_act, n, PQ8::Epilogue::Store, st);
        }
        round_bf16(k, (int64_t) n * D, st);
        round_bf16(v, (int64_t) n * D, st);
        round_bf16(ik, (int64_t) n * g.index_dim, st);
    } else {
        const uint16_t* wq = b.attn_in.all.bf16;
        const uint16_t* wk = wq + (size_t) QD * H;
        const uint16_t* wv = wk + (size_t) D * H;
        const uint16_t* wik = wv + (size_t) (D + g.index_heads) * H;
        if (n <= kMaxWindow) {
            K::bf16_gemv_fp32_mmvf_pair(in, H, wk, k, D, D, wv, v, D, D, H, n, st);
            K::bf16_gemv_fp32_mmvf_multi(in, H, wik, ik, g.index_dim, H, g.index_dim, n, st);
            round_bf16(k, (int64_t) n * D, st);
            round_bf16(v, (int64_t) n * D, st);
            round_bf16(ik, (int64_t) n * g.index_dim, st);
        } else {
            bf16_linear(in, wk, k, n, H, D, true, st);
            bf16_linear(in, wv, v, n, H, D, true, st);
            bf16_linear(in, wik, ik, n, H, g.index_dim, true, st);
        }
    }
    if (opt.kv_int8) kv_store_int8(k, v, b.kq, b.ksc, b.vq, b.vsc, (int) pos, n, D, st);
    else kv_store(k, v, b.kc, b.vc, (int) pos, n, D, st);
    index_k_write(ixd, ik, b.ik_ln_w, b.ik_ln_b, b.kcodes, b.kscale, (int) pos, n, st);
}

void Engine::Impl::dense_ffn(BlockW& b, const float* in, int n) {
    pmark(P_DENSE);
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

bool Engine::Impl::copy_host_block(const core::FileRange& erange, int e, uint64_t file_off, size_t bytes,
                                   std::string& err) {
    host_experts[(size_t) e].resize(bytes);
    uint8_t* p = host_experts[(size_t) e].data();
    if (!core::read_range_at(erange, file_off, p, bytes, err)) return false;
    for (int i = 0; i < kExperts; ++i)
        exp_src[(size_t) e * kExperts + i] = p + (size_t) i * block_blob[(size_t) e];
    return true;
}

    // --resident-experts: fill a per-expert RAM cache from the budget (skipping experts already in VRAM slots), then map
    // the rest through the file view the RAM guard may give back. The arena stores each chosen expert at its own aligned
    // size and is filled in file-offset order so contiguous ranges read once.
bool Engine::Impl::place_host_experts(const core::FileRange& erange, const std::vector<int>& order,
                                      std::string& err) {
    constexpr uint64_t kLoadMargin = 1ull << 30;
    bool known = false;
    const uint64_t budget = platform::ram_budget(&known, false);
    const uint64_t room = !known ? UINT64_MAX : budget > kLoadMargin ? budget - kLoadMargin : 0;
    const size_t total_exp = (size_t) n_eblocks * kExperts;
    arena_slot.assign(total_exp, -1);
    std::vector<size_t> raw_bytes(total_exp);
    for (int l = 0; l < n_eblocks; ++l)
        for (int e = 0; e < kExperts; ++e) raw_bytes[(size_t) l * kExperts + (size_t) e] = block_blob[(size_t) l];
    std::vector<int> candidates;
    candidates.reserve(order.size());
    for (int id : order)
        if (!resident[(size_t) id]) candidates.push_back(id);
    const CompactSlots arena_plan = plan_compact_slots(candidates, raw_bytes, (size_t) std::min<uint64_t>(room, SIZE_MAX));
    std::vector<int> chosen = arena_plan.ids;
    size_t arena_used = arena_plan.total;
    // Keep a RAM copy of the experts that share the tail with prompt parts (the part workspace evicts and later
    // restores them) and of the baseline tail slots a prompt lends, so neither path falls back to the file.
    const int keep_from = std::max(0, n_slots_base - lend_n);
    if (keep_from < n_slots) {
        for (int sl = keep_from; sl < n_slots; ++sl) {
            const int id = exp_in_slot[(size_t) sl];
            if (id < 0 || arena_slot[(size_t) id] >= 0) continue;
            if (std::find(chosen.begin(), chosen.end(), id) != chosen.end()) continue;
            const size_t cap = expert_slot_bytes(raw_bytes[(size_t) id]);
            if (arena_used > room || cap > room - arena_used) continue;
            chosen.push_back(id);
            arena_used += cap;
        }
    }
    std::sort(chosen.begin(), chosen.end());
    if (!chosen.empty()) {
        arena_off.assign(chosen.size() + 1, 0);
        for (size_t i = 0; i < chosen.size(); ++i)
            arena_off[i + 1] = arena_off[i] + expert_slot_bytes(block_size_of(chosen[i]));
        host_arena_bytes = arena_off.back();
        host_arena.reset(new uint8_t[host_arena_bytes]);
        for (size_t i = 0; i < chosen.size(); ++i) {
            const int id = chosen[i];
            const size_t sz = block_size_of(id);
            if (!core::read_range_at(erange, (uint64_t) block_file_off(id), host_arena.get() + arena_off[i], sz, err))
                return false;
        }
        for (size_t i = 0; i < chosen.size(); ++i) {
            exp_src[(size_t) chosen[i]] = host_arena.get() + arena_off[i];
            arena_slot[(size_t) chosen[i]] = (int) i;
        }
    } else {
        arena_off.assign(1, 0);
    }
    bool need_view = false;
    for (size_t id = 0; id < total_exp; ++id)
        if (exp_src[id] == nullptr) { need_view = true; break; }
    if (need_view) {
        std::string merr;
        auto view = platform::MappedFile::open_ro(erange.path, &merr, {erange.offset, erange.bytes});
        if (!view) {
            err = "mistral5: cannot map the experts: " + merr;
            return false;
        }
        experts_view = std::move(*view);
        for (size_t id = 0; id < total_exp; ++id)
            if (exp_src[id] == nullptr) {
                exp_src[id] = experts_view.data() + block_file_off((int) id);
                exp_mapped[id] = 1;
            }
        platform::ram_guard_reclaim_view(experts_view.data(), experts_view.size());
        view_watched = true;
    }
    if (!chosen.empty() &&
        cudaHostRegister(host_arena.get(), host_arena_bytes, cudaHostRegisterPortable) == cudaSuccess) {
        host_arena_pinned = true;
        for (int id : chosen) exp_direct[(size_t) id] = 1;
    } else if (!chosen.empty()) {
        (void) cudaGetLastError();
    }
    size_t n_mapped = 0;
    for (size_t id = 0; id < total_exp; ++id)
        if (exp_mapped[id] && !resident[id]) ++n_mapped;
    log::info("mistral5", "resident experts: %d in VRAM, %zu in RAM (%.2f GiB), %zu offloaded mapped, RAM arena %s",
              n_slots, chosen.size(), (double) host_arena_bytes / (1 << 30), n_mapped,
              host_arena_pinned ? "page-locked" : "pageable");
    return true;
}

void Engine::Impl::commit_adapt_if_ready(bool wait) {
    if (!adapt_inflight && !adapt_d2h_inflight) return;
    if (adapt_inflight) {
        if (!wait && cudaEventQuery(adapt_done_ev) != cudaSuccess) return;
        if (wait) CKT(cudaEventSynchronize(adapt_done_ev));
        for (const PendingSwap& ps : adapt_pending) {
            uint8_t* dst = slot_ptr(ps.cold_slot);
            resident[(size_t) ps.hot_id] = 1;
            slot_of_exp[(size_t) ps.hot_id] = ps.cold_slot;
            exp_in_slot[(size_t) ps.cold_slot] = ps.hot_id;
            tab_host[(size_t) ps.hot_id] = dst;
            ++block_res_cnt[(size_t) (ps.hot_id / kExperts)];
        }
        adapt_inflight = false;
        bool any_d2h = false;
        for (const PendingSwap& ps : adapt_pending)
            if (ps.transfer_arena) {
                CKT(cudaMemcpyAsync(arena_ptr(ps.arena_slot),
                                    staging + (size_t) ps.stage_slot * blob, block_size_of(ps.cold_id),
                                    cudaMemcpyDeviceToHost, copy_st));
                any_d2h = true;
            }
        if (any_d2h) {
            CKT(cudaEventRecord(adapt_d2h_ev, copy_st));
            adapt_d2h_inflight = true;
        }
        const size_t total_exp = (size_t) n_eblocks * kExperts;
        std::memcpy(tab_host_pin, tab_host.data(), total_exp * sizeof(void*));
        CKT(cudaMemcpyAsync((void*) dev_tabs, tab_host_pin, total_exp * sizeof(void*), cudaMemcpyHostToDevice, st));
        if (!any_d2h) {
            adapt_pending.clear();
            return;
        }
    }
    if (adapt_d2h_inflight) {
        if (!wait && cudaEventQuery(adapt_d2h_ev) != cudaSuccess) return;
        if (wait) CKT(cudaEventSynchronize(adapt_d2h_ev));
        for (const PendingSwap& ps : adapt_pending) {
            if (!ps.transfer_arena) continue;
            uint8_t* a = arena_ptr(ps.arena_slot);
            exp_src[(size_t) ps.cold_id] = a;
            exp_mapped[(size_t) ps.cold_id] = 0;
            exp_direct[(size_t) ps.cold_id] = 1;
            arena_slot[(size_t) ps.cold_id] = ps.arena_slot;
            arena_slot[(size_t) ps.hot_id] = -1;
            exp_src[(size_t) ps.hot_id] = nullptr;
        }
        adapt_pending.clear();
        adapt_d2h_inflight = false;
    }
}

void Engine::Impl::adapt_vram_slots(bool warmup) {
    if (!adapt_on || n_slots <= 0) return;
    commit_adapt_if_ready(/*wait=*/false);
    if (adapt_inflight || adapt_d2h_inflight) return;
    const bool arena_mode = host_arena_bytes > 0;
    if (arena_mode && !host_arena_pinned) return;
    const float decay = opt.adapt_decay >= 0.f ? opt.adapt_decay : kAdaptDecay;
    for (float& hv : ema_heat) hv *= decay;

    const int mtp_eb = mtp_on ? mtp.expert_block : -1;
    const int min_per_block = std::min(64, n_slots / std::max(1, n_eblocks));
    const size_t total_exp = (size_t) n_eblocks * kExperts;
    std::vector<std::pair<float, int>> hots, colds, mtp_hots, mtp_colds;
    hots.reserve(256);
    colds.reserve((size_t) n_slots);
    for (size_t id = 0; id < total_exp; ++id) {
        const int eb = (int) (id / kExperts);
        const float h_val = ema_heat[id];
        if (eb == mtp_eb) {
            if (resident[id]) mtp_colds.push_back({h_val, (int) id});
            else if (h_val > kAdaptMtpMinHot && (!arena_mode || arena_slot[id] >= 0) &&
                     ((size_t) id >= part_evicted_mask.size() || !part_evicted_mask[id]))
                mtp_hots.push_back({h_val, (int) id});
            continue;
        }
        if (resident[id]) colds.push_back({h_val, (int) id});
        else if (h_val > kAdaptMinHot && (!arena_mode || arena_slot[id] >= 0) &&
                 ((size_t) id >= part_evicted_mask.size() || !part_evicted_mask[id]))
            hots.push_back({h_val, (int) id});
    }
    const bool have_trunk = !hots.empty() && !colds.empty();
    const bool have_mtp = !mtp_hots.empty() && !mtp_colds.empty();
    if (!have_trunk && !have_mtp) return;

    const int cap = std::min(warmup ? kAdaptWarmupSwaps : kAdaptSteadySwaps, kBounceBlobs);
    const int k_hot = have_trunk ? std::min<int>((int) hots.size(), cap * 4) : 0;
    const int k_cold = have_trunk ? std::min<int>((int) colds.size(), cap * 8) : 0;
    if (have_trunk) {
        std::partial_sort(hots.begin(), hots.begin() + k_hot, hots.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::partial_sort(colds.begin(), colds.begin() + k_cold, colds.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    struct Swap {
        int hot_id;
        int cold_id;
        int cold_slot;
    };
    std::vector<Swap> swaps;
    const int mtp_cap = warmup ? 8 : 4;
    swaps.reserve((size_t) cap + (size_t) mtp_cap);
    // Intra-block MTP cold->hot swaps first (never alters trunk or MTP slot counts).
    if (have_mtp) {
        std::sort(mtp_hots.begin(), mtp_hots.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(mtp_colds.begin(), mtp_colds.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        const size_t lim = std::min({(size_t) mtp_cap, mtp_hots.size(), mtp_colds.size()});
        for (size_t i = 0; i < lim; ++i) {
            if (mtp_hots[i].first <= mtp_colds[i].first * kAdaptColdRatio + kAdaptColdBias - 0.10f) break;
            const int hid = mtp_hots[i].second;
            const int cid = mtp_colds[i].second;
            const int sl = slot_of_exp[(size_t) cid];
            if (sl < 0 || slot_cap_of(sl) < block_size_of(hid)) continue;
            if (arena_mode && arena_slot[(size_t) cid] < 0) {
                const int ah = arena_slot[(size_t) hid];
                if (ah < 0 || arena_cap_of(ah) < block_size_of(cid)) continue;
                if (sl >= n_slots_base - lend_n) continue;
            }
            swaps.push_back({hid, cid, sl});
        }
    }
    const size_t n_mtp_swaps = swaps.size();
    std::vector<int> sim_cnt = block_res_cnt;
    std::vector<uint8_t> cold_used((size_t) k_cold, 0);
    int c_hint = 0;
    for (int hi = 0; hi < k_hot && (int) (swaps.size() - n_mtp_swaps) < cap; ++hi) {
        const float hv = hots[hi].first;
        const int hid = hots[hi].second;
        const int hl = hid / kExperts;
        const int ah = arena_mode ? arena_slot[(size_t) hid] : -1;
        const size_t hsz = block_size_of(hid);
        int picked = -1;
        for (int ci = c_hint; ci < k_cold; ++ci) {
            if (cold_used[ci]) continue;
            const float cold_v = colds[ci].first;
            if (hv <= cold_v * kAdaptColdRatio + kAdaptColdBias) break;
            const int cid = colds[ci].second;
            const int cl = cid / kExperts;
            const int sl = slot_of_exp[(size_t) cid];
            if (sl < 0 || slot_cap_of(sl) < hsz) continue;
            if (arena_mode && arena_slot[(size_t) cid] < 0) {
                if (ah < 0 || arena_cap_of(ah) < block_size_of(cid) || sl >= n_slots_base - lend_n) continue;
            }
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

    adapt_pending.clear();
    adapt_pending.reserve(swaps.size());
    if (arena_mode) {
        CKT(cudaStreamWaitEvent(copy_st, moe_done_ev, 0));
        int stage_idx = 0;
        for (const Swap& sw : swaps) {
            const int hid = sw.hot_id;
            const int cid = sw.cold_id;
            const int sl = sw.cold_slot;
            const int ah = arena_slot[(size_t) hid];
            const int ac = arena_slot[(size_t) cid];
            resident[(size_t) cid] = 0;
            slot_of_exp[(size_t) cid] = -1;
            exp_in_slot[(size_t) sl] = -1;
            tab_host[(size_t) cid] = nullptr;
            --block_res_cnt[(size_t) (cid / kExperts)];
            uint8_t* dst = slot_ptr(sl);
            const uint8_t* hot_src = arena_ptr(ah);
            const size_t hsz = block_size_of(hid), csz = block_size_of(cid);
            if (ac >= 0) {
                CKT(cudaMemcpyAsync(dst, hot_src, hsz, cudaMemcpyHostToDevice, copy_st));
                adapt_pending.push_back({hid, cid, sl, ah, -1, false});
            } else {
                exp_src[(size_t) cid] = experts_view.data() + block_file_off(cid);
                exp_mapped[(size_t) cid] = 1;
                exp_direct[(size_t) cid] = 0;
                const int stg = stage_idx++ % kStreamSlots;
                CKT(cudaMemcpyAsync(staging + (size_t) stg * blob, dst, csz, cudaMemcpyDeviceToDevice, copy_st));
                CKT(cudaMemcpyAsync(dst, hot_src, hsz, cudaMemcpyHostToDevice, copy_st));
                adapt_pending.push_back({hid, cid, sl, ah, stg, true});
            }
        }
    } else {
        const int n_swaps = (int) swaps.size();
        const uint8_t* xfer_src[kBounceBlobs];
        int n_bounce = 0;
        for (int j = 0; j < n_swaps; ++j) {
            const int id = swaps[j].hot_id;
            const uint8_t* src = exp_src[(size_t) id];
            if (exp_direct[(size_t) id]) {
                xfer_src[j] = src;
            } else {
                uint8_t* bd = dma_bounce_h + (size_t) n_bounce * blob;
                std::memcpy(bd, src, block_size_of(id));
                xfer_src[j] = bd;
                ++n_bounce;
            }
        }
        CKT(cudaStreamWaitEvent(copy_st, moe_done_ev, 0));
        for (int j = 0; j < n_swaps; ++j) {
            const Swap& sw = swaps[j];
            const int old_id = sw.cold_id;
            resident[(size_t) old_id] = 0;
            slot_of_exp[(size_t) old_id] = -1;
            exp_in_slot[(size_t) sw.cold_slot] = -1;
            tab_host[(size_t) old_id] = nullptr;
            --block_res_cnt[(size_t) (old_id / kExperts)];
            uint8_t* dst = slot_ptr(sw.cold_slot);
            CKT(cudaMemcpyAsync(dst, xfer_src[j], block_size_of(sw.hot_id), cudaMemcpyHostToDevice, copy_st));
            adapt_pending.push_back({sw.hot_id, old_id, sw.cold_slot, -1, -1, false});
        }
    }
    CKT(cudaEventRecord(adapt_done_ev, copy_st));
    (void) cudaStreamQuery(copy_st);
    adapt_inflight = true;
}

bool Engine::Impl::native_expert_launch(int eb, const ExpertGroup* groups, int ng, const uint8_t* const* ptrs,
                                        int n_tokens) {
    if (ng <= 0) return true;
    if (!native_scratch || !native_act_q8 || !nat_ring_h || ng > nat_max_pairs) return false;
    const K::NativeExpertLayout& L = native_gpu[(size_t) eb];
    const int slot = nat_ring_next;
    nat_ring_next = (nat_ring_next + 1) % kNatRing;
    if (nat_ev_set[(size_t) slot]) CKT(cudaEventSynchronize(nat_ev[(size_t) slot]));
    uint8_t* base = nat_ring_h + (size_t) slot * nat_slot_bytes;
    uint64_t* grp_ptr_h = reinterpret_cast<uint64_t*>(base);
    int32_t* grp_start_h = reinterpret_cast<int32_t*>(grp_ptr_h + nat_max_pairs);
    int32_t* ent_tok_h = grp_start_h + (nat_max_pairs + 1);
    int32_t* ent_dst_h = ent_tok_h + nat_max_pairs;
    int32_t* ent_pair_h = ent_dst_h + nat_max_pairs;
    int32_t* ng_h = ent_pair_h + nat_max_pairs;
    (void) ent_pair_h;
    int entries = 0;
    for (int gi = 0; gi < ng; ++gi) {
        const ExpertGroup& gr = groups[gi];
        if (gr.n < 1 || gr.n > kExpertGroupRows ||
            (size_t) entries + (size_t) gr.n > (size_t) nat_max_pairs)
            return false;
        grp_ptr_h[gi] = (uint64_t) (uintptr_t) ptrs[gr.expert];
        grp_start_h[gi] = entries;
        for (int k = 0; k < gr.n; ++k) {
            const int p = gr.pair[k];
            if (p < 0 || p >= n_tokens * g.top_k) return false;
            ent_tok_h[entries] = p / g.top_k;
            ent_dst_h[entries] = p;
            ++entries;
        }
    }
    if (entries <= 0) return true;
    grp_start_h[ng] = entries;
    *ng_h = ng;
    CKT(cudaMemcpyAsync(nat_grp_ptr_d, grp_ptr_h, (size_t) ng * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
    CKT(cudaMemcpyAsync(nat_grp_start_d, grp_start_h, ((size_t) ng + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CKT(cudaMemcpyAsync(nat_ent_tok_d, ent_tok_h, (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CKT(cudaMemcpyAsync(nat_ent_dst_d, ent_dst_h, (size_t) entries * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CKT(cudaMemcpyAsync(nat_ng_d, ng_h, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CKT(cudaEventRecord(nat_ev[(size_t) slot], st));
    nat_ev_set[(size_t) slot] = 1;
    K::quantize_q8_1_rows(lat, n_tokens, g.latent, native_act_q8, st, false);
    K::native_expert_grouped(L, nat_grp_ptr_d, nat_grp_start_d, nat_ng_d, nat_ent_dst_d, nat_ent_tok_d, ng, entries,
                             native_act_q8, native_scratch, y_ws, st, 0);
    return true;
}

void Engine::Impl::native_part_groups(int eb, const ExpertGroupW* groups, int ng, const uint8_t* const* ptrs,
                                      int n_tokens, const uint8_t* act_q8, const float* rw, uint16_t* y16) {
    if (ng <= 0) return;
    if (!native_scratch || !nat_ring_h || !nat_ent_pair_d || !act_q8) {
        throw std::runtime_error("mistral5: native prompt expert scratch is missing");
    }
    const K::NativeExpertLayout& L = native_gpu[(size_t) eb];
    const int limit = n_tokens * g.top_k;
    for (int g0 = 0; g0 < ng;) {
        int cnt = 0, entries = 0;
        while (g0 + cnt < ng && cnt < nat_max_pairs) {
            const ExpertGroupW& gr = groups[g0 + cnt];
            if (gr.n < 1 || gr.n > kExpertGroupRowsW)
                throw std::runtime_error("mistral5: native prompt expert group has a bad size");
            if (entries + gr.n > nat_max_pairs) break;
            entries += gr.n;
            ++cnt;
        }
        if (cnt == 0) throw std::runtime_error("mistral5: native prompt expert batch is empty");
        const int slot = nat_ring_next;
        nat_ring_next = (nat_ring_next + 1) % kNatRing;
        if (nat_ev_set[(size_t) slot]) CKT(cudaEventSynchronize(nat_ev[(size_t) slot]));
        uint8_t* base = nat_ring_h + (size_t) slot * nat_slot_bytes;
        uint64_t* grp_ptr_h = reinterpret_cast<uint64_t*>(base);
        int32_t* grp_start_h = reinterpret_cast<int32_t*>(grp_ptr_h + nat_max_pairs);
        int32_t* ent_tok_h = grp_start_h + (nat_max_pairs + 1);
        int32_t* ent_dst_h = ent_tok_h + nat_max_pairs;
        int32_t* ent_pair_h = ent_dst_h + nat_max_pairs;
        int32_t* ng_h = ent_pair_h + nat_max_pairs;
        int ecount = 0;
        for (int gi = 0; gi < cnt; ++gi) {
            const ExpertGroupW& gr = groups[g0 + gi];
            grp_ptr_h[gi] = (uint64_t) (uintptr_t) ptrs[gr.expert];
            grp_start_h[gi] = ecount;
            for (int k = 0; k < gr.n; ++k) {
                const int p = gr.pair[k];
                if (p < 0 || p >= limit) throw std::runtime_error("mistral5: native prompt expert pair is out of range");
                ent_tok_h[ecount] = p / g.top_k;
                ent_dst_h[ecount] = ecount;
                ent_pair_h[ecount] = p;
                ++ecount;
            }
        }
        grp_start_h[cnt] = ecount;
        *ng_h = cnt;
        CKT(cudaMemcpyAsync(nat_grp_ptr_d, grp_ptr_h, (size_t) cnt * sizeof(uint64_t), cudaMemcpyHostToDevice, st));
        CKT(cudaMemcpyAsync(nat_grp_start_d, grp_start_h, ((size_t) cnt + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CKT(cudaMemcpyAsync(nat_ent_tok_d, ent_tok_h, (size_t) ecount * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CKT(cudaMemcpyAsync(nat_ent_dst_d, ent_dst_h, (size_t) ecount * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CKT(cudaMemcpyAsync(nat_ent_pair_d, ent_pair_h, (size_t) ecount * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CKT(cudaMemcpyAsync(nat_ng_d, ng_h, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CKT(cudaEventRecord(nat_ev[(size_t) slot], st));
        nat_ev_set[(size_t) slot] = 1;
        K::native_expert_grouped(L, nat_grp_ptr_d, nat_grp_start_d, nat_ng_d, nat_ent_dst_d, nat_ent_tok_d, cnt, ecount,
                                 act_q8, native_scratch, y_ws, st, 0);
        experts_weight_bf16_scatter(ed, y_ws, rw, nat_ent_pair_d, y16, ecount, st);
        g0 += cnt;
    }
}

void Engine::Impl::moe_ffn(BlockW& b, const float* in, const float* shortcut, int n) {
    const int H = g.hidden;
    const int np = n * g.top_k;
    const int eb = b.expert_block;
    const size_t row = (size_t) eb * kExperts;

    pmark(P_MOE_ROUTE);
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
    pmark(P_MOE_SHARED);
    moe_shared(b, in, n);
    pmark(P_MOE_PLAN);

    // Wait ONLY for ids + rw + lat to arrive on host (shared_expert keeps GPU busy meanwhile).
    const auto pw0 = std::chrono::steady_clock::now();
    CKT(cudaEventSynchronize(lat_done));
    if (pp_on) pp_host_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pw0).count();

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
            const uint8_t* hblob = exp_src[(size_t) b.expert_block * kExperts + e];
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
        if (native_iq) cpu_pool->start_native(native_cpu[(size_t) eb], cpu_jobs.data(), (int) cpu_jobs.size(), lat_h, n, cpu_out_h);
        else cpu_pool->start(ed, cpu_jobs.data(), (int) cpu_jobs.size(), lat_h, n, cpu_out_h);
    }

    // Launch GPU VRAM-resident experts (and prefill DMA batches if any).
    if (!native_iq && n_total_gpu_groups > 0) {
        CKT(cudaMemcpyAsync(groups, gpu_groups_h, (size_t) n_total_gpu_groups * sizeof(ExpertGroup), cudaMemcpyHostToDevice, st));
    }
    if (n_vram_groups > 0) {
        commit_adapt_if_ready(/*wait=*/true);
        pmark(P_MOE_VRAM);
        if (native_iq) {
            if (!native_expert_launch(eb, gpu_groups_h, n_vram_groups, tab_host.data() + row, n)) {
                throw std::runtime_error("mistral5: native expert launch failed");
            }
        } else {
            experts_groups(ed, dev_tabs + row, groups, nullptr, lat, rw, n, h_ws, y_ws, 0, n_vram_groups, st);
        }
        // Flush WDDM command queue so GPU experts execute in parallel with CPU workers.
        (void) cudaStreamQuery(st);
    }
    if (!dma_batches.empty()) {
        commit_adapt_if_ready(/*wait=*/true);
        pmark(P_MOE_DMA);
        // Prefill double-buffered DMA batches using stage_tab[0] (synced before reuse via used[half]).
        CKT(cudaStreamWaitEvent(copy_st, used[0], 0));
        CKT(cudaStreamWaitEvent(copy_st, used[1], 0));
        CKT(cudaMemcpyAsync((void*) stage_tab[0], stage_tab_h, kExperts * sizeof(void*), cudaMemcpyHostToDevice, copy_st));
        auto enqueue_dma = [&](size_t bi) {
            const auto ps0 = std::chrono::steady_clock::now();
            const int half = (int) bi & 1;
            CKT(cudaEventSynchronize(used[half]));
            uint8_t* bounce = dma_bounce_h + (size_t) half * kStageHalf * blob;
            const auto& exps = dma_batches[bi].experts;
            for (size_t i = 0; i < exps.size(); ++i) {
                const int e = exps[i];
                const uint8_t* src_h = exp_src[(size_t) eb * kExperts + e];
                const size_t sz = block_size_of(eb * kExperts + e);
                std::memcpy(bounce + i * blob, src_h, sz);
                CKT(cudaMemcpyAsync((void*) stage_tab_h[e], bounce + i * blob, sz, cudaMemcpyHostToDevice, copy_st));
            }
            CKT(cudaEventRecord(ready[half], copy_st));
            if (pp_on) pp_host_stage_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ps0).count();
        };
        // Kick batch 0 while VRAM experts are running on `st`!
        enqueue_dma(0);
        for (size_t bi = 0; bi < dma_batches.size(); ++bi) {
            const int half = (int) bi & 1;
            CKT(cudaStreamWaitEvent(st, ready[half], 0));
            if (native_iq) {
                const int g0 = dma_batches[bi].first_g, g1 = dma_batches[bi].end_g;
                if (!native_expert_launch(eb, gpu_groups_h + g0, g1 - g0, stage_tab_h, n)) {
                    throw std::runtime_error("mistral5: native DMA expert launch failed");
                }
            } else {
                experts_groups(ed, stage_tab[0], groups, nullptr, lat, rw, n, h_ws, y_ws, dma_batches[bi].first_g,
                               dma_batches[bi].end_g, st);
            }
            CKT(cudaEventRecord(used[half], st));
            if (bi + 1 < dma_batches.size()) enqueue_dma(bi + 1);
        }
    }

    // Finish CPU experts, copy small [n][768] partial sum H2D, and fuse GPU+CPU combine.
    pmark(P_MOE_CPU);
    if (pp_on) {
        pp_vram += n_vram_groups;
        pp_cpu += (int64_t) cpu_jobs.size();
        for (const auto& dbt : dma_batches) pp_dma += (int64_t) dbt.experts.size();
    }
    if (has_cpu) {
        const auto pc0 = std::chrono::steady_clock::now();
        cpu_pool->wait();
        if (pp_on) pp_host_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pc0).count();
        CKT(cudaMemcpyAsync(cpu_out_d, cpu_out_h, (size_t) n * g.latent * sizeof(float), cudaMemcpyHostToDevice, st));
    }
    pmark(P_MOE_UP);
    if (n_total_gpu_groups > 0) {
        CKT(cudaMemcpyAsync(gpu_mask_d, gpu_mask_h, (size_t) np * sizeof(uint8_t), cudaMemcpyHostToDevice, st));
        if (native_iq) experts_weight_bf16(ed, y_ws, rw, gpu_mask_d, np, st);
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
    commit_adapt_if_ready(/*wait=*/false);
    using clk = std::chrono::steady_clock;
    const bool do_prof = prof_on && count_prof;
    const auto t0 = do_prof ? clk::now() : clk::time_point{};
    const int np = n * g.top_k;
    const int eb = b.expert_block;
    const size_t row = (size_t) eb * kExperts;
    MappedD2hSlot& d2h = mapped_d2h_h[eb];
    MappedH2dSlot& h2d_h = mapped_h2d_h[eb];
    MappedH2dSlot& h2d_d = mapped_h2d_d[eb];

    if (shared_graph != nullptr) {
        CKT(cudaGraphLaunch(shared_graph, st));
        (void) cudaStreamQuery(st);
    }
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
            job.blob = exp_src[(size_t) eb * kExperts + e];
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
    if (n_vram_groups > 0) std::atomic_thread_fence(std::memory_order_release);
    if (has_cpu) {
        if (native_iq) cpu_pool->start_native(native_cpu[(size_t) eb], cpu_jobs.data(), (int) cpu_jobs.size(), d2h.lat, n,
                                             h2d_h.cpu_out);
        else cpu_pool->start(ed, cpu_jobs.data(), (int) cpu_jobs.size(), d2h.lat, n, h2d_h.cpu_out);
    }
    if (n_vram_groups > 0) {
        if (do_prof) dmark(DP_VRAM_EXP);
        if (native_iq) {
            if (!native_expert_launch(eb, h2d_h.groups, n_vram_groups, tab_host.data() + row, n)) {
                throw std::runtime_error("mistral5: native decode expert launch failed");
            }
            experts_weight_bf16(ed, y_ws, rw, h2d_d.gpu_mask, np, st);
        } else {
            experts_groups(ed, dev_tabs + row, h2d_d.groups, nullptr, lat, rw, n, h_ws, y_ws, 0, n_vram_groups, st);
        }
        if (do_prof) dmark(DP_CPU_GAP);
        (void) cudaStreamQuery(st);
    } else if (do_prof) {
        dmark(DP_CPU_GAP);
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
    dg.route.assign(NB, nullptr);
    dg.pre.assign(NB, nullptr);
    dg.post.assign(NB, nullptr);

    auto attn_read = [&](size_t i) { return WideRead{B[i].attn.read, B[i].attn.norm, xn}; };
    auto shortcut_read = [&](size_t i) { return WideRead{B[i].shortcut.read, B[i].shortcut.norm, xs}; };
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
            const WideRead nxt_sc = (!is_last && B[j + 1].plan.ffn == Ffn::Moe) ? shortcut_read(j + 1) : final_raw;
            const WideRead* nxt2 = (is_last && mtp_on) ? &final_raw
                                 : (!is_last && B[j + 1].plan.ffn == Ffn::Moe) ? &nxt_sc : nullptr;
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
        const WideRead sc0 = B[0].plan.ffn == Ffn::Moe ? shortcut_read(0) : final_raw;
        wide_write_read(wd, n, S, nullptr, attn_read(0), B[0].plan.ffn == Ffn::Moe ? &sc0 : nullptr, st);
        emit_plain_range(0, first_dyn);
    });

    bool has_prev_moe = false;
    size_t prev_moe_i = 0;
    size_t pending_plain_from = first_dyn;

    auto emit_pending_before = [&](size_t target_i) {
        if (has_prev_moe) {
            const size_t read_target = (pending_plain_from < target_i) ? pending_plain_from : target_i;
            const WideRead sc_next = B[read_target].plan.ffn == Ffn::Moe ? shortcut_read(read_target) : final_raw;
            moe_tail_wr(B[prev_moe_i], n, attn_read(read_target), B[read_target].plan.ffn == Ffn::Moe ? &sc_next : nullptr);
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
            if (b.plan.ffn == Ffn::Moe) {
                dg.route[i] = capture_exec([&] {
                    emit_pending_before(i);
                    // shortcut_moe_pos1: xs was read from block i's input streams before the mixer updates S.
                    moe_router_down_d2h(b, xs, n);
                });
                dg.pre[i] = capture_exec([&] { attn_mixer_pre(b, xn, n); });
                dg.post[i] = capture_exec([&] {
                    attn_mixer_post(b, n);
                    const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
                    const WideRead r1{b.ffn.read, b.ffn.norm, xf};
                    wide_write_read(wd, n, S, &wa, r1, nullptr, st);
                    moe_shared(b, xf, n);
                });
                has_prev_moe = true;
                prev_moe_i = i;
            } else {
                dg.pre[i] = capture_exec([&] {
                    emit_pending_before(i);
                    attn_mixer_pre(b, xn, n);
                });
                dg.post[i] = capture_exec([&] {
                    attn_mixer_post(b, n);
                    const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
                    const bool is_last = (i + 1 == NB);
                    const WideRead nxt = !is_last ? attn_read(i + 1) : final_read;
                    const WideRead nxt_sc = (!is_last && B[i + 1].plan.ffn == Ffn::Moe) ? shortcut_read(i + 1) : final_raw;
                    const WideRead* nxt2 = (is_last && mtp_on) ? &final_raw
                                         : (!is_last && B[i + 1].plan.ffn == Ffn::Moe) ? &nxt_sc : nullptr;
                    wide_write_read(wd, n, S, &wa, nxt, nxt2, st);
                });
            }
            pending_plain_from = i + 1;
        } else {
            // GDP + MoE: split router/D2H into dg.route[i] so CPU experts overlap with GDP mixer + shared expert.
            dg.route[i] = capture_exec([&] {
                emit_pending_before(i);
                // shortcut_moe_pos1: xs was read from block i's input streams before the mixer updates S.
                moe_router_down_d2h(b, xs, n);
            });
            dg.pre[i] = capture_exec([&] {
                gdp_mixer(b, xn, n, record);
                const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
                const WideRead r1{b.ffn.read, b.ffn.norm, xf};
                wide_write_read(wd, n, S, &wa, r1, nullptr, st);
                moe_shared(b, xf, n);
            });
            has_prev_moe = true;
            prev_moe_i = i;
            pending_plain_from = i + 1;
        }
    }

    dg.end = capture_exec([&] {
        if (has_prev_moe) {
            if (pending_plain_from < NB) {
                const WideRead sc_next = B[pending_plain_from].plan.ffn == Ffn::Moe ? shortcut_read(pending_plain_from) : final_raw;
                moe_tail_wr(B[prev_moe_i], n, attn_read(pending_plain_from),
                            B[pending_plain_from].plan.ffn == Ffn::Moe ? &sc_next : nullptr);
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
        commit_adapt_if_ready(/*wait=*/false);
        pp_on = prof_on && n > kMaxWindow;
        const auto pr0 = clk::now();
        pmark(P_EMBED);
        gather_embed(tokens, n, /*to_dev=*/!use_graph);
        if (use_graph) {
            dp_on = prof_this;
            DecodeGraphs& dg = dec_graphs[n - 1][record ? 1 : 0];
            if (!dg.built) build_decode_graphs(n, record);
            dmark(DP_START);
            CKT(cudaGraphLaunch(dg.start, st));
            const size_t NB = B.size();
            for (size_t i = (size_t) dg.first_dyn; i < NB; ++i) {
                if (!dg.pre[i]) continue;
                BlockW& b = B[i];
                if (dg.route[i]) {
                    dmark(DP_ROUTE);
                    CKT(cudaGraphLaunch(dg.route[i], st));
                    (void) cudaStreamQuery(st);
                }
                dmark(b.plan.mixer == Mixer::Attention ? DP_PRE_ATT : DP_PRE_GDP);
                CKT(cudaGraphLaunch(dg.pre[i], st));
                if (b.plan.mixer == Mixer::Attention) {
                    dmark(DP_ATT_POS);
                    attn_mixer_pos(b, n, pos);
                    dmark(DP_POST_ATT);
                    CKT(cudaGraphLaunch(dg.post[i], st));
                }
                if (b.plan.ffn == Ffn::Moe) {
                    (void) cudaStreamQuery(st);
                    dmark(DP_CPU_GAP);
                    moe_exec_decode_graph(b, n, nullptr);
                }
            }
            if (did_adapt) CKT(cudaEventRecord(moe_done_ev, st));
            if (prof_this) tr_tail = clk::now();
            dmark(DP_END);
            CKT(cudaGraphLaunch(dg.end, st));
            dmark(DP_N);
            if (did_adapt) {
                (void) cudaStreamQuery(st);
                adapt_vram_slots(adapt_warmup);
            }
        } else {
            pmark(P_WIDE);
            wide_broadcast(x, S, n, wd, st);
            const size_t NB = B.size();
            auto attn_read = [&](size_t i) { return WideRead{B[i].attn.read, B[i].attn.norm, xn}; };
            const WideRead final_read{readout, out_norm, xo};
            const WideRead final_raw{readout, nullptr, extra};
            wide_write_read(wd, n, S, nullptr, attn_read(0), nullptr, st);
            for (size_t i = 0; i < NB; ++i) {
                BlockW& b = B[i];
                // shortcut_moe_pos1: read MoE shortcut from block input streams before the mixer writes S.
                if (b.plan.ffn == Ffn::Moe) {
                    pmark(P_WIDE);
                    wide_write_read(wd, n, S, nullptr, {b.shortcut.read, b.shortcut.norm, xs}, nullptr, st);
                }
                if (b.plan.mixer == Mixer::Gdp) gdp_mixer(b, xn, n, record);
                else attn_mixer(b, xn, n, pos);
                const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
                const bool is_last = (i + 1 == NB);
                const WideRead next = !is_last ? attn_read(i + 1) : final_read;
                const WideRead* next2 = (is_last && mtp_on) ? &final_raw : nullptr;
                pmark(P_WIDE);
                if (b.plan.ffn == Ffn::None) {
                    wide_write_read(wd, n, S, &wa, next, next2, st);
                    continue;
                }
                const WideRead r1{b.ffn.read, b.ffn.norm, xf};
                wide_write_read(wd, n, S, &wa, r1, nullptr, st);
                if (b.plan.ffn == Ffn::Dense) dense_ffn(b, xf, n);
                else moe_ffn(b, xf, xs, n);
                const WideWrite wf{upd, b.plan.ffn == Ffn::Moe ? routed : nullptr, b.ffn.write, b.ffn.keep};
                pmark(P_WIDE);
                wide_write_read(wd, n, S, &wf, next, next2, st);
            }
            pmark(P_HEAD);
            if (logit_rows > 0) head_rows(logit_rows == 1 ? xo + (size_t) (n - 1) * g.hidden : xo, logit_rows, logit);
        }
        pmark(P_N);
        if (pp_on) {
            CKT(cudaStreamSynchronize(st));
            pp_collect();
            pp_wall_ms += std::chrono::duration<double, std::milli>(clk::now() - pr0).count();
            pp_chunks += 1;
            pp_tokens += n;
        }
        pp_on = false;
    } catch (const std::exception& e) {
        pp_on = false;
        pp_reg.clear();
        err = e.what();
        return false;
    }
    if (!use_graph || prof_this) {
        CK(cudaStreamSynchronize(st));
    }
    if (dp_on) {
        dp_collect();
        dp_on = false;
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

// ------------------------------------------------------------------------------------------------ prompt parts

bool Engine::Impl::alloc_part(std::string& err) {
    if (part_cap > 0) return true;
    if (part_plan_cap < kPartMin || part_hole_bytes == 0) return false;
    const int cap = part_plan_cap;
    const size_t R = (size_t) cap, TK = R * g.top_k;
    const PartLayout play = part_layout(R, (size_t) g.hidden, (size_t) g.latent, (size_t) ed.ffn, g.streams, g.top_k,
                                        native_iq);
    if (play.total > part_hole_bytes) {
        err = "prompt-part workspace does not fit the reserved slot tail";
        return false;
    }
    streamer.D = this;
    const size_t groups_cap = TK / kExpertGroupRowsW + 2 * kExperts;
    const size_t host_mark = host_allocs.size();
    bool ok = true;
    auto attach_host = [&](void** p, size_t bytes, unsigned flags) {
        if (!ok) return;
        if (cudaHostAlloc(p, bytes, flags) != cudaSuccess) {
            err = "cannot allocate prompt-part host buffers";
            ok = false;
            return;
        }
        host_allocs.push_back(*p);
    };
    attach_host((void**) &p_rw_h, TK * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable);
    attach_host((void**) &p_gpu_mask_h, TK, cudaHostAllocPortable);
    attach_host((void**) &p_cpu_tok_h, R * sizeof(int32_t), cudaHostAllocPortable);
    attach_host((void**) &p_cpu_map_h, R * sizeof(int32_t), cudaHostAllocPortable);
    attach_host((void**) &p_lat_h, R * g.latent * sizeof(float), cudaHostAllocPortable);
    attach_host((void**) &p_cpu_out_h, R * g.latent * sizeof(float), cudaHostAllocPortable);
    attach_host((void**) &p_ids_h, TK * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable);
    attach_host((void**) &p_flag_h, 64, cudaHostAllocMapped | cudaHostAllocPortable);
    attach_host((void**) &p_groups_h, groups_cap * sizeof(ExpertGroupW), cudaHostAllocMapped | cudaHostAllocPortable);
    if (ok && p_flag_h != nullptr) *p_flag_h = 0;
    if (ok && cudaHostGetDevicePointer((void**) &p_ids_hd, (void*) p_ids_h, 0) != cudaSuccess) {
        err = "cannot map the prompt-part id buffer";
        ok = false;
    }
    if (ok && cudaHostGetDevicePointer((void**) &p_flag_hd, (void*) p_flag_h, 0) != cudaSuccess) {
        err = "cannot map the prompt-part flag";
        ok = false;
    }
    if (ok && cudaHostGetDevicePointer((void**) &p_groups, (void*) p_groups_h, 0) != cudaSuccess) {
        err = "cannot map the prompt-part groups";
        ok = false;
    }
    if (!ok) {
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) err += std::string(" (") + cudaGetErrorString(le) + ")";
        for (size_t i = host_allocs.size(); i > host_mark; --i) cudaFreeHost(host_allocs[i - 1]);
        host_allocs.resize(host_mark);
        p_rw_h = nullptr; p_gpu_mask_h = nullptr; p_cpu_tok_h = nullptr; p_cpu_map_h = nullptr;
        p_lat_h = nullptr; p_cpu_out_h = nullptr; p_ids_h = nullptr; p_ids_hd = nullptr;
        p_flag_h = nullptr; p_flag_hd = nullptr; p_groups = nullptr; p_groups_h = nullptr;
        p_groups_cap = 0;
        return false;
    }
    // The device workspace aliases the slot arena's tail; evicting the slots that live there frees it for a prompt.
    uint8_t* base = static_cast<uint8_t*>(slots) + part_hole_off;
    p_S = reinterpret_cast<uint16_t*>(base + play.S);
    p_xn = reinterpret_cast<float*>(base + play.xn);
    p_ush = reinterpret_cast<float*>(base + play.ush);
    p_lat = reinterpret_cast<float*>(base + play.lat);
    p_lat16 = native_iq ? nullptr : reinterpret_cast<uint16_t*>(base + play.lat16);
    p_act_q8 = native_iq ? base + play.act : nullptr;
    p_rw = reinterpret_cast<float*>(base + play.rw);
    p_y = reinterpret_cast<uint16_t*>(base + play.y);
    p_gpu_mask = base + play.mask;
    p_cpu_rows_d = reinterpret_cast<float*>(base + play.cpu_rows);
    p_cpu_tok_d = reinterpret_cast<int32_t*>(base + play.cpu_tok);
    p_cpu_map_d = reinterpret_cast<int32_t*>(base + play.cpu_map);
    p_extra = reinterpret_cast<float*>(base + play.extra);
    p_ids = reinterpret_cast<int32_t*>(base + play.ids);
    p_h = native_iq ? nullptr : reinterpret_cast<uint16_t*>(base + play.h);
    p_seq_d = reinterpret_cast<uint32_t*>(base + play.seq);
    // The device workspace aliases the slot arena's tail; evicting the slots that live there frees it for a prompt.
    if (!evict_part_slots(err)) {
        for (size_t i = host_allocs.size(); i > host_mark; --i) cudaFreeHost(host_allocs[i - 1]);
        host_allocs.resize(host_mark);
        p_rw_h = nullptr; p_gpu_mask_h = nullptr; p_cpu_tok_h = nullptr; p_cpu_map_h = nullptr;
        p_lat_h = nullptr; p_cpu_out_h = nullptr; p_ids_h = nullptr; p_ids_hd = nullptr;
        p_flag_h = nullptr; p_flag_hd = nullptr; p_groups = nullptr; p_groups_h = nullptr;
        p_S = nullptr; p_xn = nullptr; p_ush = nullptr; p_lat = nullptr; p_lat16 = nullptr; p_act_q8 = nullptr;
        p_rw = nullptr; p_y = nullptr; p_gpu_mask = nullptr; p_cpu_rows_d = nullptr; p_cpu_tok_d = nullptr;
        p_cpu_map_d = nullptr; p_extra = nullptr; p_ids = nullptr; p_h = nullptr; p_seq_d = nullptr;
        p_groups_cap = 0;
        part_evicted.clear();
        return false;
    }
    p_groups_cap = groups_cap;
    part_cap = cap;
    return true;
}

bool Engine::Impl::evict_part_slots(std::string& err) {
    if (part_hole_evicted || n_slots_base >= n_slots) return true;
    try {
        commit_adapt_if_ready(/*wait=*/true);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(copy_st));
    part_evicted.clear();
    for (int sl = n_slots_base; sl < n_slots; ++sl) {
        const int id = exp_in_slot[(size_t) sl];
        if (id < 0) continue;
        if (!exp_src[(size_t) id]) {
            err = "prompt parts: a tail expert has no host copy";
            return false;
        }
        part_evicted.push_back({sl, id});
    }
    const size_t total_exp = (size_t) n_eblocks * kExperts;
    if (part_evicted_mask.size() < total_exp) part_evicted_mask.assign(total_exp, 0);
    for (const auto& [sl, id] : part_evicted) {
        resident[(size_t) id] = 0;
        slot_of_exp[(size_t) id] = -1;
        exp_in_slot[(size_t) sl] = -1;
        tab_host[(size_t) id] = nullptr;
        part_evicted_mask[(size_t) id] = 1;
        --block_res_cnt[(size_t) (id / kExperts)];
    }
    std::memcpy(tab_host_pin, tab_host.data(), total_exp * sizeof(void*));
    CK(cudaMemcpyAsync((void*) dev_tabs, tab_host_pin, total_exp * sizeof(void*), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    p_seq = 0;
    if (p_flag_h) *p_flag_h = 0;
    if (p_seq_d) CK(cudaMemsetAsync(p_seq_d, 0, sizeof(uint32_t), st));
    part_hole_evicted = true;
    return true;
}

bool Engine::Impl::restore_part_slots(std::string& err) {
    if (!part_hole_evicted) return true;
    try {
        commit_adapt_if_ready(/*wait=*/true);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(copy_st));
    for (const auto& [sl, id] : part_evicted) {
        const size_t sz = block_size_of(id);
        if (sz > slot_cap_of(sl) || !exp_src[(size_t) id]) {
            err = "prompt parts: cannot restore a tail expert";
            return false;
        }
    }
    int nb = 0;
    for (const auto& [sl, id] : part_evicted) {
        const size_t sz = block_size_of(id);
        uint8_t* dst = slot_ptr(sl);
        const uint8_t* src = exp_src[(size_t) id];
        if (!exp_direct[(size_t) id]) {
            if (nb == kBounceBlobs) {
                CK(cudaStreamSynchronize(st));
                nb = 0;
            }
            uint8_t* bounce = dma_bounce_h + (size_t) nb++ * blob;
            std::memcpy(bounce, src, sz);
            src = bounce;
        }
        CK(cudaMemcpyAsync(dst, src, sz, cudaMemcpyHostToDevice, st));
        resident[(size_t) id] = 1;
        slot_of_exp[(size_t) id] = sl;
        exp_in_slot[(size_t) sl] = id;
        tab_host[(size_t) id] = dst;
        if (part_evicted_mask.size() > (size_t) id) part_evicted_mask[(size_t) id] = 0;
        ++block_res_cnt[(size_t) (id / kExperts)];
    }
    const size_t total_exp = (size_t) n_eblocks * kExperts;
    std::memcpy(tab_host_pin, tab_host.data(), total_exp * sizeof(void*));
    CK(cudaMemcpyAsync((void*) dev_tabs, tab_host_pin, total_exp * sizeof(void*), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    part_evicted.clear();
    part_hole_evicted = false;
    return true;
}

// The cache's last lend_n slots join the stream ring for prompts; their experts are streamed meanwhile.
void Engine::Impl::lend_slots() {
    if (lent || lend_n <= 0) return;
    ring_ptr.resize(kStreamSlots);
    lent_ids.clear();
    for (int sl = n_slots_base - lend_n; sl < n_slots_base; ++sl) {
        ring_ptr.push_back(slot_ptr(sl));
        const int id = exp_in_slot[(size_t) sl];
        if (id >= 0) {
            resident[(size_t) id] = 0;
            lent_ids.push_back(id);
        }
    }
    ring_n = native_iq ? kStreamSlots : (int) ring_ptr.size();
    CKT(cudaMemcpyAsync((void*) slot_tab, ring_ptr.data(), (size_t) ring_n * sizeof(void*), cudaMemcpyHostToDevice, st));
    CKT(cudaEventRecord(moe_done_ev, st));   // the copy stream writes the slots only after the work before
    CKT(cudaStreamWaitEvent(copy_st, moe_done_ev, 0));
    lent = true;
}

// Refill lent slots and swap the coldest resident experts using prompt routing heat collected in part_experts.
void Engine::Impl::restore_lent() {
    if (!lent) return;
    CKT(cudaStreamSynchronize(st));
    CKT(cudaStreamSynchronize(copy_st));
    const size_t total_exp = (size_t) n_eblocks * kExperts;
    const int mtp_eb = mtp_on ? mtp.expert_block : -1;
    int nb = 0;
    auto upload_slot = [&](int sl, int id) {
        const int eb = id / kExperts;
        const size_t sz = block_size_of(id);
        if (sz > slot_cap_of(sl)) return;
        uint8_t* dst = slot_ptr(sl);
        const uint8_t* src = exp_src[(size_t) id];
        if (!exp_direct[(size_t) id]) {
            if (nb == kBounceBlobs) {
                CKT(cudaStreamSynchronize(st));
                nb = 0;
            }
            std::memcpy(dma_bounce_h + (size_t) nb * blob, src, sz);
            src = dma_bounce_h + (size_t) nb++ * blob;
        }
        CKT(cudaMemcpyAsync(dst, src, sz, cudaMemcpyHostToDevice, st));
        resident[(size_t) id] = 1;
        slot_of_exp[(size_t) id] = sl;
        exp_in_slot[(size_t) sl] = id;
        tab_host[(size_t) id] = dst;
        ++block_res_cnt[(size_t) eb];
    };

    // Detach original lent_ids cleanly so we can refill the tail slots with the hottest non-resident experts.
    std::vector<int> free_slots;
    free_slots.reserve(lent_ids.size());
    for (int id : lent_ids) {
        const int sl = slot_of_exp[(size_t) id];
        if (sl >= 0) {
            slot_of_exp[(size_t) id] = -1;
            exp_in_slot[(size_t) sl] = -1;
            tab_host[(size_t) id] = nullptr;
            --block_res_cnt[(size_t) (id / kExperts)];
            free_slots.push_back(sl);
        }
    }

    std::vector<std::pair<float, int>> hots;
    std::vector<std::pair<float, int>> colds;
    if (adapt_on) {
        hots.reserve(total_exp);
        colds.reserve((size_t) n_slots);
        for (size_t id = 0; id < total_exp; ++id) {
            const int eb = (int) (id / kExperts);
            if (eb == mtp_eb) continue;
            if (resident[id]) colds.push_back({ema_heat[id], (int) id});
            else if (ema_heat[id] > 0.f && ((size_t) id >= part_evicted_mask.size() || !part_evicted_mask[id]))
                hots.push_back({ema_heat[id], (int) id});
        }
        std::sort(hots.begin(), hots.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(colds.begin(), colds.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    size_t hi = 0;
    size_t fi = 0;
    for (; fi < free_slots.size() && hi < hots.size(); ++fi, ++hi) {
        if (block_size_of(hots[hi].second) > slot_cap_of(free_slots[fi])) continue;
        upload_slot(free_slots[fi], hots[hi].second);
    }
    // If prompt heat didn't have enough distinct non-resident hits, put back untouched original lent experts.
    for (int id : lent_ids) {
        if (fi >= free_slots.size()) break;
        if (!resident[(size_t) id] && slot_of_exp[(size_t) id] < 0 &&
            block_size_of(id) <= slot_cap_of(free_slots[fi])) {
            upload_slot(free_slots[fi++], id);
        }
    }

    // Swap up to kPrefillRefillSwaps coldest resident trunk experts with the prompt's hottest remaining misses.
    // Under --resident-experts an evicted expert without an arena copy takes the promoted expert's arena slot
    // (staged through VRAM), so every non-resident expert always has a RAM copy to run on CPU.
    const bool arena_mode = host_arena_bytes > 0;
    const bool arena_swap_ok = !arena_mode || host_arena_pinned;
    std::vector<PendingSwap> swapped_ops;
    if (adapt_on && arena_swap_ok) {
        const int min_per_block = std::min(64, n_slots / std::max(1, n_eblocks));
        int swapped = 0, stage_idx = 0;
        for (size_t ci = 0; ci < colds.size() && hi < hots.size() && swapped < kPrefillRefillSwaps; ++ci) {
            const float hv = hots[hi].first;
            const float cold_v = colds[ci].first;
            if (hv <= cold_v * 1.15f) break;
            const int hid = hots[hi].second;
            const int hl = hid / kExperts;
            if (arena_mode && arena_slot[(size_t) hid] < 0) {
                ++hi;
                continue;
            }
            const int cid = colds[ci].second;
            const int cl = cid / kExperts;
            if (cl != hl && block_res_cnt[(size_t) cl] <= min_per_block) continue;
            const int sl = slot_of_exp[(size_t) cid];
            if (sl < 0) continue;
            const size_t hsz = block_size_of(hid), csz = block_size_of(cid);
            if (slot_cap_of(sl) < hsz) continue;
            if (arena_mode && arena_slot[(size_t) cid] < 0) {
                if (arena_cap_of(arena_slot[(size_t) hid]) < csz || sl >= n_slots_base - lend_n) continue;
            }
            resident[(size_t) cid] = 0;
            slot_of_exp[(size_t) cid] = -1;
            tab_host[(size_t) cid] = nullptr;
            --block_res_cnt[(size_t) cl];
            if (!arena_mode) {
                upload_slot(sl, hid);
            } else {
                const int ah = arena_slot[(size_t) hid];
                const int ac = arena_slot[(size_t) cid];
                uint8_t* dst = slot_ptr(sl);
                const uint8_t* hot_src = arena_ptr(ah);
                if (ac >= 0) {
                    CKT(cudaMemcpyAsync(dst, hot_src, hsz, cudaMemcpyHostToDevice, copy_st));
                    swapped_ops.push_back({hid, cid, sl, ah, -1, false});
                } else {
                    const int stg = stage_idx++ % kStreamSlots;
                    uint8_t* tmp = staging + (size_t) stg * blob;
                    CKT(cudaMemcpyAsync(tmp, dst, csz, cudaMemcpyDeviceToDevice, copy_st));
                    CKT(cudaMemcpyAsync(dst, hot_src, hsz, cudaMemcpyHostToDevice, copy_st));
                    CKT(cudaMemcpyAsync(arena_ptr(ah), tmp, csz, cudaMemcpyDeviceToHost, copy_st));
                    swapped_ops.push_back({hid, cid, sl, ah, stg, true});
                }
                ++block_res_cnt[(size_t) hl];
            }
            ++hi;
            ++swapped;
        }
        if (arena_mode && !swapped_ops.empty()) {
            CKT(cudaStreamSynchronize(copy_st));
            for (const PendingSwap& ps : swapped_ops) {
                uint8_t* dst = slot_ptr(ps.cold_slot);
                resident[(size_t) ps.hot_id] = 1;
                slot_of_exp[(size_t) ps.hot_id] = ps.cold_slot;
                exp_in_slot[(size_t) ps.cold_slot] = ps.hot_id;
                tab_host[(size_t) ps.hot_id] = dst;
                if (ps.transfer_arena) {
                    uint8_t* a = arena_ptr(ps.arena_slot);
                    exp_src[(size_t) ps.cold_id] = a;
                    exp_mapped[(size_t) ps.cold_id] = 0;
                    exp_direct[(size_t) ps.cold_id] = 1;
                    arena_slot[(size_t) ps.cold_id] = ps.arena_slot;
                    arena_slot[(size_t) ps.hot_id] = -1;
                    exp_src[(size_t) ps.hot_id] = nullptr;
                }
            }
        }
    }
    std::memcpy(tab_host_pin, tab_host.data(), total_exp * sizeof(void*));
    CKT(cudaMemcpyAsync((void*) dev_tabs, tab_host_pin, total_exp * sizeof(void*), cudaMemcpyHostToDevice, st));
    CKT(cudaStreamSynchronize(st));
    ring_n = kStreamSlots;
    ring_ptr.resize(kStreamSlots);
    lent = false;
}

// A MoE layer's routed experts over the whole part: the resident ones from their slots, then the streamed ones as the
// streamer brings them, kStreamBatch per launch. Every pair runs on the GPU.
constexpr int kPartCpuMaxPairs = 8;  ///< part-path misses up to this multiplicity run in the CPU pool

// A MoE layer's routed experts over the whole part: resident experts from their slots, small-multiplicity misses on the
// CPU pool, and the rest streamed to GPU Tensor Cores by the streamer in batches of kStreamBatch experts.
void Engine::Impl::part_experts(BlockW& b, int n) {
    const int np = n * g.top_k, eb = b.expert_block;
    const size_t row = (size_t) eb * kExperts;
    part_cpu_used = false;
    if (heat) count_experts(p_ids, np, heat + row, st);
    pmark(P_MOE_PLAN);
    ids_d2h_signal(p_ids, np, p_ids_hd, p_flag_hd, p_seq_d, st);
    (void) cudaStreamQuery(st);
    const auto pw0 = std::chrono::steady_clock::now();
    {
        const uint32_t want = ++p_seq;
        std::atomic_ref<uint32_t> flag_ref(*p_flag_h);
        while (flag_ref.load(std::memory_order_acquire) < want) cpu_pause_hint();
    }
    if (pp_on) pp_host_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pw0).count();

    std::vector<int> first_p(kExperts, -1);
    std::vector<int> cnt_e(kExperts, 0);
    std::vector<int> nxt((size_t) np);
    for (int p = np - 1; p >= 0; --p) {
        const int e = p_ids_h[p];
        nxt[(size_t) p] = first_p[e];
        first_p[e] = p;
        ++cnt_e[e];
    }
    if (adapt_on) {
        const float w = 16.0f / (float) std::max(1, n);
        for (int p = 0; p < np; ++p) ema_heat[row + p_ids_h[p]] += w;
    }
    int ng = 0;
    auto add_groups = [&](int e, int tab) {
        for (int p = first_p[e]; p >= 0;) {
            ExpertGroupW& gr = p_groups_h[ng++];
            gr.expert = tab;
            gr.n = 0;
            while (p >= 0 && gr.n < kExpertGroupRowsW) {
                gr.pair[gr.n++] = p;
                p = nxt[(size_t) p];
            }
        }
    };
    std::vector<int> dma_exps;
    std::vector<int> cpu_exps;
    for (int e = 0; e < kExperts; ++e) {
        if (first_p[e] < 0) continue;
        if (resident[row + e]) add_groups(e, e);
        else if (cnt_e[e] <= kPartCpuMaxPairs && !exp_mapped[row + e]) cpu_exps.push_back(e);
        else dma_exps.push_back(e);
    }
    const int n_res = ng;
    const bool has_cpu = !cpu_exps.empty();
    part_cpu_used = has_cpu;
    std::vector<CpuExpertJob> jobs;
    int m_cpu = 0;
    if (has_cpu) {
        std::fill(p_cpu_map_h, p_cpu_map_h + n, -1);
        for (int e : cpu_exps)
            for (int p = first_p[e]; p >= 0; p = nxt[(size_t) p]) {
                const int tok = p / g.top_k;
                if (p_cpu_map_h[tok] < 0) {
                    p_cpu_map_h[tok] = m_cpu;
                    p_cpu_tok_h[m_cpu++] = tok;
                }
            }
        CKT(cudaMemcpyAsync(p_rw_h, p_rw, (size_t) np * sizeof(float), cudaMemcpyDeviceToHost, ids_st));
        CKT(cudaMemcpyAsync(p_cpu_tok_d, p_cpu_tok_h, (size_t) m_cpu * sizeof(int32_t), cudaMemcpyHostToDevice, ids_st));
        CKT(cudaMemcpyAsync(p_cpu_map_d, p_cpu_map_h, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        gather_rows_flat(p_lat, p_cpu_tok_d, p_cpu_rows_d, m_cpu, g.latent, ids_st);
        CKT(cudaMemcpyAsync(p_lat_h, p_cpu_rows_d, (size_t) m_cpu * g.latent * sizeof(float), cudaMemcpyDeviceToHost,
                            ids_st));
        CKT(cudaStreamSynchronize(ids_st));
        std::memset(p_gpu_mask_h, 1, (size_t) np);
        jobs.reserve(cpu_exps.size());
        for (int e : cpu_exps) {
            const uint8_t* hblob = exp_src[row + (size_t) e];
            for (int p = first_p[e]; p >= 0;) {
                CpuExpertJob job;
                job.blob = hblob;
                job.n = 0;
                while (p >= 0 && job.n < kExpertGroupRows) {
                    const int tok = p / g.top_k;
                    job.tok[job.n] = p_cpu_map_h[tok];
                    job.weight[job.n] = p_rw_h[p];
                    p_gpu_mask_h[p] = 0;
                    ++job.n;
                    p = nxt[(size_t) p];
                }
                jobs.push_back(job);
            }
        }
        CKT(cudaMemcpyAsync(p_gpu_mask, p_gpu_mask_h, (size_t) np, cudaMemcpyHostToDevice, st));
        if (native_iq)
            cpu_pool->start_native(native_cpu[(size_t) eb], jobs.data(), (int) jobs.size(), p_lat_h, m_cpu, p_cpu_out_h);
        else
            cpu_pool->start(ed, jobs.data(), (int) jobs.size(), p_lat_h, m_cpu, p_cpu_out_h);
    }
    struct Batch {
        int64_t j0, j1;
        int g0, g1;
    };
    std::vector<Batch> batches;
    const int64_t k0 = streamer.count.load(std::memory_order_relaxed);
    int64_t k1 = k0;
    for (int e : dma_exps) {
        const size_t id = row + (size_t) e;
        const int64_t rel = k1 - k0;
        if (rel % kStreamBatch == 0) batches.push_back({k1, k1, ng, ng});
        streamer.src[(size_t) k1] = exp_src[id];
        streamer.mapped[(size_t) k1] = exp_mapped[id];
        streamer.pinned[(size_t) k1] = exp_direct[id];
        streamer.bytes[(size_t) k1] = block_size_of((int) id);
        streamer.ready[(size_t) k1].store(exp_direct[id], std::memory_order_relaxed);
        add_groups(e, (int) (k1 % ring_n));
        batches.back().j1 = ++k1;
        batches.back().g1 = ng;
    }
    if (k1 > k0) streamer.publish(k1);
    std::atomic_thread_fence(std::memory_order_release);   // the groups are read from host memory by the launches below
    if (native_iq) K::quantize_q8_1_rows(p_lat, n, g.latent, p_act_q8, st, false);
    else half_of_bf16r(p_lat, p_lat16, (int64_t) n * ed.latent, st);
    auto launch = [&](const uint8_t* const* tabs, int g0, int g1) {
        if (native_iq) {
            native_part_groups(eb, p_groups_h + g0, g1 - g0, tabs, n, p_act_q8, p_rw, p_y);
            return;
        }
        for (int a = g0; a < g1; a += kLaunchGroups)
            experts_groups_wide(ed, tabs, p_groups, p_lat16, p_rw, p_h, reinterpret_cast<float*>(p_y), a,
                                std::min(g1, a + kLaunchGroups), st);
    };
    pmark(P_MOE_VRAM);
    if (n_res > 0) launch(native_iq ? tab_host.data() + row : dev_tabs + row, 0, n_res);
    (void) cudaStreamQuery(st);
    pmark(P_MOE_DMA);
    for (const Batch& bt : batches) {
        const auto ps0 = std::chrono::steady_clock::now();
        const int64_t j_last = bt.j1 - 1;
        streamer.wait_issued(j_last);
        CKT(cudaStreamWaitEvent(st, s_copied[j_last % ring_n], 0));
        if (pp_on) pp_host_stage_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ps0).count();
        launch(native_iq ? ring_ptr.data() : slot_tab, bt.g0, bt.g1);
        for (int64_t j = bt.j0; j < bt.j1; ++j) CKT(cudaEventRecord(s_free[j % ring_n], st));
        streamer.consumed.store(bt.j1, std::memory_order_release);
        (void) cudaStreamQuery(st);
    }
    pmark(P_MOE_CPU);
    if (has_cpu) {
        const auto pc0 = std::chrono::steady_clock::now();
        cpu_pool->wait();
        if (pp_on) pp_host_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pc0).count();
        CKT(cudaMemcpyAsync(p_cpu_rows_d, p_cpu_out_h, (size_t) m_cpu * g.latent * sizeof(float), cudaMemcpyHostToDevice, st));
    }
    if (pp_on) {
        pp_vram += n_res;
        pp_dma += k1 - k0;
        pp_cpu += (int64_t) jobs.size();
    }
}

// One prompt part of n <= part_cap rows: every layer runs its sub-chunks in order (GDP state and KV advance as in the
// per-chunk path), and a MoE layer's routed experts run once over the part between its two halves.
bool Engine::Impl::run_part(const int32_t* tokens, int n, int64_t pos, std::string& err) {
    using clk = std::chrono::steady_clock;
    const int H = g.hidden, W = g.streams, TK = g.top_k;
    const size_t NB = B.size();
    try {
        pp_on = prof_on;
        const auto pr0 = clk::now();
        commit_adapt_if_ready(/*wait=*/true);
        lend_slots();
        const auto pr1 = clk::now();

        auto each = [&](auto&& fn) {
            for (int t0 = 0; t0 < n; t0 += kChunk) fn(t0, std::min(kChunk, n - t0));
        };
        auto xn_at = [&](int t0) { return p_xn + (size_t) t0 * H; };
        auto S_at = [&](int t0) { return p_S + (size_t) t0 * W * H; };
        const auto pr_em0 = clk::now();
        each([&](int t0, int c) {
            pmark(P_EMBED);
            gather_embed(tokens + t0, c, /*to_dev=*/false);   // read in place: an upload would queue behind the expert copies
            pmark(P_WIDE);
            wide_broadcast_b16(embd_out_d, S_at(t0), c, wd, st);
            wide_write_read_b16(wd, c, S_at(t0), nullptr, WideRead{B[0].attn.read, B[0].attn.norm, xn_at(t0)}, nullptr, st);
            CKT(cudaStreamSynchronize(st));   // embd_out_h is refilled by the next sub-chunk
        });
        const auto pr_st0 = clk::now();
        size_t max_stream = 0;
        for (BlockW& b : B) {
            if (b.plan.ffn != Ffn::Moe) continue;
            const size_t row = (size_t) b.expert_block * kExperts;
            for (int e = 0; e < kExperts; ++e)
                if (!resident[row + e]) ++max_stream;
        }
        int device = 0;
        CKT(cudaGetDevice(&device));
        streamer.start(device, max_stream);
        const auto pr_ly0 = clk::now();
        for (size_t i = 0; i < NB; ++i) {
            BlockW& b = B[i];
            const bool is_last = i + 1 == NB;
            auto next_at = [&](int t0) {
                return !is_last ? WideRead{B[i + 1].attn.read, B[i + 1].attn.norm, xn_at(t0)} : WideRead{readout, out_norm, xo};
            };
            const WideRead* next2 = nullptr;
            WideRead raw{readout, nullptr, nullptr};
            each([&](int t0, int c) {
                // shortcut_moe_pos1: read MoE shortcut from block input streams before the mixer writes S_at(t0).
                if (b.plan.ffn == Ffn::Moe) {
                    pmark(P_WIDE);
                    wide_write_read_b16(wd, c, S_at(t0), nullptr, {b.shortcut.read, b.shortcut.norm, xs}, nullptr, st);
                }
                if (b.plan.mixer == Mixer::Gdp) gdp_mixer(b, xn_at(t0), c, false);
                else attn_mixer(b, xn_at(t0), c, pos + t0);
                raw.out = p_extra + (size_t) (1 + t0) * H;
                next2 = (is_last && mtp_on) ? &raw : nullptr;
                const WideWrite wa{upd, nullptr, b.attn.write, b.attn.keep};
                pmark(P_WIDE);
                if (b.plan.ffn == Ffn::None) {
                    wide_write_read_b16(wd, c, S_at(t0), &wa, next_at(t0), next2, st);
                    return;
                }
                const WideRead r1{b.ffn.read, b.ffn.norm, xf};
                if (b.plan.ffn == Ffn::Dense) {
                    wide_write_read_b16(wd, c, S_at(t0), &wa, r1, nullptr, st);
                    dense_ffn(b, xf, c);
                    const WideWrite wf{upd, nullptr, b.ffn.write, b.ffn.keep};
                    pmark(P_WIDE);
                    wide_write_read_b16(wd, c, S_at(t0), &wf, next_at(t0), next2, st);
                    return;
                }
                wide_write_read_b16(wd, c, S_at(t0), &wa, r1, nullptr, st);
                pmark(P_MOE_ROUTE);
                K::RouterArgs ra;
                ra.n_expert = g.n_expert;
                ra.n_embd = H;
                ra.k = TK;
                ra.weight_scale = g.routed_scale;
                ra.gate = K::RouterGate::Sigmoid;
                int32_t* ids_at = p_ids + (size_t) t0 * TK;
                float* rw_at = p_rw + (size_t) t0 * TK;
                if (b.gate_bf) K::router_bf16(xs, b.gate_bf, b.bias, c, ra, rlog, ids_at, rw_at, st);
                else K::router(xs, b.gate_f, b.bias, c, ra, rlog, ids_at, rw_at, st);
                linear_mat(xs, b.down, p_lat + (size_t) t0 * g.latent, c, true);
                pmark(P_MOE_SHARED);
                float* const upd_keep = upd;
                upd = p_ush + (size_t) t0 * H;
                moe_shared(b, xf, c);
                upd = upd_keep;
            });
            if (b.plan.ffn != Ffn::Moe) continue;
            part_experts(b, n);
            each([&](int t0, int c) {
                pmark(P_MOE_UP);
                if (part_cpu_used) {
                    experts_combine_hybrid_bf16_map(ed, p_y + (size_t) t0 * TK * g.latent, p_gpu_mask + (size_t) t0 * TK,
                                                    p_cpu_rows_d, p_cpu_map_d + t0, lat2, c, st);
                } else {
                    experts_combine_bf16(ed, p_y + (size_t) t0 * TK * g.latent, lat2, c, st);
                }
                K::rms_norm_rows(lat2, b.routed_norm, c, g.latent, wd.eps, lat, st);
                round_bf16(lat, (int64_t) c * g.latent, st);
                linear_mat(lat, b.up, routed, c, true);
                raw.out = p_extra + (size_t) (1 + t0) * H;
                next2 = (is_last && mtp_on) ? &raw : nullptr;
                const WideWrite wf{p_ush + (size_t) t0 * H, routed, b.ffn.write, b.ffn.keep};
                pmark(P_WIDE);
                wide_write_read_b16(wd, c, S_at(t0), &wf, next_at(t0), next2, st);
            });
        }
        pmark(P_N);
        const auto pr2 = clk::now();
        CKT(cudaStreamSynchronize(st));
        const auto pr3 = clk::now();
        streamer.finish();
        if (pp_on) {
            log::info("mistral5", "part host: setup %.1f ms, embed %.1f ms, str_start %.1f ms, layers %.1f ms, tail sync %.1f ms, finish %.1f ms",
                      std::chrono::duration<double, std::milli>(pr1 - pr0).count(),
                      std::chrono::duration<double, std::milli>(pr_st0 - pr_em0).count(),
                      std::chrono::duration<double, std::milli>(pr_ly0 - pr_st0).count(),
                      std::chrono::duration<double, std::milli>(pr2 - pr_ly0).count(),
                      std::chrono::duration<double, std::milli>(pr3 - pr2).count(),
                      std::chrono::duration<double, std::milli>(clk::now() - pr3).count());
            pp_collect();
            pp_wall_ms += std::chrono::duration<double, std::milli>(clk::now() - pr0).count();
            pp_chunks += 1;
            pp_tokens += n;
        }
        pp_on = false;
    } catch (const std::exception& e) {
        streamer.finish();
        pp_on = false;
        pp_reg.clear();
        err = e.what();
        return false;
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
    const auto t0 = std::chrono::steady_clock::now();
    if (D.part_plan_cap >= kPartMin && D.part_cap == 0 && !D.part_alloc_failed && n >= kPartMin) {
        std::string perr;
        if (!D.alloc_part(perr)) {
            D.part_alloc_failed = true;
            D.lend_n = 0;
            log::warn("mistral5", "prompt parts unavailable: %s; using 320-row chunks", perr.c_str());
        }
    }
    if (D.part_cap > 0 && n >= kPartMin) {
        if (!D.part_hole_evicted && !D.evict_part_slots(err)) return false;
        D.p_seq = 0;
        *D.p_flag_h = 0;
        CK(cudaMemsetAsync(D.p_seq_d, 0, sizeof(uint32_t), D.st));
        // equal parts of at most part_cap rows
        const int parts = (n + D.part_cap - 1) / D.part_cap, per = (n + parts - 1) / parts;
        const int H = D.g.hidden;
        for (int at = 0; at < n; at += per) {
            const int c = std::min(per, n - at);
            if (!D.run_part(tokens + at, c, pos + at, err)) return false;
            if (!D.mtp_on) continue;
            // the MTP reads (token q + 1, hidden q): p_extra row 0 holds the pending hidden of position pos + at - 1
            if (D.pend) CK(cudaMemcpyAsync(D.p_extra, D.pend_h, H * 4, cudaMemcpyDeviceToDevice, D.st));
            const int64_t q_end = pos + at + c - 1;   // the last row has no next token yet
            for (int64_t q = D.pend ? pos + at - 1 : pos + at; q < q_end; q += kChunk) {
                const int m = (int) std::min<int64_t>(kChunk, q_end - q);
                if (!D.mtp_feed(tokens + (q - pos) + 1, D.p_extra + (size_t) (q - pos - at + 1) * H, m, q, false, err)) return false;
            }
            CK(cudaMemcpyAsync(D.pend_h, D.p_extra + (size_t) c * H, H * 4, cudaMemcpyDeviceToDevice, D.st));
            D.pend = true;
        }
    } else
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
    if (D.prof_on && D.pp_chunks > 0) {
        CK(cudaStreamSynchronize(D.st));
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        static const char* const names[Impl::P_N] = {"embed", "wide", "gdp_proj", "gdp_recur", "gdp_out", "att_proj",
                                                     "att_index", "att_mqa", "att_out", "dense", "moe_route", "moe_shared",
                                                     "moe_plan", "moe_vram", "moe_dma", "moe_cpu", "moe_up", "head"};
        std::string regs;
        double gpu = 0;
        for (int r = 0; r < Impl::P_N; ++r) {
            char buf[48];
            std::snprintf(buf, sizeof buf, " %s=%.1f", names[r], D.pp_ms[r]);
            regs += buf;
            gpu += D.pp_ms[r];
        }
        log::info("mistral5", "prefill profile: %lld tokens at %lld, %lld chunks, %.1f ms (%.1f tok/s), forward %.1f ms, mtp+rest %.1f ms",
                  (long long) D.pp_tokens, (long long) pos, (long long) D.pp_chunks, wall, D.pp_tokens * 1000.0 / wall,
                  D.pp_wall_ms, wall - D.pp_wall_ms);
        log::info("mistral5", "prefill regions ms:%s (sum %.1f, span %.1f, %lld failed)", regs.c_str(), gpu, D.pp_span_ms,
                  (long long) D.pp_fail);
        D.pp_span_ms = 0;
        D.pp_fail = 0;
        log::info("mistral5", "prefill host: stage %.1f ms, waits %.1f ms; per chunk: %.1f dma experts, %.1f cpu jobs, %.1f vram groups",
                  D.pp_host_stage_ms, D.pp_host_wait_ms, (double) D.pp_dma / D.pp_chunks, (double) D.pp_cpu / D.pp_chunks,
                  (double) D.pp_vram / D.pp_chunks);
        Impl::Streamer& sm = D.streamer;
        log::info("mistral5", "prefill stream: copy ram %.1f ms, mapped %.1f ms (%lld blobs), issuer waits slot %.1f ms, copy %.1f ms",
                  sm.ns_ram.exchange(0) / 1e6, sm.ns_map.exchange(0) / 1e6, (long long) sm.n_map.exchange(0),
                  sm.ns_wait_slot.exchange(0) / 1e6, sm.ns_wait_ready.exchange(0) / 1e6);
        std::fill(D.pp_ms, D.pp_ms + Impl::P_N, 0.0);
        D.pp_host_stage_ms = D.pp_host_wait_ms = D.pp_wall_ms = 0;
        D.pp_dma = D.pp_cpu = D.pp_vram = D.pp_chunks = D.pp_tokens = 0;
    }
    return true;
}

bool Engine::prefill_embeddings(const float* rows, int n, int64_t pos, std::string& err) {
    Impl& D = *d_;
    if (!rows || n < 1) {
        err = "mistral5: a picture of no rows";
        return false;
    }
    D.ext_tok.assign((size_t) n, D.img_token);
    D.ext_rows = rows;
    struct ClearExt {
        const float*& p;
        ~ClearExt() { p = nullptr; }
    } clear{D.ext_rows};
    return prefill(D.ext_tok.data(), n, pos, err);
}

bool Engine::vision_active() const { return d_->vis_on; }

bool Engine::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err) {
    Impl& D = *d_;
    if (!D.vis_on) {
        err = "mistral5: started without --vision";
        return false;
    }
    try {
        D.restore_lent();
        D.commit_adapt_if_ready(/*wait=*/true);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    CK(cudaStreamSynchronize(D.st));
    std::vector<float> brk((size_t) D.g.hidden), end((size_t) D.g.hidden);
    D.embed_row(D.img_break, brk.data());
    D.embed_row(D.img_end, end.data());
    return D.vis.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
}

bool Engine::decode(const int32_t* tokens, int n, int64_t pos, std::string& err) {
    Impl& D = *d_;
    try {
        D.restore_lent();
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (!D.restore_part_slots(err)) return false;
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
        if (draft_head.is_q8) {
            rms_norm_q8_sm86(dh, mtp_norm, x_q8_1, H, 1, wd.eps, false, st);
            q8_gemv_sm86(draft_head.q8_planes, x_q8_1, mtp_logit, H, draft_vocab_rows, 1, Q8Epilogue::Plain, g.clamp, st);
        } else {
            K::rms_norm_rows(dh, mtp_norm, 1, H, wd.eps, xo, st);
            linear_mat(xo, draft_head, mtp_logit, 1, false);
        }
        if (draft_map_d) {
            pick_prob_map_d2h_signal(mtp_logit, draft_vocab_rows, draft_map_d, &mapped_pick_d->tok, &mapped_pick_d->prob,
                                     &mapped_pick_d->flag, d_pick_seq, st);
        } else {
            K::SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.f;
            K::sample_tokens(mtp_logit, 1, draft_vocab_rows, nullptr, 0, sp, pick, st);
            pick_prob_d2h_signal(mtp_logit, draft_vocab_rows, pick, &mapped_pick_d->tok, &mapped_pick_d->prob,
                                 &mapped_pick_d->flag, d_pick_seq, st);
        }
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
            mtp_pick_prob = mapped_pick_h->prob;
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
        if (draft) {
            attn_mixer(mtp, xn, n, pos0);
            K::add_inplace(S, upd, (int64_t) n * H, st);
            K::rms_norm_rows(S, mtp.ffn_norm_f, n, H, wd.eps, xf, st);
            K::rms_norm_rows(S, mtp.shortcut_norm_f, n, H, wd.eps, xs, st);
            round_bf16(xf, (int64_t) n * H, st);
            round_bf16(xs, (int64_t) n * H, st);
            moe_ffn(mtp, xf, xs, n);
            K::add_inplace(S, upd, (int64_t) n * H, st);
            K::add_inplace(S, routed, (int64_t) n * H, st);
            CK(cudaMemcpyAsync(dh, S + (size_t) (n - 1) * H, H * 4, cudaMemcpyDeviceToDevice, st));
            if (draft_head.is_q8) {
                rms_norm_q8_sm86(dh, mtp_norm, x_q8_1, H, 1, wd.eps, false, st);
                q8_gemv_sm86(draft_head.q8_planes, x_q8_1, mtp_logit, H, draft_vocab_rows, 1, Q8Epilogue::Plain, g.clamp, st);
            } else {
                K::rms_norm_rows(dh, mtp_norm, 1, H, wd.eps, xo, st);
                linear_mat(xo, draft_head, mtp_logit, 1, false);
            }
            if (draft_map_d) {
                pick_prob_map_d2h_signal(mtp_logit, draft_vocab_rows, draft_map_d, &mapped_pick_d->tok,
                                         &mapped_pick_d->prob, &mapped_pick_d->flag, d_pick_seq, st);
                CK(cudaStreamSynchronize(st));
                pin_pick[0] = mapped_pick_h->tok;
                mtp_pick_prob = mapped_pick_h->prob;
            } else {
                K::SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.f;
                K::sample_tokens(mtp_logit, 1, draft_vocab_rows, nullptr, 0, sp, pick, st);
                CK(cudaMemcpyAsync(pin_pick, pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            }
        } else {
            mtp_kv_update(mtp, xn, n, pos0);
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
    try {
        D.restore_lent();
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (!D.restore_part_slots(err)) return false;
    if (!D.mtp_on) {
        err = "mistral5: no drafter active";
        return false;
    }
    D.pending_drafts = 0;
    if (D.tap_n < 1 || pos - D.tap_pos < 1) return true;
    n = std::min(n, kMaxWindow - 1);
    const auto td0 = D.prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!D.mtp_catch_up(anchor, pos, true, err)) return false;
    int32_t tok = D.pin_pick[0];
    float prob = D.mtp_pick_prob;
    for (int j = 0; j < n; ++j) {
        D.draft_ids[j] = tok;
        D.draft_conf[j] = prob;
        D.pending_drafts = j + 1;
        if (j + 1 == n) break;
        if (!D.mtp_feed(&tok, D.dh, 1, pos + j, true, err)) return false;
        tok = D.pin_pick[0];
        prob = D.mtp_pick_prob;
    }
    if (D.prof_on) {
        D.prof_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        ++D.prof_drafts;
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
