// basalt/models/mistral5/kernels.hpp - the device kernels of Mistral 5 Nano that no Basalt kernel covers.
//
//   wide_*          the three-stream residual: embedding broadcast, write + read + RMSNorm, readout
//   clamped_relu2   relu(s * tanh(x / s))^2
//   gdp_*           Gated DeltaProduct: causal conv + SiLU, the Householder recurrence, the gated per-head norm
//   index_*         the DSA indexer: E4M3 quantisation of q and k, logits, top-k
//   sparse_mqa      one-KV-head attention over an index list, no rope
//   experts_*       non-gated MXFP4 routed experts, grouped by expert
//
// Activations are fp32 device pointers holding values the reference keeps in bf16 (each kernel rounds where the reference
// rounds); weights are BF16 as stored (uint16_t). A call takes T tokens (any T >= 1); a token's result does not depend on
// T or on its place in the window. `stream` may be null (the call then synchronises).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

// ----------------------------------------------------------------------------------------------- wide residual

struct WideDims {
    int hidden = 3072;
    int streams = 3;
    float max_forget = 0.1f;  ///< `residual.wide_residual.retention.max_forget`
    float eps = 1e-5f;
};

/// streams[t][s * hidden + i] = x[t][i] for every stream s.
void wide_broadcast(const float* x, float* streams, int n_tokens, const WideDims& d, void* stream);

struct WideWrite {
    const float* update;               ///< [T][hidden]
    const float* extra;                ///< [T][hidden] added to update first, or null
    const uint16_t* write_logit;       ///< [streams] bf16
    const uint16_t* retention_logit;   ///< [streams] bf16
};

struct WideRead {
    const uint16_t* read_logit;  ///< [streams] bf16
    const uint16_t* norm_w;      ///< [hidden] bf16
    float* out;                  ///< [T][hidden]
};

/// One launch: optionally write `write` into the streams (in place), then read each of `read1` and `read2` (may be null)
/// from the written streams: out = bf16(rmsnorm(bf16(sum_s bf16(sigmoid(logit_s)) * x_s)) * w).
void wide_write_read(const WideDims& d, int n_tokens, float* streams, const WideWrite* write, const WideRead& read1,
                     const WideRead* read2, void* stream);

/// bf16 stream storage variants (same bits as the float streams: every stored value is bf16-rounded).
void wide_broadcast_b16(const float* x, uint16_t* streams, int n_tokens, const WideDims& d, void* stream);
void wide_write_read_b16(const WideDims& d, int n_tokens, uint16_t* streams, const WideWrite* write, const WideRead& read1,
                         const WideRead* read2, void* stream);

// ------------------------------------------------------------------------------------------------- activation

/// out = relu(scale * tanh(x / scale))^2. round_mid: the clamped value is rounded to bf16 before the ReLU and square (the
/// routed experts' form); otherwise only the result is rounded (the dense FFNs' form).
void clamped_relu2(const float* x, float* out, int64_t n, float scale, bool round_mid, void* stream);

// ------------------------------------------------------------------------------------------------------ GDP

struct GdpDims {
    int heads = 24;     ///< q, k and v heads
    int k_dim = 128;
    int v_dim = 64;
    int hh = 3;         ///< Householder updates per token
    int conv = 4;       ///< conv kernel width (history is conv - 1 inputs)
    float eps = 1e-5f;  ///< the gated norm's
    int channels() const { return heads * k_dim + heads * hh * k_dim + heads * hh * v_dim; }  ///< q | k | v
    int out_dim() const { return heads * v_dim; }
};

/// y[t][c] = bf16(silu(sum_j w[c][j] * u[t - 3 + j][c])), u the inputs preceded by the history. hist is [channels][conv - 1]
/// fp32, oldest first; hist_out receives the history after the first n_keep tokens (may alias hist_in; n_keep 0 leaves it).
void gdp_conv(const GdpDims& d, const float* qkv, const uint16_t* conv_w, const float* hist_in, float* hist_out, int n_keep,
              float* y, int n_tokens, void* stream);

/// The recurrence over one sequence. qkv: gdp_conv's output [T][channels]. db: [T][heads + heads * hh] decay logits then
/// beta logits (bf16 values). z: [T][out_dim] the output gate. state: [heads][v_dim][k_dim] fp32; state_out receives the
/// state after the first n_keep tokens (may alias state_in). y: [T][out_dim], the per-head gated RMS norm of the output.
void gdp_recur(const GdpDims& d, const float* qkv, const float* db, const float* z, const uint16_t* a_log,
               const uint16_t* dt_bias, const uint16_t* o_norm_w, const float* state_in, float* state_out, int n_keep,
               float* y, int n_tokens, void* stream);

// -------------------------------------------------------------------------------------------------- indexer

struct IndexDims {
    int heads = 4;
    int dim = 128;
    int topk = 2048;
    float eps = 1e-6f;
};

/// Quantise the indexer's q: per (token, head) an E4M3 vector with a power-of-two scale (amax floor 1e-10).
/// wq[t][h] = w[t][h] * scale * dim^-0.5 * heads^-0.5. q: [T][heads][dim]; q8: same shape; w, wq: [T][heads].
void index_q_prep(const IndexDims& d, const float* q, const float* w, uint8_t* q8, float* wq, int n_tokens, void* stream);

/// LayerNorm(k) (weight and bias bf16), rounded to bf16, quantised as above, written at position pos0 + t of the cache:
/// k_codes [cap][dim], k_scale [cap].
void index_k_write(const IndexDims& d, const float* k, const uint16_t* ln_w, const uint16_t* ln_b, uint8_t* k_codes,
                   float* k_scale, int pos0, int n_tokens, void* stream);

/// Scratch bytes for multi-block index_topk selection; pass nullptr scratch to force the single-block selector.
size_t index_topk_scratch_bytes();

/// Token t attends positions 0 .. pos0 + t. idx [T][topk] receives the chosen positions (all of them when there are no more
/// than topk), padded with -1. logits: workspace [T][ctx_max] fp32, ctx_max >= pos0 + T.
void index_topk(const IndexDims& d, const uint8_t* q8, const float* wq, const uint8_t* k_codes, const float* k_scale,
                int pos0, int n_tokens, float* logits, int ctx_max, int32_t* idx, void* scratch, void* stream);

// ----------------------------------------------------------------------------------------------------- linear

/// y [T][n_out] = bf16(x [T][n_in]) . w^T for a BF16 weight w [n_out][n_in], fp32 accumulation, y rounded to bf16 when
/// round_out. For the prompt path; n_in a multiple of 32. One token at a time is bf16_gemv's.
void bf16_linear(const float* x, const uint16_t* w, float* y, int n_tokens, int n_in, int n_out, bool round_out, void* stream);
/// bf16_linear writing row t at y + t * ldy (ldy >= n_out), for a segment of a joined dense output.
void bf16_linear_strided(const float* x, const uint16_t* w, float* y, int n_tokens, int n_in, int n_out, int64_t ldy,
                         bool round_out, void* stream);

enum class Q8Epilogue : int { Plain = 0, Bf16 = 1, ClampedRelu2 = 2 };

struct Q8Seg5 {
    int n = 0;            ///< 1 .. 5 segments
    int row0[5] = {};
    int n_out[5] = {};
    float* y[5] = {};
};

/// Bytes needed for the aligned sm_86 Q8_1 activation buffer (int8 codes + fp32 block scales).
size_t q8_act_sm86_bytes(int n_in, int n_tokens);
/// Quantize float [n_tokens][n_in] into the aligned sm_86 Q8_1 activation buffer.
void q8_quantize_sm86(const float* x, void* x_act, int n_in, int n_tokens, void* stream);
/// Fused RMSNorm(x, w, eps) -> optional bf16 round -> aligned sm_86 Q8_1 quantization (n_in multiple of 32, <= 4096).
void rms_norm_q8_sm86(const float* x, const float* w, void* x_act, int n_in, int n_tokens, float eps, bool round_bf16,
                      void* stream);
/// sm_86 streaming Q8_0 planes GEMV for n_tokens in 1..4 with fused epilogue (Plain, Bf16, ClampedRelu2).
void q8_gemv_sm86(const void* w_planes, const void* x_act, float* y, int n_in, int n_out, int n_tokens,
                  Q8Epilogue epi, float clamp, void* stream);
/// sm_86 streaming Q8_0 planes GEMV across up to 5 segments sharing one input vector (n_tokens in 1..4).
void q8_gemv_sm86_segments(const void* w_planes, int total_rows, const Q8Seg5& seg, const void* x_act,
                           int n_in, int n_tokens, Q8Epilogue epi, float clamp, void* stream);

// -------------------------------------------------------------------------------------------------- attention

struct AttnDims {
    int heads = 16;
    int dim = 256;
    float scale = 0.0625f;
};

/// out[t][h][:] = softmax_s(scale * q[t][h] . k[idx]) v[idx] over the valid (>= 0) entries of idx[t]. q, out: [T][heads][dim]
/// fp32 (out rounded to bf16); kc, vc: bf16 caches [pos][dim]; idx: [T][topk].
/// ws: sparse_mqa_ws_floats(topk, n_tokens) floats (may be null when that is 0). The split of the list depends on topk only.
void sparse_mqa(const AttnDims& d, const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* idx, int topk,
                float* out, int n_tokens, float* ws, void* stream);
size_t sparse_mqa_ws_floats(int topk, int n_tokens);

/// The int8 K/V cache: per position `dim` signed codes and an fp16 scale (bits) per kKvGroup channels, codes and scales in
/// separate planes. A value is code * scale.
constexpr int kKvGroup = 64;

/// sparse_mqa over the int8 caches: kq, vq [pos][dim] codes; ks, vs [pos][dim / kKvGroup] fp16 scales. K is widened to bf16
/// for the Q.K^T product; V is widened to fp32.
void sparse_mqa_int8(const AttnDims& d, const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq,
                     const uint16_t* vs, const int32_t* idx, int topk, float* out, int n_tokens, float* ws, void* stream);

// ---------------------------------------------------------------------------------------------------- experts

struct ExpertDims {
    int latent = 768;
    int ffn = 4096;
    int top_k = 10;
    int n_expert = 512;
    float clamp = 16.0f;
};

constexpr int kExpertGroupRows = 8;  ///< pairs of one expert a block handles together

/// One expert's blob: w1 qs [ffn][latent / 2] u8 (low nibble first), w1 sc [ffn][latent / 32] E8M0, w2 qs [latent][ffn / 2],
/// w2 sc [latent][ffn / 32]. Each part starts where the one before ends.
constexpr size_t expert_blob_bytes(const ExpertDims& d) {
    return (size_t) d.ffn * (d.latent / 2) + (size_t) d.ffn * (d.latent / 32) + (size_t) d.latent * (d.ffn / 2) +
           (size_t) d.latent * (d.ffn / 32);
}

struct ExpertGroup {
    int32_t expert;
    int32_t n;                         ///< pairs in this group, 1 .. kExpertGroupRows
    int32_t pair[kExpertGroupRows];    ///< token * top_k + slot
};

/// Groups the T * top_k (token, slot) pairs by expert, at most kExpertGroupRows each, in pair order. groups holds up to
/// T * top_k entries; n_groups (device int) receives the count.
void experts_plan(const ExpertDims& d, const int32_t* ids, int n_tokens, ExpertGroup* groups, int32_t* n_groups,
                  void* stream);

/// out[t] = sum_j weights[t][j] * w2(act(w1 x[t])) for the experts ids[t][j], accumulated slot by slot in fp32, rounded to
/// bf16. x, out: [T][latent]. blobs[e]: the blob of expert e on the device (null: the expert is absent and contributes 0).
/// h_ws: [T * top_k][ffn] bf16 workspace; y_ws: [T * top_k][latent] fp32 workspace.
void experts_forward(const ExpertDims& d, const uint8_t* const* blobs, const ExpertGroup* groups, const int32_t* n_groups,
                     const float* x, const float* weights, int n_tokens, uint16_t* h_ws, float* y_ws, float* out,
                     void* stream);

/// experts_forward in parts, for a caller that brings the blobs in by batches: experts_groups fills y_ws for the groups
/// [first, end) of experts_plan's order (only blobs[] of their experts are read), experts_combine sums y_ws into out.
/// h_by_group: when true, h_ws row for entry rr of group g is (g - first) * kExpertGroupRows + rr (smaller prompt workspace).
void experts_groups(const ExpertDims& d, const uint8_t* const* blobs, const ExpertGroup* groups, const int32_t* n_groups,
                    const float* x, const float* weights, int n_tokens, uint16_t* h_ws, float* y_ws, int first, int end,
                    void* stream, bool h_by_group = false);

/// Apply the router weights and BF16 rounding to native-IQ expert outputs: y_ws[p][:] = bf16(y_ws[p][:] * weights[p])
/// for pairs p whose gpu_mask[p] is nonzero (gpu_mask may be null: every pair).
void experts_weight_bf16(const ExpertDims& d, float* y_ws, const float* weights, const uint8_t* gpu_mask, int n_pairs,
                         void* stream);
/// Weight and BF16-round compact native expert outputs [n_entries][latent] into the wide bf16 workspace at their pair rows.
void experts_weight_bf16_scatter(const ExpertDims& d, const float* y_ws, const float* weights, const int32_t* pairs,
                                 uint16_t* y16, int n_entries, void* stream);

constexpr int kExpertGroupRowsW = 32;  ///< pairs of one expert handled together on the wide prompt path

struct ExpertGroupW {
    int32_t expert;
    int32_t n;
    int32_t pair[kExpertGroupRowsW];
};

/// Convert fp32 activations to fp16(bf16r(x)) once before wide expert launches.
void half_of_bf16r(const float* x, uint16_t* out, int64_t n, void* stream);

/// Wide grouped MXFP4 experts for prompt parts (kExpertGroupRowsW pairs/group, pre-converted fp16 inputs, h by group).
void experts_groups_wide(const ExpertDims& d, const uint8_t* const* blobs, const ExpertGroupW* groups, const uint16_t* x16,
                         const float* weights, uint16_t* h_ws, float* y_ws, int first, int end, void* stream);
/// Combines a wide expert pass whose y_ws is stored as bf16 [T * top_k][latent] (bits, exact bf16r values).
void experts_combine_bf16(const ExpertDims& d, const uint16_t* y16, float* out, int n_tokens, void* stream);
/// Hybrid combine for the bf16 wide workspace: sums masked GPU slots with cpu_add [T][latent] and rounds to bf16.
void experts_combine_hybrid_bf16(const ExpertDims& d, const uint16_t* y16, const uint8_t* gpu_mask, const float* cpu_add,
                                float* out, int n_tokens, void* stream);
/// Hybrid bf16 combine with a per-token dense map into compact CPU rows (-1 when the token has no CPU expert).
void experts_combine_hybrid_bf16_map(const ExpertDims& d, const uint16_t* y16, const uint8_t* gpu_mask,
                                     const float* cpu_compact, const int32_t* cpu_row, float* out, int n_tokens,
                                     void* stream);
void experts_combine(const ExpertDims& d, const float* y_ws, float* out, int n_tokens, void* stream);
/// Hybrid combine: sums GPU-computed slots (where gpu_mask[t * top_k + j] != 0) from y_ws plus optional cpu_add [T][latent],
/// rounded to bf16 into out [T][latent].
void experts_combine_hybrid(const ExpertDims& d, const float* y_ws, const uint8_t* gpu_mask, const float* cpu_add,
                            float* out, int n_tokens, void* stream);

// ------------------------------------------------------------------------------------------------------ glue

/// out[t] = bf16 row tokens[t] of table [vocab][hidden] widened to fp32. The table may be mapped host memory.
void embed_gather(const uint16_t* table, const int32_t* tokens, float* out, int n_tokens, int hidden, void* stream);

/// x[i] = bf16(x[i]) in place.
void round_bf16(float* x, int64_t n, void* stream);
/// dst[r][i] = src[ids[r]][i] for r < n_rows, i < width.
void gather_rows_flat(const float* src, const int32_t* ids, float* dst, int n_rows, int width, void* stream);
/// dst[r][0..row_bytes) = src row ids[r] (each row src_stride bytes), copied as bytes (draft head rows).
void gather_rows_bytes(const void* src, size_t src_stride, const int32_t* ids, void* dst, int n_rows, size_t row_bytes,
                       void* stream);
/// LayerNorm with weight and bias over each of `n_rows` rows of width `n`, summed in double.
void layernorm_rows(const float* x, const float* w, const float* b, int n_rows, int n, float eps, float* out, void* stream);
/// heat[ids[i]] += 1 for i < n: how often the router picked each expert of one block.
void count_experts(const int32_t* ids, int n, uint32_t* heat, void* stream);

/// kc[pos0 + t], vc[pos0 + t] = bf16(k[t]), bf16(v[t]) for [T][dim] fp32 inputs.
void kv_store(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int pos0, int n_tokens, int dim, void* stream);
/// The int8 form of kv_store: each group of kKvGroup values x = bf16(k[t]) (and of v) gets the scale s = fp16(amax / 127) and
/// the codes clamp(rint(x / s), -127, 127) (0 when s is 0). dim a multiple of kKvGroup.
void kv_store_int8(const float* k, const float* v, int8_t* kq, uint16_t* ks, int8_t* vq, uint16_t* vs, int pos0,
                   int n_tokens, int dim, void* stream);

/// Copy decode MoE routing outputs (ids, rw, lat) directly to mapped host memory and publish incremented d_seq to
/// h_flag_dev with system-scope memory fence. Static parameters allow capture inside decode CUDA graphs.
void moe_d2h_signal(const int32_t* ids, const float* rw, const float* lat, int np, int lat_floats,
                    int32_t* h_ids_dev, float* h_rw_dev, float* h_lat_dev, uint32_t* h_flag_dev, uint32_t* d_seq,
                    void* stream);

/// Copy one sampled token id to mapped host memory and publish incremented d_seq to h_flag_dev with system fence.
void pick_d2h_signal(const int32_t* pick, int32_t* h_pick_dev, uint32_t* h_flag_dev, uint32_t* d_seq, void* stream);
/// The greedy pick and its softmax probability from `logits[0..n_vocab)`, copied to mapped host memory with the flag.
void pick_prob_d2h_signal(const float* logits, int n_vocab, const int32_t* pick, int32_t* h_pick_dev, float* h_prob_dev,
                          uint32_t* h_flag_dev, uint32_t* d_seq, void* stream);
/// The greedy pick over a draft vocabulary subset (`logits` rows mapped by `map`, null = identity) and its probability over
/// the scored subset, copied to mapped host memory with the flag.
void pick_prob_map_d2h_signal(const float* logits, int n_vocab, const int32_t* map, int32_t* h_pick_dev, float* h_prob_dev,
                              uint32_t* h_flag_dev, uint32_t* d_seq, void* stream);

/// Copy n routing ids to mapped host memory and publish incremented d_seq to h_flag_dev with system fence.
void ids_d2h_signal(const int32_t* ids, int n, int32_t* h_ids_dev, uint32_t* h_flag_dev, uint32_t* d_seq, void* stream);

}  // namespace basalt::models::mistral5
