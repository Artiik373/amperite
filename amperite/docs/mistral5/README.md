# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)

Design of the Amperite port for sm_86. Source: the model card, `params.json`, the tensor index and the vLLM reference
(`vllm/models/mistral/mistral_large5`) of the release. Pages: [kernels](kernels.md), [pack](pack.md), [GGUF pack](gguf-pack.md), [engine](engine.md), [status](status.md).

## Architecture

95.2B parameters, 6.7B active. Hidden size 3072, vocabulary 262144 (tekken `n4-v6`), untied embedding and head, logits in fp32.
RMSNorm eps 1e-5 everywhere except the indexer LayerNorms (eps 1e-6). No rope anywhere (NoPE).

`hybrid_layer_pattern` has 72 sublayers: `M-M-M*EMEMEM*EMEMEMEM*...EMEM-M-`. A **block** is one mixer (`M` or `*`) and at most
one FFN (`-` or `E`) that follows it. 40 blocks: 32 GDP (`M`), 8 attention (`*`); 28 of them carry a latent MoE (`E`), 4 a dense
FFN (`-`, blocks of sublayers 0-1, 2-3, 68-69, 70-71), the rest none.

| Part | Form |
| --- | --- |
| Wide residual | 3 streams of 3072, the embedding repeated into each. A *read* is `rmsnorm(sum_s bf16(sigmoid(r_s)) * x_s) * w`; a *write* is `x_s = bf16(u * 2 sigmoid(w_s) + x_s * (1 - 0.1 sigmoid(-t_s)))`. Block order: mixer read, mixer write, FFN read, FFN write. The final readout is a read, then `norm.weight`, then the head. |
| GDP mixer (`M`) | Gated DeltaProduct. 24 q/k heads of 128, 24 v heads of 64, 3 Householder updates per token. `wq` 3072, `wk` 9216 (head, update, 128), `wv` 4608 (head, update, 64), `wo_gate` 1536, all BF16 as stored. Depthwise causal conv (width 4) + SiLU over q, k and v. Decay `g = -exp(A_log) softplus(w_decay x + dt_bias)`, `beta = sigmoid(w_beta x)` per update. q and k L2-normalised (eps 1e-6), q scaled by 128^-0.5. Recurrent state `[24][64][128]` fp32 per layer. Output: per-head `rmsnorm(o * silu(z)) * o_norm`, then `wo` (1536 to 3072). |
| Attention (`*`) | MQA: 16 query heads, 1 KV head, head size 256 for q, k and v, scale 1/16, no rope, no q/k norm. DSA sparse: an indexer picks 2048 positions per token; with 2048 or fewer positions it takes all of them. All 8 layers own an indexer. |
| Indexer | `q = wq_b(LayerNorm(x))` (4 heads of 128), `k = LayerNorm(wk x)` (128), `w = weights_proj x` (4). q and k are quantised to E4M3 with a power-of-two scale per vector. `logit(s) = sum_h w_h * 128^-0.5 * 4^-0.5 * qscale_h * relu(q8_h . k8_s) * kscale_s`. Top 2048 by logit. |
| Dense FFN (`-`) | Not gated: `w2(act(w1 x))`, width 12288. `act(x) = relu(16 tanh(x/16))^2`. |
| Latent MoE (`E`) | 512 routed experts, top 10, plus one shared expert (width 4096, same act). The *shortcut* read (own read logits, own RMSNorm `shortcut_moe_pre_norm`) of the block's input streams feeds the router (`gate` 3072 to 512, fp32) and `routed_expert_down_proj` (3072 to 768). Experts are not gated: `w2(act(w1 x))`, 768 to 4096 to 768. Latent output goes through `routed_expert_norm` (RMSNorm 768) and `routed_expert_up_proj` (768 to 3072). Update = routed + shared, written once with the FFN connection. |
| Router | `key = sigmoid(logit) + router_bias` (bias in score space); top 10 of the keys; weights = `sigmoid(logit)` of the chosen / sum * 3.16. |
| MTP | One MoE block (attention with indexer, MoE with shortcut, ordinary residual, no wide streams), `mtp_linear` 6144 to 3072 on `[norm_e(embed), norm_h(hidden)]`, depth 3 with the same weights, shares embedding and head. |
| Vision | Pixtral-style: 30 layers, width 2048, 16 heads, patch 14, merge 2, adapter to 3072. |

Weights as stored: BF16 everywhere except the routed experts (MXFP4: U8 pairs of E2M1, low nibble first, E8M0 scale per 32).
The FP8 projections of the release (attention, dense FFN, shared experts, `mtp_linear`, `indexer.wq_b`) are stored as BF16 plus
`qscale_weight` F32 `[out, in/32]`; the engine reads the BF16 and ignores the scale (see [status](status.md), open question 1).
63.3 GB in total: about 9 GB BF16 trunk, 50 GB experts, 3.2 GB embedding and head, the rest vision and MTP.

## What exists, what is new

| Need | Covered by | New |
| --- | --- | --- |
| Router (sigmoid, score-space bias, k 10 of 512, weight scale) | `kernels::router_bf16` with `RouterGate::Sigmoid` | none |
| LayerNorm with bias (indexer) | `kernels::layernorm_affine_rows` (fp32, n at most 4096) | none |
| RMSNorm | fused into the wide-residual kernel; `rms_norm_rows` for the latent norm | none |
| BF16 projections (decode) | `kernels::bf16_gemv` family | none |
| BF16 projections (prompt) | the dense prompt GEMM of `prefill` | none |
| Wide residual write/read/norm | | `wide_residual.cu` |
| Clamped squared ReLU | | `ops.cu` |
| GDP conv, recurrence, gated norm | existing GDN kernels are 128x128 single-update | `gdp.cu` |
| Indexer quantise, logits, top-k | `glm5next` indexer is bf16 and rope-based | `indexer.cu` |
| NoPE MQA with an index list | | `attention.cu` |
| MXFP4 non-gated grouped experts | `ms_experts`/`iq_kernels` are gated (gate/up) and ggml-block based | `experts.cu` |

All activations are fp32 on the device, rounded to bf16 at the points the reference rounds (`bf16r` in the code). The engine's
convention is fp32 activations; the reference runs bf16.

## Layout of the code

| Path | Content |
| --- | --- |
| `amperite/sm86/include/basalt/models/mistral5/` | `kernels.hpp` (device API), `geometry.hpp` (config, block plan), `reference.hpp` (CPU references) |
| `amperite/sm86/models/mistral5/kernels/` | the `.cu` files (wide residual, GDP, indexer, attention, experts, linear, glue) |
| `amperite/sm86/models/mistral5/` | `engine.cpp`, `adapter.cpp` ([engine](engine.md)) |
| `amperite/sm86/include/basalt/models/mistral5/` | also `engine.hpp`, `weights.hpp`, `numerics.hpp` |
| `amperite/tests/models/mistral5/` | `kernels_parity.cpp`, `geometry_test.cpp` |
| `amperite/sm86/tools/convert/` | `mistral5_pack.py`, `mistral5_tekken.py` and its test |
| `amperite/serve_models/mistral5.py`, `serve/models/mistral5.py`, `serve/models/mistral5_chat_template.jinja` | the server dialect and its default chat template |
| `amperite/mistral5*.cmake` | the kernels, the tests and the model library |

Basalt files are touched only by the small patches listed in `amperite/overrides.toml` (registration and the tekken split); see [engine](engine.md).
