# Qwen4-35B-A3B precision

What the `UD-Q8_K_XL` pack ([guide](../models/qwen4-35b-a3b.md)) computes in, where it rounds apart from the GGUF, and what that
costs. The model runs on the Flash-Next path, so the stages in [Flash-Next precision](qwen38-flash-next.md#where-each-stage-rounds)
apply; this page has only what differs.

## Where it rounds apart from the GGUF

- **Dense projections:** the attention, GDN output and shared-expert projections that the GGUF stores in BF16 are Q8_0 in the
  pack (ggml's reference rounding: blocks of 32, fp16 scale amax / 127). They then run on the same Q8_0 kernels as the
  quantized ones.
- **Hyper-connections:** the GGUF's quantized hyper-connection matrices are widened to BF16 (`--compat-bf16`), and `hc8` is
  made from those: two roundings where llama.cpp has one.
- **Drafter experts:** BF16 in the GGUF, Q8_0 in the pack. They change only which drafts are proposed; the verify step
  decides every token.

## Kernels at this shape

- **GDN prompt kernels:** the value-head count (32 here, 48 on Flash-Next) is a template parameter.
  `gdn_heads_parity` checks that a 32-head run equals the first 32 heads of a 48-head run bit for bit (conv rows and history,
  gates, betas, normed output, final state).
- **QSA attention:** 8 query heads per KV head. One-slot decode and the prompt path use `qsa_decode_attn_batch`, which
  covers 8 and 12; the fused `qsa_dec_attn` covers 12 only, so this model does not use it. `qsa_dec_attn_parity` checks the batch
  kernel at 8 against a double-precision CPU reference (max abs 1.9e-8 over Q4_0 pools).
- **Prompt MoE combine:** the experts per token (8 here) is an argument. `prefill_moe_combine_test` checks 2048 with 8 and
  2560 with 10 against a host reference.

Flash-Next output is unchanged by these: on its pack, the old and new binaries give the same token ids on the conversation
check and the same 64 tokens after a 733-token prompt.

## Measured

No BF16 reference exists for this model yet. The base below is llama.cpp on the same GGUF, so the numbers measure the pack's
extra roundings and the engine's kernels, not the cost of `UD-Q8_K_XL` itself.

| Run | PPL | KLD mean | KLD median | KLD p99 | same top-1 |
| --- | --- | --- | --- | --- | --- |
| llama.cpp, `UD-Q8_K_XL` (base) | 7.3691 | — | — | — | — |
| Amperite, `UD-Q8_K_XL` pack | 7.3424 ± 0.273 | 0.02231 | 0.00713 | 0.2787 | 93.75% |

Wikitext-2 test, 20 chunks of 512, the last 255 tokens of each scored (5,100 rows), decode path at T = 3
(`basalt-bench --quality 20 --kld-base FILE`). The base comes from `llama-perplexity --kl-divergence-base` with
`--override-kv tokenizer.ggml.pre=str:qwen35`, as that llama.cpp build has no `qwen4` pre-tokenizer; both runs score the
base file's tokens.

The KLD is above what rounding order alone gives. The likely sources are the Q8_0 dense projections and the double-rounded
hyper-connections; they are not bisected.

## Greedy identity

Not usable on this pack: the adaptive tier moves experts between the GPU (GPU kernels) and RAM (CPU kernels) while it runs,
so two runs of the same prompt can differ. Drafting is checked by acceptance instead (26 of 31 and 15 of 17 drafts accepted
on two short prompts).
