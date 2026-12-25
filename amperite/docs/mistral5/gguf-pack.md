# Mistral 5 Nano: pack from a GGUF

Converter: `amperite/sm86/tools/convert/mistral5_gguf_pack.py`. Supports both native `mistral5` GGUFs (e.g.
MC-MXFP4-Q8_0 with MTP) and legacy llama.cpp `nemochonk` K-quant GGUFs, writing the `.basalt` layout the engine loads.

```
python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src <file>.gguf --out <name>.basalt --dry-run
python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src <file>.gguf --out <name>.basalt [--jobs N] [--force]
# legacy nemochonk GGUF with IQ/Q8 experts carried raw (native-IQ pack)
python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src X.gguf --out X.basalt --native-iq [--attach-from OTHER.basalt]
```

`--dry-run` checks metadata, block mapping, every tensor size against the engine's loader, and refuses uncarried tensors.

## Native `mistral5` GGUF (MC-MXFP4-Q8_0)

| Tensor | GGUF | Pack |
|---|---|---|
| Dense matrices, embedding, head, MTP linears | Q8_0 | raw Q8_0 bytes (lossless, no dequant/requant) |
| Routed experts (`blk.*.ffn_*_exps`, `mtp.ffn_*_exps`) | GGML MXFP4 (17B/32, split-half nibbles) | planar MXFP4 `[qs, sc]` even/odd nibbles (bit-lossless repack) |
| Norms, gates, convs, `A_log`, `dt_bias`, wide logits | F32 (BF16-exact) | BF16 directly (no inverse transforms or row reordering) |
| `router_biases` (`ffn_exp_probs_b`) | F32 | F32 |
| MTP layer (`mtp.*`) | Q8_0 / F32 / MXFP4 | `mtp` section + `mtp0` block in `experts` |
| Tokenizer (`gpt2` / `tekken`, empty `merges`) | 262,144 tokens, 1,000 specials | `merges.txt` (532,391 merges) reconstructed in Tekken rank order; `token_type.json` `[3]*1000 + [1]*261144`; default `chat_template.jinja` |

## Legacy `nemochonk` GGUF (K-quant / IQ)

Default mode converts K-quant experts and requantises IQ experts to planar MXFP4, dequantising dense matrices to BF16:

| Tensor | GGUF | Pack |
|---|---|---|
| Dense matrices, embedding, head | Q3_K to Q6_K (or IQ when present) | dequantised, rounded to BF16 (nearest even) |
| Norms, gate, conv, `dt_bias`, indexer norms | F32 (BF16-exact) | BF16 |
| `router_biases` | F32 | F32 |
| Routed experts | Q3_K (`w1`), Q4_K (`w2`) or IQ1/IQ2/IQ3 | dequantised and requantised to planar MXFP4 (RMSE ~0.07) |
| Wide logits, `A_log`, GDP `(update, head)` rows | transformed / reordered | inverted back to release logits and `(head, update)` order |

`--native-iq` instead keeps the source quantization and writes `format: "iq_native"` experts:

| Tensor | GGUF | Native-IQ pack |
|---|---|---|
| Dense matrices, embedding, head, FFN, shared/indexer projections | BF16, Q8_0, IQ1/IQ2/IQ3/IQ4 or K-quant | raw source bytes and dtype; GDP `(update, head)` rows reordered losslessly in pack |
| Norms, gate, conv, biases, wide logits, `A_log` | F32 / BF16 | same release values as default mode (BF16/F32) |
| Routed experts | raw GGUF per-expert slices | raw `[w1 up | w2 down]` rows per expert, per-block `block_bytes` / `up_types` / `down_types` in meta; `experts.layout` v7 |
| MTP/vision | absent in legacy GGUFs | `--attach-from PACK` copies `mtp` and `vision` sections, their tensor tables and `vision_encoder`; the old pack's planar MXFP4 `mtp0` block is losslessly repacked to GGML MXFP4 (type 39) |

`--attach-from` requires `--native-iq` and a Mistral 5 pack with the same geometry, dense config and MoE labels. For the
26.2 GiB IQ2_XXS GSQ-RCO checkpoint plus attached MTP/vision the native-IQ pack is 29.5 GiB instead of 57.3 GiB in the
requantising path (dense stays ~3.6 GiB raw instead of 9.3 GiB BF16, and experts stay ~24.1 GiB raw instead of 46.2 GiB
MXFP4). The engine keeps dense slices raw and runs them natively (`iq_mmvq` decode, MMQ prompt) and runs the raw experts
directly; compact per-expert slots/arena remove the uniform MTP-stride padding (see `engine.md`).
