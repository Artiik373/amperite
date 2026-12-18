# Mistral 5 Nano: pack from a GGUF

Converter: `amperite/sm86/tools/convert/mistral5_gguf_pack.py`. Supports both native `mistral5` GGUFs (e.g.
MC-MXFP4-Q8_0 with MTP) and legacy llama.cpp `nemochonk` K-quant GGUFs, writing the `.basalt` layout the engine loads.

```
python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src <file>.gguf --out <name>.basalt --dry-run
python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src <file>.gguf --out <name>.basalt [--jobs N] [--force]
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
| Tokenizer (`gpt2` / `tekken`, empty `merges`) | 262,144 tokens, 1,000 specials | `merges.txt` (532,391 merges) reconstructed in Tekken rank order; `token_type.json` `[3]*1000 + [1]*261144` |

## Legacy `nemochonk` GGUF (K-quant)

| Tensor | GGUF | Pack |
|---|---|---|
| Dense matrices, embedding, head | Q3_K to Q6_K | dequantised, rounded to BF16 (nearest even) |
| Norms, gate, conv, `dt_bias`, indexer norms | F32 (BF16-exact) | BF16 |
| `router_biases` | F32 | F32 |
| Routed experts | Q3_K (`w1`), Q4_K (`w2`) | dequantised and requantised to planar MXFP4 (RMSE ~0.07) |
| Wide logits, `A_log`, GDP `(update, head)` rows | transformed / reordered | inverted back to release logits and `(head, update)` order |

Legacy `nemochonk` GGUFs carry no MTP or vision section.
