# Mistral 5 Nano: pack from a GGUF

Converter: `amperite/sm86/tools/convert/mistral5_gguf_pack.py`. It reads a llama.cpp `nemochonk` GGUF (a K-quant build of the
release) and writes the pack [pack](pack.md) describes, in the release's tensor names, so the engine loads it unchanged.
Unlike `mistral5_pack.py` it changes values: a GGUF holds quantised weights and llama.cpp's own transforms.

```
python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src <file>.gguf --out <name>.basalt --dry-run
python amperite/sm86/tools/convert/mistral5_gguf_pack.py --src <file>.gguf --out <name>.basalt [--jobs 4]
```

`--dry-run` reads the header only: it checks the metadata, derives the layer pattern, maps every GGUF tensor to its release name
and compares every size with what the engine's loader asks for. A GGUF tensor that is not carried is an error.

## Value changes

| Tensor | GGUF | Pack |
|---|---|---|
| Dense matrices, embedding, head | Q3_K to Q6_K | dequantised, rounded to BF16 (nearest even) |
| Norms, gate, conv, `dt_bias`, indexer norms | F32, exactly BF16 values | BF16, no change (a value that is not BF16 exact is an error) |
| `router_biases` | F32 | F32 |
| Routed experts | Q3_K (`w1`), Q4_K (`w2`) | dequantised, requantised to MXFP4: per 32 values the E8M0 scale of the two nearest candidates with the lower squared error, E2M1 nearest value |
| `read_logit`, `write_logit` | `sigmoid(x)`, `2 sigmoid(x)` | `x` recovered with logit, BF16 |
| `retention_logit` | F16 `diag(1 - 0.1 sigmoid(-x))` | `x` recovered from the diagonal, BF16 |
| `decay.A_log` | `-exp(A_log)` | `log(-a)`, BF16 |
| `wk`, `wv`, `w_beta`, k and v conv | rows as (update, head, row) | back to the release's (head, update, row) |
| q, k, v conv | one `[16896][4]` tensor | split into `q_conv1d`, `k_conv1d`, `v_conv1d` (the engine joins them again) |

`max_forget` 0.1 is not in the GGUF; every retention diagonal of the file is at least 0.8999, which fits it. Applying llama.cpp's
forward transforms to the recovered values reproduces the file's values to 1e-7 (read, write, A_log) and 1e-4 (retention, the F16 step).

The MXFP4 requantisation adds a relative RMSE of about 0.07 to the dequantised expert values (sampled experts of three blocks).

## Not in the pack

The MTP head and the vision encoder are not in the GGUF: the pack has no `mtp` or `vision` section and runs without drafting.
`params.json` is built from the GGUF's metadata (the release's file is not at hand). The tokenizer is the GGUF's byte-level BPE
(`gpt2`, pre `tekken-num3`) as stored: 262144 tokens, 532391 merges, 1000 control tokens; every merge's parts and result are tokens.
