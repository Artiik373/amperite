# Mistral 5 Nano: pack

Converter: `amperite/sm86/tools/convert/mistral5_pack.py`. It copies every tensor as stored: nothing is requantised, rounded
or dropped, so there is no deviation from the checkpoint.

```
python amperite/sm86/tools/convert/mistral5_pack.py --src <release dir> --out <name>.basalt --dry-run
python amperite/sm86/tools/convert/mistral5_pack.py --src <release dir> --out <name>.basalt
```

`--dry-run` checks `params.json` against the expected geometry, reads the shard headers and checks the shape and dtype of every
expert part, and prints the section sizes. It writes nothing. The source directory holds `params.json`,
`consolidated.safetensors.index.json`, the four shards and `tekken.json`.

A pack from a K-quant GGUF has the same layout and different values: [gguf-pack](gguf-pack.md).

## Sections

| Section | Content |
|---|---|
| `meta` | JSON: arch `mistral5`, `params.json` as `config`, experts info, tensor index of `trunk`, `mtp`, `vision` (dtype, shape, offset, bytes). |
| `params.json`, `tokenizer/tekken.json` | The release's files, byte for byte. |
| `tokenizer/vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, `chat_template.jinja` | The same tokenizer as the engine's BPE tables (`mistral5_tekken.py`), `{"pre": "tekken"}`, and the default Mistral 5 chat template (`serve/models/mistral5_chat_template.jinja`). A `tekken.json` whose pattern is not the engine's split is refused. |
| `experts` | One blob a routed expert, 512 per block, blocks in layer order (28 MoE blocks, then the MTP block). |
| `experts.layout` | One line a block: label (checkpoint layer number, `mtp0`), section offset, blob bytes. |
| `trunk` | All other text tensors (BF16, F32 `qscale_weight`), 4096-byte aligned. |
| `mtp` | The MTP block's tensors except its experts, `mtp_linear` and the MTP norms. |
| `vision` | Vision encoder, patch merger, projector norm, adapter. |

## Expert blob (3,342,336 bytes)

Four parts in this order, copied from the checkpoint: `w1.weight` U8 `[4096, 384]`, `w1.weight_scale` U8 `[4096, 24]`,
`w2.weight` U8 `[768, 2048]`, `w2.weight_scale` U8 `[768, 128]`. MXFP4: two E2M1 values a byte, low nibble first (the even
element), one E8M0 scale per 32 elements. The kernel reads this layout directly; no repack.

## Checkpoint layer numbers

A MoE block's tensors (gate, experts, shared experts, router biases, routed-expert norm and projections, shortcut
tensors, FFN connection) sit under the mixer's sublayer index, not under the `E` index. Dense FFN tensors sit under their own
`-` sublayer (1, 3, 69, 71). `geometry.hpp` (`Block::mixer_layer()`, `ffn_layer()`) and `moe_layers()` in the converter encode this.

## Not in the pack

The converter does not change any tensor, so the `qscale_weight` of the "FP8" projections is carried and the BF16 values are
kept. Whether the engine should use the scales is open question 1 in [status](status.md).
