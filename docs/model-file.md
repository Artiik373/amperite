# `.basalt` model file

One file holds everything the engine, the server and the vision sidecar load: weights, tokenizer and chat template, MTP or DSpark
drafter, 8-bit hyper-connection copies, vision projector, and the GGUF metadata with default sampling. Flags and the expert profile are
not in it.

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB. Authoritative: [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Versions:** the engine reads version 2 only. Version 1 files convert with
  [tools/migrations/basalt_v1_to_v2.py](../tools/migrations/README.md), without a download. What changed:
  [file format changes](basalt-file-changelog.md).

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file.

A single file cut out of a split download keeps that download's `split.count` and `split.tensors.count`, which describe
the model it came from rather than the file. It opens as a whole model when every tensor it declares lies inside it,
and is refused as cut short otherwise; the shards of a split model are still checked against those keys.

Each pack's sections, inputs and converter command are on the page for its model.

## Flash-Next packs

NVFP4, QAD and FP4-Local: [Flash-Next packs](model-file/qwen38-flash-next.md).

EXL3 (converted from an ExLlamaV3 checkpoint): [Flash-Next EXL3 pack](model-file/qwen38-flash-next.md#flash-next-exl3-pack).

## Qwen3.8-27B pack

Sections, both checkpoints and the `NVFP4_PLANES` tensor type: [Qwen3.8-27B pack](model-file/qwen38-27b.md).

## Qwen4-35B-A3B pack

From Unsloth's `UD-Q8_K_XL` GGUF (`general.architecture` `qwen4exp`, [guide](models/qwen4-35b-a3b.md)), built as in
[Build a pack from a GGUF](#build-a-pack-from-a-gguf) with `--compat-bf16 --no-vision`. The sections are those of a
Flash-Next pack; what differs:

- `gguf`: the attention, GDN output and shared-expert projections the GGUF stores in BF16 are rounded to Q8_0
  (`meta.conversions` lists each); the Q8_0 PLE table (160,003,584 rows of 128) and the rest as
  stored. llama.cpp's fused projections (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) split into their parts by rows.
- `dense`: with `--compat-bf16`, the quantized hyper-connection matrices in BF16; `hc8` is made from those.
- `mtp/dense`, `mtp/dense.index`, `mtp/experts`: the GGUF's next-n block (block 40), left out of the main layers and
  `block_count` 40. Its names map to the Flash-Next drafter's (`eh_proj` splits into `fc_embedding` and `fc_hidden`, the
  indexer's q and k projections join as `index_qk_proj`); 1-D tensors are F32, projections Q8_0 or BF16. The index's last line is
  `#experts gguf 8 8 BYTES`: the experts are a GGUF-layout blob per expert (gate rows, up rows, down rows, all Q8_0 from the
  block's BF16), `BYTES` = 3 x 512 x 2048 / 32 x 34 = 3,342,336 each. `meta.mtp.expert_format` is `q8_0`.

## Qwen4-35B-A3B pack

Sections, the calibrated experts and the int8 dense copy: [Qwen4-35B-A3B pack](model-file/qwen4-35b-a3b.md). The published pack: [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt); how to run it: [guide](models/qwen4-35b-a3b.md).

## Hy4-flash NVFP4 pack

The NVFP4 pack: [Hy4-flash packs](model-file/hy4-flash.md#hy4-flash-nvfp4-pack). The test pack from a Q4_K_M GGUF is on the same page.

## Inkling 2 Mini pack

[Inkling 2 Mini pack](model-file/inkling2.md).

## ERNIE-5.5-Flash pack

[ERNIE-5.5-Flash pack](model-file/ernie55.md).
