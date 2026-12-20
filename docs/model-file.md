# `.basalt` model file

One file holds everything the engine, the server and the vision sidecar load: weights, tokenizer and chat template, MTP or DSpark
drafter, 8-bit hyper-connection copies, vision projector, and the GGUF metadata with default sampling. Flags and the expert profile are
not in it.

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2 for one file and 3 for parts, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB; a pack too large for one file comes in [parts](#packs-in-parts). Authoritative: [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Versions:** a pack of one file is written as version 2, so older engines read it; a pack in parts is version 3 in every file, which an older engine refuses with its version error. Version 1 files convert with
  [tools/migrations/basalt_v1_to_v2.py](../tools/migrations/README.md), without a download. What changed:
  [file format changes](basalt-file-changelog.md).

## Packs in parts

Hugging Face takes files of up to 500 GB, so a larger pack comes in parts: `NAME-01.basalt`, `NAME-02.basalt`, and so on. A pack
that fits in one file stays a plain `NAME.basalt`; the engine reads it as a pack of one part.

- **Run part 1.** `--model NAME-01.basalt` is the only part `--model` takes; the engine finds the others beside it by
  replacing the trailing `-01` with `-02`, `-03`, ... in the same folder, and nothing else. Another part passed to
  `--model` fails with `NAME-02.basalt: not part 1`. Keep the parts together and under those names when you download or move them.
- **What a part holds.** A section is never split, so each part holds whole sections. Part 1 holds the header and the index:
  each section's part and offset in that part's file, and every later part's size and the pack's id. Every other part has a short
  header of its own (its number, the pack's id and its own sections), so the engine tells a file of another pack from a part
  of this one. A missing part fails with `NAME-02.basalt: missing`, a part of another pack with `NAME-02.basalt: not this pack`,
  a short one with `NAME-02.basalt: truncated`. The layout is in [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Convert.** `tools/convert/convert.py --max-part-gb N` (default 480, in GB of 10^9 bytes) cuts a pack larger than N at section
  boundaries into parts, filling each part in section order. One section larger than N is an error naming it.
- **Re-split an existing pack** without reconverting; every section arrives byte for byte and is checked against its hash:

```sh
python3 tools/resplit.py PACK-01.basalt --out DIR --max-part-gb 480     # new files in DIR; a large limit joins the parts
python3 tools/resplit.py PACK.basalt --in-place --max-part-gb 480       # cut one file where it lies, no second copy
```

  `--in-place` moves the later parts out of the file's tail chunk by chunk, reading each chunk back from the disk before it
  shortens the file; run the command again to continue after an interruption.
- **Tools.** `verify_pack.py`, `tools/model_file.py` and the server read a pack of parts through part 1 and count it once, with its
  size the parts together. Tools that add a section to a pack (`--into`) or take a pack as input (`--sections-from`, `--splice`)
  read one file: join the parts first with `resplit.py`.
- **Verification memory.** The standard verifier checks tensor bytes in bounded reads. It takes an optional memory
  budget with `python3 tools/convert/verify_pack.py PACK.basalt --gguf SOURCE.gguf --max-ram 4G`. The budget limits
  worker buffers (at least `64M`), with interpreter and metadata overhead additional. On Windows the option also
  caps the process working set. Packs converted from the special BF16 source format use a separate verifier and
  require omitting `--max-ram`.

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file. `--mmproj` takes the projector as llama.cpp's converter
writes it: a model whose encoder reads its matrices as BF16 or F32 (qwen4exp) gets them rewritten on the way into the pack
(`pack_vision.projector_target_type`), so an F16 projector is not a problem.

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

## Mistral 5 Nano pack

[Mistral 5 Nano pack](model-file/mistral5.md).

## Muse Glimmer 1.5 pack

[Muse Glimmer 1.5 pack](model-file/museglimmer.md).
