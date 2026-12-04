# Qwen4-35B-A3B

Runs with the same command as any model: `basalt serve PACK`. It is a `qwen4exp` model, so it uses the Flash-Next code, flags
and chat dialect ([Flash-Next guide](qwen38-flash-next.md)); this page has only what is different. Rounding and quality:
[precision](../precision/qwen4-35b-a3b.md).

## Shape

From the GGUF metadata; the code is `src/models/qwen4exp/meta.hpp` (`geometry_from_meta`).

- 40 layers (30 GDN, 10 QSA) and one next-n block, width 2048, vocabulary 248,320, 4 hyper-connection streams.
- QSA: 16 query heads, 2 KV heads (8 query heads per KV head), head width 256; indexer 4 heads of 128.
- GDN: 16 key heads, 32 value heads, state 128, conv 4 (8,192 channels).
- Experts: 256 per layer, top-8, width 512, and one shared expert of 512.
- PLE (the n-gram table): 160,003,584 rows of 128 values in Q8_0 (16 heads' hashed vocabularies), 20.3 GiB.

## Pack

From [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-Q8_K_XL`. Download both shards: the
second is the Q8_0 PLE table (the repository's `engram` file, byte for byte), and the converter reads it through the first.

```sh
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
    --out Qwen4-35B-A3B-UD-Q8_K_XL.basalt --compat-bf16 --no-vision
```

The pack is 57.2 GiB. The GGUF's next-n block (block 40) becomes the drafter (`mtp/*`, 0.86 GiB), not a main layer. The layout:
[model file](../model-file.md#qwen4-35b-a3b-pack).

## Memory

- **Experts:** on one 24 GB card at `--max-context 8192`, 5,915 of the 10,240 experts are in VRAM and the rest (17.3 GiB) in
  page-locked RAM; the adaptive tier exchanges them. The start places them from `data/profiles/qwen4exp-40x256.prof`, measured
  from five short chat and prose requests. `--expert-profile-save` learns a profile for your own workload.
- **PLE table:** read from the SSD a row at a time; it stays on disk.

## Drafting

The drafter is on by default (`--spec 8`). Its experts are Q8_0, made from the GGUF block's BF16 experts at conversion.

The verify and draft windows run the native `n_embd = 2048` / `G = 8` kernels across all stages (fused `hc_fused` read and top-8
router, `dense_tc_pair` + `dec_gdn_rec` recurrence, `qsa_dec_attn` + Q4_0 draft attention, device-planned MoE tail with `down_sub8`
for Q8_0 512-wide experts, and `q80p_vhead` vocabulary head). Development A/B, one RTX 3090 at 350 W, `basalt-bench -t conv,struct,prose`
with `file-complement` RAM experts (~590–609 MiB VRAM free):

| | decode tok/s |
| --- | --- |
| no drafting (`--spec 0`) | 83–89 |
| drafting (default) | 100–141 |

Before unlocking the native verify/draft kernels for this geometry, `conv/struct/prose` ran at 86–105 tok/s with drafting.

## Limits

- Vision is not converted (`--no-vision`).
- `convert.py --verify` does not cover this pack: it does not follow the dropped next-n block or the requantized dense tensors.
