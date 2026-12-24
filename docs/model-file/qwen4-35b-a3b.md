# Qwen4-35B-A3B pack

`Qwen4-35B-A3B-NVFP4.basalt` is built from Qwen's official BF16 checkpoint ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)) and
RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)). Five
steps, each reading what the one before wrote:

```sh
hf download Qwen/Qwen4-35B-A3B --local-dir Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2

# 1. statistics of the inputs each routed expert sees (vLLM over calibration conversations)
python3 tools/convert/qwen4_expert_stats.py --model Qwen4-35B-A3B --data DATA_DIR --out stats.npz

# 2. the pack: calibrated NVFP4 experts, an IQ4_NL n-gram table, the vision tower, the MTP drafter and its draft vocabulary
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --out BASE.basalt \
    --expert-stats stats.npz --expert-device cuda --ple-q iq4_nl

# 3. the dense projections as int8 rows, the only copy of them
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --dense-i8 only --splice BASE.basalt --out I8.basalt

# 4. the output head's int8 rows, the hyper-connections' FP8 rows and the DFlash 2 drafter; every other section is copied
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --splice I8.basalt --head-i8 --hc-fp8 \
    --drafter Qwen4-35B-A3B-Dflash2 --out HEAD.basalt

# 5. every tensor in one form: the copies the int8 and FP8 sections replace leave the other sections
python3 tools/convert/convert.py --one-copy --splice HEAD.basalt --out Qwen4-35B-A3B-NVFP4.basalt
```

This build (sm_86) refuses a pack with a `dense_i8` or `hc_fp8` section: their prompt GEMM and hyper-connection read
need bulk tensor copies (sm_90+). On Ampere, stop after step 2, or run step 4 with `--head-i8` and `--drafter` only, on
`BASE.basalt`, and skip steps 3 and 5.

To omit the checkpoint’s embedded MTP drafter, add `--no-checkpoint-mtp` to the standalone conversion in step 2.
The pack’s `meta.sources` omits a separate draft-only file such as `draft.safetensors` and keeps any model shard
that also supplies target weights.

Without `--expert-stats` the experts are rounded without calibration data (per 16 values the UE4M3 scale of least squared error);
`--expert-device cpu` (the default) runs the same rule on the CPU workers, much slower with error feedback. The pack records the
rule in `meta.checkpoint.experts.repack`.
`--expert-device cuda` needs PyTorch with CUDA in the converter's environment; `uv.lock` covers only the CPU path.

`--splice PACK --ple-q iq4_nl --checkpoint Qwen4-35B-A3B --out NEW.basalt` rounds the n-gram table of a pack built from the same
checkpoint again with the converter's current rule: the table keeps its place in `gguf`, `meta` records the new rule, and every
other section is copied byte for byte. `--ple-q q8_0` the same way builds the pack with its table as Q8_0 rows (about 10 GB larger,
20.3 GiB of RAM with `--ple-io ram`); the other tensors of `gguf` keep their bytes and move with the larger table.

`--splice PACK --experts-mxfp8 0-39 --checkpoint Qwen4-35B-A3B --out NEW.basalt` rounds the routed experts of the listed layers
once from the checkpoint's BF16 weights to MXFP8 (type 46: per 32 values the UE8M0 scale that brings the largest magnitude within
448, E4M3 codes to nearest; gate, up and down alike, no tail; 3,244,032 bytes an expert, 33.2 GB for all 40 layers). The other
layers keep PACK's experts and every other section is copied byte for byte; a Q8_0 n-gram table is a separate `--ple-q q8_0`
splice. Decode runs MXFP8 layers on the tensor-core tiles (W8A16, bf16 activations) in every window, the prompt path on the FP8
block-scaled tensor cores; such a pack runs on one GPU (a peer card or a layer split is refused at start).

`--splice PACK --mtp --checkpoint DIR --out NEW.basalt` converts the draft layer of a `--one-copy` pack again from DIR's `mtp.*`
tensors, for a checkpoint revision that changes only its MTP weights: `mtp/dense`, `mtp/experts` and the draft layer's matrices in
`hc_fp8` are written as the five steps write them, `meta.sources` follows DIR's shards, and every other section is copied byte for
byte. DIR needs only `config.json` and the shards that hold `mtp.*` tensors; their shapes must be the pack's.
For a new conversion, `meta.mtp.source_sha256` hashes the source tensor bytes and names, in the same format as a fetched
MTP manifest. Older checkpoint builds recorded a digest of the tensor layout.

## The 8-bit pack

For cards with the VRAM for it (a 96 GB card holds every expert), one command builds the 8-bit pack straight from the BF16
checkpoint and the DFlash 2 drafter (CPU only; the routed experts take most of the time):

```sh
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8 \
    --drafter Qwen4-35B-A3B-Dflash2 --out Qwen4-35B-A3B-MXFP8.basalt
```

| Part | Form |
| --- | --- |
| Routed experts | MXFP8 (type 46), every layer, rounded once from BF16 (as `--splice --experts-mxfp8` above) |
| Attention, GDN and shared-expert projections | Q8_0 blocks in `gguf` (`--dense-q8-0`), the prompt path on the int8 tensor cores, per-32 activation rounding |
| Hyper-connections | `hc8`: int8 codes with an fp16 scale per 32 values, from the BF16 matrices |
| Output head | `head_i8` (`--head-i8`), beside the Q8_0 `output.weight` |
| n-gram table | Q8_0 (`--ple-q q8_0`) |
| Drafters | the MTP layer from the checkpoint's `mtp.*` tensors, DFlash 2 as `dflash2` (`--drafter`) |

A checkpoint revision that changes only the MTP weights is built from a directory that links the base shards and holds the new
ones. The pack runs on one GPU or across peer GPUs (`--gpu-mode peer`); its experts are 33.2 GB, and what fits on peer GPUs or in RAM stays off the SSD while uncached experts stream over PCIe.

## The Q4_U pack

From the BF16 checkpoint and the DFlash 2 drafter, one command builds a pack whose routed experts and DFlash 2
projections are Q4_U (type 50):

```sh
python3 amperite/sm86/tools/convert/convert.py --checkpoint Qwen4-35B-A3B --experts-q4u 0-39 \
    --drafter Qwen4-35B-A3B-Dflash2 --drafter-q4u --out Qwen4-35B-A3B-Q4U.basalt
```

Each Q4_U matrix stores 133 bytes per 256 weights in the 16-row `mma.m16n8k64` fragment layout: a 4-bit affine code
with fp16 scale and minimum per 256-value block, rounded once from BF16. DFlash 2 projections whose dimensions are not
a multiple of 16 rows and 256 columns stay Q8_0 or BF16. The experts layout records gate, up and down as type 50 for
every layer; the dense projections, n-gram table, head, vision tower and MTP drafter are the converter's usual forms.

## Sections

- `experts`, `experts.layout`: 256 routed experts per layer, NVFP4 blobs ending in an FP32 tail `{s_gate, s_up, s_down, 0}`. The
  codes come from error-feedback (GPTQ) rounding of the BF16 weights against the statistics file.
- `dense_i8`: every dense projection of the layers (attention, GDN, QSA, shared expert), the indexer's q and k as int8
  codes `[out][in]`, then one FP32 scale per row (amax / 127). It is the only copy of the layers' attention, GDN and shared-expert
  projections; the prompt and decode paths read it.
- `gguf`: the n-gram table as IQ4_NL and the token embedding as Q8_0, in llama.cpp-style names.
- `hc_fp8`: the hyper-connections' down and up matrices (and the draft layer's) as E4M3 codes with one BF16 scale per row,
  rounded once from BF16, their only copy; the prompt and decode paths read it.
- `head_i8`: the output head as int8 rows with one FP32 scale per row (amax / 127), rounded once from the BF16 `lm_head`, its
  only copy.
- `dense`, `dense.index`: the small tensors the decode path reads from one pool (routers, convolutions and norms), their only copy.
- `mtp/dense`, `mtp/experts`, `mtp/draft_vocab`: the model's MTP layer (Q8_0 and BF16 dense, Q2_0 experts) and its draft vocabulary.
- `dflash2`: RadixArk's drafter, its fc, attention and MLP projections NVFP4_PLANES where their dimensions fit (rows a
  multiple of 128, K of 64; a layer's q, k and v, and its gate and up, only together), else Q8_0; the convolutions'
  kernel projections and the candidate selector BF16.
- `vision/mmproj`, `vision/text_vocab`, `tokenizer/*`, `meta`: the vision tower, the tokenizer and chat protocol, the checkpoint's
  geometry and the Apache License 2.0.

A pack without `hc_fp8`, `head_i8` or `dense_i8` runs too: the engine reads each tensor in the form the pack holds (hyper-connections
from `hc8` int8 copies, the head from the GGUF `output.weight`, the dense projections from the GGUF Q6_K or Q8_0 tensors), chosen
once at load and never by window size.

How each stage rounds and what it costs in quality: [precision](../precision/qwen4-35b-a3b.md).

## Qwen4-35B-A3B EXL3 pack

From an ExLlamaV3 checkpoint ([Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3), one branch per bitrate,
or another of the same model).  The metadata, tokenizer, MTP drafter and vision tower come from the original model
([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): four of its shards hold the drafter, the vision tower
and the n-gram constants), the DFlash 2 drafter from RadixArk's release:

```sh
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 6.08bpw_h6_ng8 --local-dir exl3-608 --exclude "cal_trace.*"
hf download Qwen/Qwen4-35B-A3B --local-dir original config.json generation_config.json README.md preprocessor_config.json \
    tokenizer_config.json tiktoken.model model-00011-of-00033.safetensors model-00031-of-00033.safetensors \
    model-00032-of-00033.safetensors model-00033-of-00033.safetensors
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2

python3 amperite/sm86/tools/convert/convert.py --exl3 exl3-608 --checkpoint original --drafter dflash2 \
    --out Qwen4-35B-A3B-EXL3-6.08.basalt
```

A BF16 token embedding stays BF16. An EXL3 dense matrix is stored as Q6_K (rows of whole 256-value blocks, at most
6 bits per weight) or Q8_0; `--dense-q8-0` stores all of them as Q8_0.

The n-gram table is the EXL3 checkpoint's `ngram_embedding.safetensors`, its rows of 128 values byte for byte: EXL3 rows,
or BF16 rows where the checkpoint keeps the table unquantized
([jayleaton/Qwen4-35B-A3B-EXL3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3), 38.1 GiB).

- Leave `cal_trace.safetensors` (calibration input ids) out of the download: the converter refuses a non-shard file that is
  not a model file.
- The original model's `tiktoken.model` gives the pack's tokenizer; the converter refuses an EXL3 checkpoint whose
  tokenizer differs from it.
