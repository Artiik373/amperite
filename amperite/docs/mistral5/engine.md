# Mistral 5 Nano: engine

Code: `amperite/sm86/models/mistral5/{engine.cpp,adapter.cpp}`, header `amperite/sm86/include/basalt/models/mistral5/engine.hpp`.
The model has its own start (like GigaChat4): the adapter's `LoadedModel::attach` loads the pack into one `Engine`, one session
(one slot) wraps it. Library `model_mistral5` (`amperite/mistral5_model.cmake`).

## Load

| Part | Where | How |
|---|---|---|
| trunk, mtp tensors | VRAM, one buffer a tensor | read through a 64 MiB pinned stage; `qscale_weight` is not read |
| embedding | pinned host memory, mapped | gathered by `embed_gather` |
| routed experts | pinned host memory, mapped; VRAM slots for as many as fit | one device table `[blocks][512]` of blob pointers (`experts_forward` reads either place) |
| GDP, KV, indexer state | VRAM, sized for `--max-context` at load | see below |

Joins done at load (layout only, no value changes): `wq|wk|wv` into one `[16896][3072]` weight; `q|k|v` conv weights into
`[16896][4]`; `w_decay|w_beta` into one `[96][3072]` weight (decay logits, then beta logits: the `db` layout `gdp_recur` reads).
Every size is checked against the geometry; a dtype other than the expected one is an error, nothing is converted except the
exact widening of BF16 norms and biases to fp32 for the kernels that take fp32.

VRAM slots: the free memory after buffers and KV, less `--vram-reserve-mib` (default 1024), divided by the blob size. They hold the
experts of the `--expert-profile` file first (the engine's profile format), else expert `e` of every block before `e + 1`.
`--expert-profile-save P` counts the router's picks and writes the ranking at exit; a start with P present places from it. The
tier is static: no promotion while running.

Decode steps of one or two rows copy the picked experts that are not in VRAM into a staging area by DMA while the latent
projection runs, because a kernel that reads mapped host memory directly moves less than half of what a copy does. Longer
windows and prompts read mapped memory. Both give the same bytes.

## Forward

One call takes up to 256 rows. Activations are fp32 and rounded to bf16 where the reference rounds. Rows are the streams
`S [T][3][3072]`; each step is one `wide_write_read` that writes the pending update and makes the next read:

1. embedding gather, `wide_broadcast`, read of block 0's mixer connection.
2. per block: mixer (GDP or sparse attention) into `upd`; write + the FFN read (+ the shortcut read for a MoE); FFN into `upd`
   (and `routed` for a MoE, passed as the write's `extra`); write + the next block's mixer read, or the final readout.
3. head: `bf16_gemv_fp32_mmvf_multi` over the readout rows of a decode window; a prompt computes no logits.

Projections of up to 8 rows use `bf16_gemv_fp32_mmvf_multi` (bitwise equal to one row), larger ones `bf16_linear`.

GDP: `qkv`, `db`, `z` projections, `gdp_conv`, `gdp_recur` (state in place), `wo`. Attention: `q`, `k`, `v` projections, K/V cache
store (bf16), indexer (LayerNorm of the block input, `wq_b`, `weights_proj`, `wk`; `index_q_prep`, `index_k_write`, `index_topk`
in chunks that bound the logits workspace), `sparse_mqa`, `wo`. Every attention layer must have its own indexer
(`dsa.sharing` words other than `full` are not run). Latent MoE: shared expert from the FFN read; router, `down_proj`,
`experts_forward`, `routed_expert_norm`, `up_proj` from the shortcut read.

## State and windows

Per attention layer: K and V `[ctx][256]` bf16, indexer codes `[ctx][128]` and scales. Per GDP layer: conv history and the
`[24][64][128]` fp32 state. A decode window of more than one row (a drafted window) first copies all GDP state to a snapshot and
keeps each layer's `qkv`, `db`, `z` inputs. `decode_kept(k)` restores the snapshot and replays `gdp_conv` and `gdp_recur` with
`n_keep = k` from those inputs; the next call at a position inside the last window does the same. KV and indexer rows are
positional and need no rollback. A call at position 0 clears the GDP state. A call at any other position than the state's is an
error (the engine keeps no running-state checkpoint, so the server reads a prompt again from 0).

## Drafter (`mtp_layers.0`, depth 3)

Present when the pack has `mtp_linear.weight` and `--spec` is 2 or more (default 4 with a drafter). Row `q` of the main model gives
its readout `h_q`; the drafter reads `[norm_e(embed(token_{q+1})), norm_h(h_q)]`, projects with `mtp_linear`, and runs one block
with an ordinary residual (attention with indexer, then the latent MoE with shortcut, norms by RMSNorm) into its own caches at
position `q`. `draft_begin` feeds the rows the last window kept (the anchor follows the last), then chains `n - 1` more steps
on its own output, each token drawn greedily through `mtp_norm` and the head. Prompt rows feed the drafter as they are read. Every
draft is verified by the main model, so a wrong drafter detail costs acceptance, never output. The chance reported for a draft is
a constant 0.5.

## Tokenizer and dialect

`mistral5_pack.py` writes `tokenizer/vocab.json`, `merges.txt`, `token_type.json` from `tekken.json` ([pack](pack.md)) and
`tokenizer/tokenizer.json` = `{"pre": "tekken"}`. The pre-tokenizer `pretok_tekken` is the o200k split without the contraction
suffix and with numbers in groups of three counted from the end (the release's own pattern); the converter refuses a `tekken.json` whose pattern differs. The server dialect
(`amperite/serve_models/mistral5.py`) renders `<s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT][INST]..[/INST]answer</s>` and reads
`[THINK]`/`[/THINK]` as the plain think tags. Tool calls are not parsed and the engine's grammar form is unset.

## Registration

Patches in `amperite/overrides.toml`: `cmake/models.cmake`, `cmake/model_libs.cmake`, `CMakePresets.json`,
`src/models/registry_table.cpp`, `docs/models/models.json`, `data/flags.toml` (+ `include/basalt/model/flag_table.inc`),
`serve/models/__init__.py`, `src/program/tokenizer/pretok_o200k.cpp` and its header.
