# Mistral 5 Nano: status

## Done

Checked on 2026-12-17 (CPU only, no GPU, no kernel or model has run): all seven kernel `.cu` files compile for sm_86;
`engine.cpp`, `adapter.cpp` and `pretok_o200k.cpp` compile through the amperite preset (`cmake --preset amperite` configures with
`mistral5` in `BASALT_MODELS`); `mistral5_geometry_test` passes; the tekken table test passes
(`python amperite/sm86/tools/convert/test_mistral5_tekken.py`); `pretok_tekken_test` passes; the GGUF converter's tests pass
(`python amperite/sm86/tools/convert/test_mistral5_gguf_pack.py`) and its dry run matches every size the engine's loader asks for.

## Written

- Design: [README](README.md), [kernels](kernels.md), [pack](pack.md), [engine](engine.md).
- Kernels, CPU references, block plan, parity and geometry tests, CMake (`mistral5_kernels.cmake`, `mistral5.cmake`).
- Engine, session, adapter, pack loader, expert tier (static VRAM slots over pinned host blobs), KV, indexer and GDP state, GDP
  rollback, MTP drafter, tekken tables and pre-tokenizer, server dialect, registration ([engine](engine.md)).
- Pack converters `amperite/sm86/tools/convert/mistral5_pack.py` (the release) and `mistral5_gguf_pack.py` ([gguf-pack](gguf-pack.md)); precision
  page `docs/precision/mistral5.md`.

## Not done

- Vision encoder (the pack carries the weights; `--vision` is not wired).
- Tool-call dialect: the release's call format is not in the repository, so no grammar form and no parser.
- Running-state checkpoints and conversation cells (`running_state`, `save_cells`): a prompt is read again from 0.
- Expert promotion while running, CUDA graphs, batched slots (one slot), expert hit counters.
- Chunked GDP for long prompts (one block a head, sequential) and a tiled expert GEMM for prefill.

## Decisions (fastest path, no quality loss)

1. Projections use the stored BF16 weights as they are. The `qscale_weight` scales are carried in the pack and not applied:
   a weight that is E4M3 x UE8M0 is already exact in BF16, so applying the scale again would add a step, not precision.
2. No MXFP8 fake-quant of the activations. The engine keeps them in fp32 and rounds to bf16 at the reference's points. This is
   at least as accurate as the reference and costs nothing.
3. Rounding points of the expert and FFN kernels stay as written: the roundings are in the epilogue, so they cost no speed.
   If KLD shows a gap, `round_mid` and the expert epilogue are the two places to change.
4. MTP is in the pack (`experts` block `mtp0`, section `mtp`).

## Still to check on real bytes

- MXFP4 nibble order (low nibble first) and the E8M0 bias: the first parity run on a real expert blob.
- Whether the wide-residual write gates (`wr`, `ret`) are bf16-rounded in the reference as the read gate is. The kernel rounds
  the read gate only.
- Where the indexer's LayerNorms sit: the engine applies `q_input_norm` to the block input before `wq_b` and `k_norm` to `wk x`.
- Which streams the MoE shortcut read takes: the engine reads the streams after the mixer write, the FFN's input, as the FFN read.
- The drafter: the hidden state it reads (the readout after `norm.weight`), the plain residual of its block, and `mtp_norm` before
  the head. A wrong choice lowers acceptance only.
- Dtypes in the pack: BF16 for matrices and norms, BF16 or F32 for the router `gate`, biases and widened norms; any other is a load error.
- `config.dsa.sharing` words: only `full` for every attention layer is run.
- The special-token slots and the chat layout in the dialect.

## Audit (read-only, 2026-12-17)

Fixed: the tekken number split (groups of three from the end, as the release's pattern) and the `o_norm` size the loader expects
(1536 values, one per head and row); expert input truncated to bf16 instead of rounded; expert grid beyond 65535 groups; expert staging sized for 8 rows at
decode (now `min(8, n_tokens)`); GDP conv left the history unset when `n_keep` was 0; GDP dot chains were one long fma chain
(now four); attention did one warp reduction per key and ran on one SM at decode (now one key a lane, 16 fixed splits and a
merge; the split depends on `topk` only, so results do not depend on the token count).

Known and left: `index_topk` needs `n_tokens * ctx_max` floats of logits, so the caller chunks prompt tokens; the indexer key
rows are read one row a thread (half-used sectors); `experts_plan` is one block with a scan per expert; GDP prefill is
sequential per head. None of these changes numerics.

## Commands for later (GPU and CPU; none was run)

Ask before any of these: they use the GPU and the CPU.

```powershell
cmake --preset amperite
cmake --build --preset amperite --target mistral5_geometry_test mistral5_kernels_parity
ctest --preset amperite -R mistral5 -j
```

Kernel parity and microbench lines (read the `bench` lines): `build\mistral5_kernels_parity.exe`, or the ctest above.

Pack, then the engine (the whole build for `bin\basalt` and `basalt-bench`):

```powershell
python amperite/sm86/tools/convert/mistral5_pack.py --src <release dir> --out mistral5-nano.basalt --dry-run
python amperite/sm86/tools/convert/mistral5_pack.py --src <release dir> --out mistral5-nano.basalt
cmake --build --preset amperite
bin\basalt --model mistral5-nano.basalt --tokens <tekken ids> --max-context 4096 --spec 0
bin\basalt --model mistral5-nano.basalt --tokens <tekken ids> --max-context 4096 --spec 4
```

Compare the two runs token by token (greedy, same ids), then the first token against the release's own code. Quality gate:
`basalt-bench --kld --kld-base <release reference>.kld` ([quality](../../../docs/precision/quality.md)); the reference is the
release run through its own code with BF16 activations, scored on the same rows. If it is far off, check in this order: the
open items above, `round_mid` and the expert epilogue (decision 3), then the GDP and indexer kernels alone.
