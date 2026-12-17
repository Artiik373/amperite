# Mistral 5 Nano: status

## Done

Checked on 2026-12-17 (CPU only, no GPU): all six `.cu` files compile for sm_86 with nvcc; `mistral5_kernels_parity` compiles and
links (not run); `mistral5_geometry_test` runs and passes; the converter byte-compiles and its block and section helpers give
40 blocks, 28 MoE layers and blob size 3342336. No kernel has run on a GPU.

## Written

- Design: [README](README.md), [kernels](kernels.md), [pack](pack.md).
- Kernels, CPU references, block plan, parity and geometry tests, CMake (`amperite/mistral5.cmake`, included from `tests.cmake`).
- Pack converter `amperite/sm86/tools/convert/mistral5_pack.py`.
- Precision page `docs/precision/mistral5.md`.

## Not done

- Model adapter, session and forward orchestration; expert tier and cache wiring; KV, indexer and GDP state pools.
- MTP block run, vision encoder, tekken tokenizer use in the server, the `[THINK]` and tool-call dialect.
- Registration: `cmake/models.cmake`, `src/models/registry_table.cpp`, `docs/models/models.json`, `data/flags.toml`.
  Each is a small `patch` entry in `overrides.toml`; they come with the adapter.
- Chunked GDP for long prompts (now one block a head, sequential), tiled expert GEMM for prefill (now re-reads per group).
- Host orchestration must join each GDP layer's q, k and v conv weights into one `[16896][4]` weight (layout only), and compute
  the decay and beta logits with two small GEMVs (`w_decay`, `w_beta`) into the `db` layout `gdp_recur` reads.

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
- Where the q and k LayerNorm of the indexer sit relative to `wq_b`: the host code that calls `index_q_prep` must match the
  release's `vllm/models/mistral/mistral_large5` order.

## Audit (read-only, 2026-12-17)

Fixed: expert input truncated to bf16 instead of rounded; expert grid beyond 65535 groups; expert staging sized for 8 rows at
decode (now `min(8, n_tokens)`); GDP conv left the history unset when `n_keep` was 0; GDP dot chains were one long fma chain
(now four); attention did one warp reduction per key and ran on one SM at decode (now one key a lane, 16 fixed splits and a
merge; the split depends on `topk` only, so results do not depend on the token count).

Known and left: `index_topk` needs `n_tokens * ctx_max` floats of logits, so the caller chunks prompt tokens; the indexer key
rows are read one row a thread (half-used sectors); `experts_plan` is one block with a scan per expert; GDP prefill is
sequential per head. None of these changes numerics.

## Commands for later (GPU and CPU; none was run)

```powershell
cmake --preset amperite
cmake --build --preset amperite --target mistral5_geometry_test mistral5_kernels_parity
ctest --preset amperite -R mistral5 -j
```

Microbench lines: run `mistral5_kernels_parity` and read the `bench` lines. Pack check without writing:

```powershell
python amperite/sm86/tools/convert/mistral5_pack.py --src <release dir> --out <name>.basalt --dry-run
```

Ask before any of these: they use the GPU and the CPU.
