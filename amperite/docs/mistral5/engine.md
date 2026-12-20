# Mistral 5 Nano: engine

Code: `amperite/sm86/models/mistral5/{engine.cpp,adapter.cpp,cpu_experts.cpp}`, headers in
`amperite/sm86/include/basalt/models/mistral5/`. Library `model_mistral5` (`amperite/mistral5_model.cmake`).

## Load

| Part | Where | How |
|---|---|---|
| trunk, head, mtp matrices | VRAM (BF16 or Q8_0 `q8_planes`) | read through a 64 MiB pinned stage; Q8_0 repacked via `q8_planes` + transposed scales for prefill |
| embedding | regular host RAM (BF16 or Q8_0) | gathered on CPU into pinned buffer and copied H2D per step |
| routed experts | regular host RAM per block + VRAM slots | no 50 GiB pinned RAM lock; VRAM slots sized after all buffers/KV/MTP are allocated; `mtp0` skipped when `--spec < 2` |
| GDP, KV, indexer state | VRAM, sized for `--max-context` | `attn_ws` chunked to 64 rows; `--kv bf16` (default) or `int8` |

Projections sharing the same input are fused at load: GDP `wq|wk|wv|wo_gate|w_decay|w_beta` (`18528 x 3072`), GDP
`q|k|v` conv (`16896 x 4`), and Attention `wq|wk|wv|weights_proj|wk_idx` (`4740 x 3072`). At `n == 1`, each fused
projection executes in a single GEMV launch; at `n > 1`, Q8_0 uses segmented MMVQ/GEMM.

## Hybrid expert tier & adaptive cache

- **VRAM-resident experts** run on GPU FP16 Tensor Cores (`experts_groups`).
- **Offloaded experts** run on `CpuExpertPool` (AVX2+FMA) at full host RAM bandwidth overlapped with GPU `shared_expert`
  and VRAM-resident experts. `experts_combine_hybrid` sums masked GPU outputs with the small `[n, 768]` CPU partial sum.
- **Prefill (`n > 8`)**: offloaded experts with `>= 4` tokens stream via double-buffered pinned DMA (`copy_st`) to GPU
  Tensor Cores while low-multiplicity (`<= 3`) misses run concurrently on CPU.
- **Adaptive VRAM cache**: tracks host EMA pick counts and promotes hot offloaded experts into coldest VRAM slots
  (double-buffered H2D bounce; faster warmup every 4 steps for the first 96 steps, then every 16 steps steady-state).
  `--adapt-every N` sets the steady interval (0: off; warm-up uses the smaller of 4 and N) and `--adapt-decay F` the
  factor on the counts each round (default 0.9). `--expert-profile` / `--expert-profile-save` seed and export rankings.
- **`--resident-experts`**: the VRAM slots fill from the file first; the RAM copy then takes the expert blocks with the
  fewest VRAM experts, as many as the RAM budget holds (free RAM less `--ram-reserve-mib` and 1 GiB for the rest of the
  load). The other blocks are read through a file mapping the RAM guard gives back under pressure. Off: every block is
  copied, and the load stops when RAM runs out.
- **CPU pool size**: `--pool-workers` / `--pool-affinity` as for the other models; with neither, all hardware threads
  less 2, at most 14.

`--drafter` takes `mtp` only and `--prefill` takes `auto` only (fixed 256-row chunks).

## Forward & CUDA graphs

Decode windows (`1 <= n <= 8`) capture per-`(n, record)` CUDA graphs across every static region: `start` (`wide_broadcast`
through initial GDP/dense blocks), per-block `pre` (previous `moe_tail` + any standalone GDP blocks + mixer + router +
`down_proj` + D2H), `shared` (`sw1 + relu2 + sw2`), `post` (attention output + router + `down_proj` + D2H), and `end`
(final `moe_tail` + trailing GDP/dense blocks + `head_rows`). Only `pos`-dependent attention kernels and dynamic MoE
expert dispatch execute outside the graphs.

Prompts (`n > 8`) execute eagerly in chunks of up to 256 rows (`PQ8::gemm` for Q8_0, `bf16_linear` for BF16).

## Images (`--vision`)

The encoder and preprocessing are Basalt's (`src/models/mistral5/vision.cpp`, built as `mistral5_image`,
`amperite/mistral5_vision.cmake`). The pack's `vision` section comes from the release's mmproj:

```
python amperite/sm86/tools/convert/mistral5_attach.py --mmproj mmproj.gguf --params params.json --into PACK.basalt --undo-dir DIR
```

The mmproj's Q8_0 matrices stay Q8_0 in the pack and are rounded to BF16 as they are staged in page-locked RAM. The card
keeps one picture's work buffers free (`vram_reserve` grows by them), so fewer expert slots are resident.

## State, rollback & drafter (`mtp_layers.0`)

Per attention layer: K and V `[ctx][256]` bf16 (1,024 bytes per position), indexer codes `[ctx][128]` and scales. With
`--kv int8`, K and V are signed 8-bit codes `[ctx][256]` with an fp16 scale per 64 channels in a separate plane (528 bytes
per position, `kv_store_int8`, read by `sparse_mqa_int8`); the VRAM saved goes to expert slots, which are sized after the
KV. The MTP layer's cache follows the same format. The load line names the format and its size. Per GDP layer: conv history and
`[24][64][128]` fp32 state. Drafted windows (`n > 1`) snapshot GDP state and replay `n_keep` rows on rejection.

MTP activates when `mtp_linear.weight` and `mtp0` exist and `--spec >= 2` (default `--spec 2` for hybrid VRAM+RAM
throughput; `--spec 4` uses full depth 3). The final `wide_write_read` writes both `out_norm`-normalized `xo` (for the
head) and un-normed wide readout `extra` (for MTP `mtp_norm_h`). Every draft is verified by the main model.

## Tokenizer, dialect & registration

`pretok_tekken` matches Mistral's Tekken split; server dialect is in `amperite/serve_models/mistral5.py`. Registration
patches are listed in `amperite/overrides.toml`.
