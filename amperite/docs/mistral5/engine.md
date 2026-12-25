# Mistral 5 Nano: engine

Code: `amperite/sm86/models/mistral5/{engine.cpp,adapter.cpp,cpu_experts.cpp}`, headers in
`amperite/sm86/include/basalt/models/mistral5/`. Library `model_mistral5` (`amperite/mistral5_model.cmake`).

## Load

| Part | Where | How |
|---|---|---|
| trunk, head, mtp matrices | VRAM: BF16, Q8_0 `q8_planes`, or raw native slices | read through a 64 MiB pinned stage; BF16 stays raw, pure Q8_0 repacks to `q8_planes` + transposed scales for prefill, and native-IQ/mixed IQ/Q8_0/BF16 slices stay raw GGUF segments (`MatW::seg`). Decode runs raw segments through `iq_mmvq` (Q8_1 activations) for quantized slices and `bf16_gemv` for BF16 slices; prompts (`n > 8`) through `prefill::mmq` for quantized segments and `bf16_linear_strided` for BF16 segments. Adjacent same-format slices are contiguous rows and issue as one product. No dense weight is expanded to BF16 at load: dense runtime is the pack's raw ~2.15 GiB (trunk + MTP) instead of 9.31 GiB |
| embedding | regular host RAM (BF16 or Q8_0) | gathered on CPU into pinned buffer and copied H2D per step |
| routed experts | regular host RAM per block + VRAM slots | scalar/AVX2 CPU and shared `native_expert_grouped` GPU kernels for native-IQ raw slices; planar MXFP4 blobs use the existing `experts.cu`/`CpuExpertPool` kernels; `mtp0` skipped when `--spec < 2` |
| GDP, KV, indexer state | VRAM, sized for `--max-context` | `attn_ws` chunked to 64 rows; `--kv bf16` (default) or `int8` |

Projections sharing the same input are fused at load: GDP `wq|wk|wv|wo_gate|w_decay|w_beta` (`18528 x 3072`), GDP
`q|k|v` conv (`16896 x 4`), and Attention `wq|wk|wv|weights_proj|wk_idx` (`4740 x 3072`). At `n == 1`, each fused
projection executes in one GEMV launch for homogeneous BF16/Q8_0; native mixed segments write each segment directly into
the fused contiguous output. At `n > 1`, native mixed segments run per joined part into its strided destination.

## Hybrid expert tier & adaptive cache

- **VRAM-resident experts** run on GPU FP16 Tensor Cores (`experts_groups`) for planar MXFP4 packs; native-IQ packs
  run the raw GGUF slices through `basalt::kernels::native_expert_grouped` with `relu2_cap = 16` (`q8_1` input
  activations, `experts_weight_bf16` applies routing weights and BF16 rounding before `experts_combine*`).
- **Offloaded experts** run on `CpuExpertPool` (AVX2+FMA planar MXFP4 for legacy packs, or `native_gu_rows` /
  `native_quant_h` / `native_down_rows` for native-IQ raw slices) at full host RAM bandwidth overlapped with GPU
  `shared_expert` and VRAM-resident experts. `experts_combine_hybrid` sums masked GPU outputs with the small `[n, 768]`
  CPU partial sum.
- **Native-IQ experts**: each block carries per-expert `[up | down]` raw GGUF rows with its own type and byte size
  (`meta.experts.format = "iq_native"`, `block_bytes`, `up_types`, `down_types`; `experts.layout` v7).
- **Compact memory**: every VRAM expert slot and every RAM arena entry is a 256-byte-aligned span of its expert's exact
  block size (`slot_plan.hpp`), so the MTP block's larger size (3,342,336 B) no longer pads trunk slots or the arena;
  slot capacities are checked before adaptive swaps. On the native pack with the required flags: 11,203 of 14,848
  experts in VRAM (18.20 GiB, 1,704 KiB average slot), 3,645 in RAM (5.92 GiB, 0 mapped) versus the old uniform-stride
  `4,136` slots and `10,712` arena copies (`33.34 GiB`); without the MTP block (`--spec 0`) it is 11,682 of 14,336
  (18.36 GiB, 1,648 KiB average). The prompt-part path is not allocated for native-IQ packs;
  prompts run the eager 320-row chunk path (`moe_ffn`, including its DMA batches), so a 300-token prompt is one chunk,
  and decode keeps the CUDA-graph route/pre/post flow with native expert dispatch outside the graphs. Dense
  IQ/Q8_0/BF16 slices stay in raw native form and execute through `iq_mmvq`/MMQ (see Load).
- **Prefill (`n > 8`)**: the 320-row chunk path sends misses with `>= 4` pairs through the pinned DMA stage and `<= 3`
  pairs to CPU. Prompt parts (`n >= 512`, one part up to 16,384 rows) run resident experts on GPU, misses with `<= 8`
  pairs on a compact CPU token set, and the remaining misses stream once per layer through `copy_st` (up to 384 pinned
  ring slots with prompt-lent cache slots); GPU pair outputs are bf16 `y_ws`, combined by `experts_combine_bf16` or
  `experts_combine_hybrid_bf16_map`, and the part's wide-residual streams live in bf16 (`wide_*_b16`, bit-identical to
  the float stream path).
- **Initial VRAM placement**: with no `--expert-profile`, each block's experts are ranked by router bias (descending,
  expert id on ties), interleaved across blocks so slot counts stay spread evenly (the MTP block included); a profile's
  entries still rank first and bias order fills the rest. Router biases are read back to host memory at load.
- **Adaptive VRAM cache**: tracks host EMA pick counts and promotes hot offloaded experts into coldest VRAM slots after
  warm-up (warm-up: up to 24 swaps per decode window for the first 64 steps; steady: up to 16 swaps per window unless
  `--adapt-every N` sets the interval). The MTP block gets its own intra-block swap budget first (8 warm-up / 4 steady)
  so the drafter's hot experts are promoted even when trunk swaps fill the round. `--adapt-decay F` scales the counts. A promoted expert is published when its
  H2D finishes; evicted experts are copied GPU-to-host through a staging VRAM slot asynchronously, so every
  non-resident expert stays RAM-backed and prompt-lent tail slots never fall back to the file. `--expert-profile` /
  `--expert-profile-save` seed and export rankings.
- **`--resident-experts`**: the VRAM slots fill from the file first; the host RAM cache then takes individual
  expert blobs (skipping experts already in VRAM slots) at their exact compact sizes up to the RAM budget, and keeps a
  copy of the tail slots a prompt lends. Prompt heat promotes at most 256 experts at part end. The rest is read through
  a file mapping the RAM guard gives back under pressure. Off: every block is copied, and the load stops when RAM runs out.
- **CPU pool size**: `--pool-workers` / `--pool-affinity` as for the other models; with neither, all hardware threads
  less 2, at most 14.

`--drafter` takes `mtp` only; `--prefill` takes `auto` or a row count (native-IQ packs run fixed 320-row chunks).

## Forward & CUDA graphs

Decode windows (`1 <= n <= 8`) capture per-`(n, record)` CUDA graphs across every static region: `start` (`wide_broadcast`
through initial GDP/dense blocks), per-block `pre` (previous `moe_tail` + any standalone GDP blocks + mixer + router +
`down_proj` + D2H), `shared` (`sw1 + relu2 + sw2`), `post` (attention output + router + `down_proj` + D2H), and `end`
(final `moe_tail` + trailing GDP/dense blocks + `head_rows`). Only `pos`-dependent attention kernels and dynamic MoE
expert dispatch execute outside the graphs.

Prompts (`n > 8`) execute eagerly: parts up to 16,384 rows (legacy packs) run sub-chunks of 320 rows with `PQ8::gemm`
(Q8_0) / `bf16_linear` (BF16) / `prefill::mmq` (raw native IQ/Q8_0 segments) and one wide grouped expert pass per layer;
shorter chunks and native-IQ packs use the per-chunk path (a 300-token prompt is one 320-row chunk). Decode graphs for
`n = 1` and the active speculative window (and the drafter's catch-up graphs) are captured during load, and the dense
formats' `prefill::mmq` tiles are loaded there too, so the first prompt and verify window do not pay that cost. Decode
graphs commit finished cache swaps before each MoE layer's dispatch.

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
head) and un-normed wide readout `extra` (for MTP `mtp_norm_h`). Every draft is verified by the main model. Non-draft MTP
feeds (prompt prefill and accepted-row catch-up) update only the drafter's K/V and indexer-key caches, skipping its
query projections, top-k, MQA and output projection.

## Tokenizer, dialect & registration

`pretok_tekken` matches Mistral's Tekken split; server dialect is in `amperite/serve_models/mistral5.py` and
`serve/models/mistral5.py`. Its default chat template is `serve/models/mistral5_chat_template.jinja`: BOS, the first system
prompt, `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]` (low/high/max, any other value renders high), then
`[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]` when tools are passed, then the turns (`[INST]`, `[THINK]`, `[TOOL_CALLS]`,
`</s>`, `[TOOL_RESULTS]`). Registration patches are listed in `amperite/overrides.toml`.
