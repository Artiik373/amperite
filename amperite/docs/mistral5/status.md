# Mistral 5 Nano: status

## Verified (RTX 3090 sm_86 @ 290.5 W, Windows x64, CUDA 13.5)

All tests pass: `mistral5_geometry_test`, `mistral5_compact_memory_test`, `mistral5_kernels_parity`,
`mistral5_cpu_experts_test` (prints AVX-VNNI on/off, parity and blobs), `mistral5_iq_test` (pack and kernel cases: A/B
bitwise dense and expert kernels, dense column invariance, expert window invariance T=1..32, fused scratch sizes),
`test_mistral5_tekken.py`, `test_mistral5_gguf_pack.py`, `test_checkpoint_mistral5.py`. Platform-boundary, stderr-logging
and cu-include checks plus `amperite/drift.py --check` pass.

### Kernel microbenches (RTX 3090 @ 290.5 W)

| Kernel | Baseline | Optimized (sm_86) | Speedup |
|---|---:|---:|---:|
| `wide_write_read T=16` | 17.35 us | 9.38 us (167.8 GB/s) | 1.85x |
| `wide_write_read T=512` | 84.91 us | 67.89 us (741.4 GB/s) | 1.25x |
| `gdp_recur T=1` | 12.53 us | 9.46 us (166.3 GB/s) | 1.32x |
| `gdp_recur T=256` | 1128.14 us | 469.91 us (47.1 GB/s) | 2.40x |
| `index_topk ctx=32768 T=1` | 240.79 us | 66.34 us (67.2 GB/s) | 3.63x |
| `sparse_mqa T=1 topk=2048` | 57.02 us | 37.36 us (56.1 GB/s) | 1.53x |
| `experts_forward T=1` | 143.16 us | 61.11 us (547.0 GB/s) | 2.34x |
| `experts_forward T=2` | — | 100.15 us (667.5 GB/s) | — |
| `experts_forward T=16` | 1867.88 us | 227.64 us (352.4 GB/s) | 8.21x |
| `bf16_linear T=512 3072->9216` | 1679.67 us | 790.73 us (103.4 GB/s) | 2.12x |
| `cpu_experts 24x T=1` (14T AVX2, DDR5-4000) | - | 1464.42 us (54.8 GB/s) | - |
| `cpu_experts 24x T=2` (14T AVX2, DDR5-4000) | - | 1556.30 us (51.5 GB/s) | - |
| `native experts 16/16 G=24 T=1` (IQ2_XXS, bitwise) | 135.58 us | 95.00 us (409.8 GB/s) | 1.43x |
| `native experts 18/16 G=24 T=4` (IQ3_XXS/IQ2_XXS, bitwise) | 253.54 us | 149.28 us (324.0 GB/s) | 1.70x |
| `native experts 29/19 G=24 T=8` (IQ1_M/IQ1_S, bitwise) | 409.19 us | 231.42 us (135.1 GB/s) | 1.77x |
| `native experts 29/19 G=24 T=16` (IQ1_M/IQ1_S, bitwise) | 855.45 us | 372.74 us (83.9 GB/s) | 2.30x |
| `native experts 29/19 G=24 T=32` (IQ1_M/IQ1_S, bitwise) | 1,694.11 us | 808.35 us (38.7 GB/s) | 2.10x |
| `index_topk varied ctx=65536 T=1` (single -> multi) | 155.03 us | 119.76 us (74.4 GB/s) | 1.29x |
| `index_topk varied ctx=131072 T=1` (single -> multi) | 198.69 us | 156.21 us (114.1 GB/s) | 1.27x |
| `cpu_experts 4x T=1` (14T AVX2 -> AVX-VNNI, dev A/B) | 175.46 us | 145.04 us (92.2 GB/s) | 1.21x |
| `cpu_experts 4x T=2` (14T AVX2 -> AVX-VNNI, dev A/B) | 253.06 us | 219.87 us (60.8 GB/s) | 1.15x |
| `native experts 39/39 G=24 T=1` (MXFP4, unchanged) | 104.86 us | 104.65 us (766.5 GB/s) | 1.00x |

### End-to-end development A/Bs (RTX 3090 @ 290.5 W, i5-13600KF 14T, 64 GiB DDR5-4000)

Runs below were measured with background desktop GPU load (`~121–136 W`, `2–29%` util).

| Pack & mode | Resident experts | Decode | Prefill |
|---|---:|---:|---|
| MC-MXFP4-Q8_0 `--spec 2` (`p2200`, 1024 out) | 5,150 / 14,848 (16.03 GiB) | 79.2–81.1 tok/s (`run=15.18–15.57 ms`, `draft=2.22–2.24 ms`, 89.1% hit rate) | 2,431 tok: 1,753 ms layers (1,387 tok/s), 3,061–3,101 ms incl. cold first-sync |
| MC-MXFP4-Q8_0 `--spec 2` (`p8582`, 3 parts `4096`) | 5,122 / 14,848 (15.94 GiB) | — | 8,581 tok: 6,942 ms (1,236 tok/s), 18,427 DMA blobs |
| MC-MXFP4-Q8_0 `--spec 2` (`p8582`, 1 part `8704`) | 4,971 / 14,848 (15.47 GiB) | — | 8,581 tok: 5,084–5,335 ms (1,608–1,688 tok/s), 3,658–3,814 ms layers (2,250–2,346 tok/s), 7,296–7,304 DMA blobs |

### Implemented (recent)

- Native-IQ prompt experts: the wide sub-warp sub8 up/down kernels take 8 entries per weight decode when a batch averages
  at least 16 entries per group (`cap_entries >= 16 * cap_groups`), keeping the narrow path for smaller groups; both are
  bitwise equal to the generic path at G=24 T=1/2/4/8/16/32. On the native 8k prompt dev profile (`--spec 2`, required
  flags, background load) prefill went `5.96 -> 5.63 s` (`moe_vram 2.35 -> 2.09 s`, `moe_dma 0.94 -> 0.81 s`); the
  standalone T=16/32 sub8 A/B is 2.3x/2.1x. Raw-IQ dense prompt projections still use `prefill::mmq` and remain slower
  than the Q8_0 INT8 GEMM.
- Planar prompt part misses: `kPartCpuMaxPairs` 8 -> 16 lets 9..16-multiplicity RAM-resident misses run on the CPU pool
  instead of streaming; on the 8k spec0 prompt dev profile prefill went `3.39 -> 3.29 s`, streamed experts `5,074 ->
  4,434`, `moe_dma 955 -> 889 ms`; 24/32 pairs regressed (`3.41/3.37 s`) as CPU waits grew.
- Chunked prompt refill: prompt heat drains up to 64 cold->hot swaps per decode window from a 2048-swap budget (was one
  256-swap batch) without decaying the EMA during drain; `M5_PROFILE=1` adds per-window `swaps` and `refill` counters. The
  batch is capped to the 64 staging/bounce slots including MTP swaps, and the experts file view stays mapped while swaps
  are enabled so an evicted slot routed during its arena D2H copy has a valid host source. On the planar 8k prompt
  (`--spec 2 --max-new 64`, required flags, 51/50/51 windows, background load): 1024/64 `cpu=87.5`, `vram=364.7`,
  `swaps=38.9`, `refill=20.1`; 2048/64 `cpu=74.0`, `vram=376.9`, `swaps=51.3`, `refill=41.0`; 3072/64 `cpu=73.9`,
  `vram=378.9`, `swaps=62.6`, `refill=60.2` (not drained in 51 windows) — 2048/64 chosen.
- Verification after the chunked-refill fix: planar and native short spec0/spec2 and 8k `--spec 2` required-flag smokes
  pass; with `--adapt-every 0` the 600-token part vs chunk greedy outputs match (6 tokens) on both packs; with adaptive
  on, native part vs chunk diverged at the fourth arbitrary token through placement/refill differences as documented.
- Adaptive cache tuning: steady decay 0.97, min hot 1.0, cold ratio 1.15, cold bias 0.4, dwell 8 decode windows; on
  `bench_conv` `--max-new 256 --spec 2` profile A/B, CPU jobs/window fell `80.7 -> 73.6` vs the old 0.96/1.2/1.5/0.8
  thresholds at the same ~20 swaps/window; dwell 16 (`78.9`) and decay 0.98 (`80.0`) were worse.
- Indexer multi-block select: long-context decode (`ctx >= 65536`, `<= 16` token rows, scratch supplied) computes the
  radix threshold once then counts and fills 64 chunks per token in stream order without cross-block spin barriers;
  ties and varied keys match the single-block selector at 65536 and 131072. Varied T=1 A/B single -> multi: `155.03 ->
  119.76 us` at 65536 and `198.69 -> 156.21 us` at 131072.
- CPU AVX-VNNI W2 path: `cpu_experts_vnni.cpp` quantizes W2 inputs per 4-channel lane to int16 and decodes MXFP4 weights
  to int16 for `vpdpwssd`, used for jobs `n <= 2` on AVX-VNNI CPUs; W1 and `n >= 3` remain the exact AVX2 path. Parity
  vs `ref::expert_one`: `max_rel 7.2e-3` at T=1, `9.9e-3` at T=2 (tolerance 3e-2; `max_abs 4.0` is one bf16 ULP at
  large values), T=4 unchanged `2.86e-5`. Paired `mistral5_cpu_experts_test` 4x blobs: T=1 `175.46 -> 145.04 us`, T=2
  `253.06 -> 219.87 us`, T=4 unchanged; engine `bench_conv` VNNI off -> on `cpu_w 7.43 -> 7.05 ms`, `run 21.60 ->
  20.56 ms` (dev profile, background load).
- Shipped expert profile: `load_experts` uses `--expert-profile`, else an earlier `--expert-profile-save`, else the
  installed `data/profiles/mistral5-72x512.prof` (29x512, sliced to 28 layers when the drafter is off). Profile pairs are
  per-layer hotness rankings (bias order fills any remaining ranks), not a global list; `slot_plan.hpp` interleaves rank
  `r` across every block so each block's hottest experts are resident before deeper ranks. Earlier code consumed profile
  pairs sequentially, which could fill only the first blocks; with no profile, `plan_expert_order` keeps the bias order
  unchanged.
- Prompt-part workspace aliasing: no separate 1.25 GiB part allocation at load. `PartLayout` places all device part
  buffers in the tail of the slot arena; `n_slots_base` marks the tail experts sharing that region. A long prompt
  evicts only the slot suffix the running part's layout overlaps (retaining host copies, including a RAM arena copy
  under `--resident-experts` and masking them from cache promotion) and restores them into the same slots before the
  next decode, updating `dev_tabs`. This lets the tier plan slots with the full free VRAM minus the reserve and gives
  the slot plan back the tail after every prompt. Part host buffers are allocated once on first use at the planned
  maximum size; `chunk_rows()` reports the planned part size and falls back to 320-row chunks if allocation fails.
- Prompt-part tail sizing and fixed streamer ring: `configure_part` builds the layout for the current part's rows
  (rounded to 320) and `part_workspace_base` chooses the largest slot-tail base that holds it, so a short prompt evicts
  only the tail it needs and a mapped larger layout is reused for smaller parts. Removed prompt cache-slot lending
  (`lend_slots`/`restore_lent` and the ring extension): streamed experts use the fixed 64-slot staging ring, and
  `place_host_experts` keeps host copies only for the workspace-tail slots (`n_slots_base`), checking slot capacities
  before swaps. `mistral5_compact_memory_test` covers `part_workspace_base`; planar and native greedy outputs matched
  prior runs on short and 8k/20k prompts and post-prefill decode restored the tail cleanly.
- Adaptive cache dwell and indexer select (earlier pass): promoted or restored experts stay resident at least 8 decode
  windows (`promoted_at`) before becoming cold-swap candidates, damping routing-noise churn. The first-entry 256-swap
  prompt refill was superseded by the chunked 2048/64 drain above (ratio 1.15); on an 8k prompt development profile
  average CPU jobs/window over the next 14 windows fell `206.6 -> 132.8` and `cpu_w` `15.8 -> 9.8 ms`.
  `index_topk` compacts the radix prefix bucket (up to 8192 keys) into shared memory once its high bytes select the
  bucket, uses warp-scan counts with four positions/thread and skips full-array passes when ties are absent; standalone
  A/B of the select kernel on varied logits measured `179 -> 71 us` at ctx 32768 and `794 -> 208 us` at 131072 T=1
  (tied-logit fallback stays within ~1.05x faster; multi-block count/fill now extends long-context decode).
  `kernels_parity` now checks tied top-2048 identity and varied exactness plus multi matches at ctx 65536 and 131072.
  `cpu_experts.cpp` shares activation vectors across two rows and two tokens in the `NT=2` dot and dispatches the
  AVX-VNNI W2 path for `n <= 2`; parity passes and the 24-blob bandwidth bench remains ~44 GB/s.
  `mistral5_compact_memory_test` also covers `part_workspace_base`.
- Native-IQ prompt parts: enabled for `iq_native` packs with the same `PartLayout`-aliased workspace, adding `p_act_q8`
  for the part's q8_1 latent activations. `native_part_groups` batches 32-pair `ExpertGroupW` groups into
  `native_expert_grouped` calls capped at `nat_max_pairs` (3,200), writes compact float rows to `y_ws`, then
  `experts_weight_bf16_scatter` weights and BF16-rounds them into the same bf16 workspace used by `experts_combine*`.
  The streamer now copies each expert's own `block_size_of(id)` bytes (`streamer.bytes`) and native streamed groups use
  only the fixed staging ring (`ring_n = kStreamSlots`), so variable per-layer native block sizes cannot overflow a
  lent slot; `place_host_experts` forces host copies for the shared tail and lent tail even when initially resident.
  Native and planar prompt-part greedy outputs were checked against the chunk path (native 519-token prompt, spec0,
  required flags: both produce the same two decoded ids).
- Draft vocabulary head: `--draft-vocab FILE|none` (default installed `data/draft-vocab/mistral5-mtp.txt`, 32,768 tokens)
  builds a compact `draft_head` by gathering the subset's raw rows (`gather_rows_bytes`) from the pack's Q8_0, BF16 or
  single-segment native-IQ head: 102 MiB for the planar Q8_0 head and 41 MiB for the native-IQ head, allocated before
  slot planning. MTP graph/non-graph draft steps score only those rows; `pick_prob_map_d2h_signal` returns the mapped
  real token id and the subset softmax probability (draft policy confidence; main-model head/logits and verification are
  unchanged). `--draft-vocab none`, an unavailable default list or an unsupported head layout keeps the full head.
  `amperite/mistral5_model.cmake` now links `spec` for the shared draft-vocab reader; `adapter.cpp` wires the flag.
- Verification: `mistral5_compact_memory_test` covers `plan_expert_order` profile/fallback interleaving;
  `mistral5_kernels_parity` adds `pick_prob_map_d2h_signal`, `gather_rows_bytes` parity and microbenches;
  `mistral5_iq_test` adds bitwise `experts_weight_bf16_scatter` parity and a microbench. Both pack formats were smoked
  under the required flags: short planar spec0/spec2 greedy outputs match; native spec0/spec2 short greedy outputs and
  native chunk-vs-part prompt outputs match, with no NaNs.

### Implemented (prior recent)

- Native-IQ expert kernels: fused sub-warp gate/up + clamped-squared-ReLU + q8_1 (types 16/17/18/19/21/22/29),
  48-byte shared activation slots, codebook tables staged once per block, double-buffered shared tiles for the K=128
  down, exact column counts 1..6, and lean `Split` loads; bitwise equal to the generic path across G=24 T=1..32 and all
  pack type pairs (1.4-1.5x T=1, 1.5-1.9x T=4/8). `native_expert_fused_scratch_bytes` drops the unused float scratch
  (about 150 MiB at kChunk 320) when the selected layout takes only the fused kernels.
- Native dense execution: adjacent same-format slices of joined matrices (all dense slice sizes are 256-byte multiples)
  issue as one `iq_mmvq`/`prefill::mmq`/`bf16_gemv` product in decode and prompt; one Q8_1 quantization per joined
  input; `kChunk = 320` so a 300-token prompt is one chunk; decode graphs for the active speculative window, MTP graphs
  and the dense formats' prompt MMQ tiles are readied during load.
- Draft path: non-draft MTP feeds (prompt prefill and accepted-row catch-up) compute only the drafter's K/V and
  indexer-key caches instead of its discarded query, top-k, MQA and output projection; MTP graphs for the active
  speculative depth are pre-captured. On a repeated-token prompt 16 greedy tokens are identical for spec0 and spec2
  with 4/12 drafts accepted (`draft 1.45 ms`, `verify 17.10 ms` per window, 16 tokens 223 ms vs 199 ms spec0).
- Router-bias initial VRAM placement (per block, slots spread evenly, bias read to host at load): on a 329-window
  routing trace the fixed initial set drops CPU jobs/window `302 -> 250`; with adaptive swaps, paired 96-token runs on
  the required flags average `cpu=155.6 -> 140.5` jobs/window, `cpu_w=12.05 -> 10.92 ms`, `cpu_gap=10.69 -> 9.71 ms`,
  and `verify=24.94 -> 23.83 ms/window` (`run=24.30 -> 23.38 ms`). At 512 tokens: `cpu=68.1 -> 62.6`,
  `cpu_w=5.66 -> 4.83 ms`, `cpu_gap=4.90 -> 4.02 ms`; GPU phases dominate wall time and background GPU load moves
  512-token `verify` by ~1 ms between runs (`18.77 -> 18.22` in one pair, `20.09 -> 20.72` in a later pair).
  The cache swaps stay at baseline budgets (24 warm-up / 16 steady); larger caps lowered CPU jobs further but raised
  swap traffic and slowed runs. A 14,856-token prefill check stays at 2,256 tok/s (6.58 s, one part).
- Speculative-depth sweep (96 tokens, `--spec N` on the required flags): `spec 2` `verify 27.2 ms + draft 2.9 ms`
  (`1.58 tok/window`), `spec 3` `34.2 + 6.1` (`1.79`), `spec 4` `38.6 + 8.9` (`1.86`), `spec 5` `48.2 + 12.0`
  (`1.86`), `spec 8` `62.0 + 21.6` (`1.86`). Per-position acceptance was `34/51`, `8/51`, `2/51`, `0/51...`; extra
  draft tokens add MoE expert verification work almost linearly, so fixed windows deeper than 1 draft lose throughput.
  Added real MTP head confidence (`pick_prob_d2h_signal`; previously fixed `0.5`) for serve's draft policy and gave
  the MTP block independent adaptive swap budget (`8/4` per window), cutting draft time `3.15 -> 2.56 ms` at spec2
  (`8.87 -> 8.43 ms` for 3 drafts at spec4) with identical greedy output.
- RAM-backed adaptive cache (first version): evicted resident experts are staged GPU-to-host asynchronously into the
  promoted expert's host arena slot, commit is two-phase and non-blocking, warm-up cap 24 / steady cap 16, initial
  minimum hot heat 1.2 and one-shot 256 prompt refill (tuned to 1.0 and chunked 2048/64 above). With `--spec 2
  --max-new 512` on the required flags: verify `20.9 ms/window` (`run=20.0 ms`, `cpu_w=5.7 ms`, `cpu=68` jobs,
  `vram=378` groups) vs `34.3 ms/window` (`cpu_w=23.4 ms`, 32% resident groups) with `--adapt-every 0`; 96-token verify
  `27.7 ms/window`, draft `3.2 ms`.
- 16,384-row auto prompt parts with bf16 wide-residual streams (`wide_*_b16`, bit-identical) and bf16 wide expert
  outputs; part CPU hybrid offload for misses with `<= 16` pairs (compact token gather/scatter, `gather_rows_flat`,
  `experts_combine_hybrid_bf16_map`). 14,856-token prefill: `6.43-6.60 s` (`2,252-2,310 tok/s`) vs `7.69 s`
  (`1,932 tok/s`) before; 1,023-token prefill `966 ms` (`1,061 tok/s`, `moe_dma 496 ms`, 3,363 CPU jobs) vs `1,335 ms`
  (`766 tok/s`, `moe_dma 918 ms`); 21-token post-prompt first-decode stall after a 14,856-token prompt dropped from
  ~1.0 s to ~50 ms (`32 generated in 880 ms`).
- Router xreg prompt path processes 8 tokens per block for `n >= 256` (4 below), bit-exact to the old order
  (`hy4flash_kernels_parity` router checks equal); `moe_route` region about `451 -> 415-443 ms` on 14,856-token parts.
- Streaming register MXFP4 GEMV (`mx4_gemv_narrow_kernel`) for `T <= 2` (`experts_forward T=2`: `136.7 -> 99.0–100.2 us`).
- 4-token tiled `recur_bv8_r2_kernel` in `gdp.cu` (`gdp_recur T=256`: `680 -> 470 us`).
- Selective prefill expert streamer (skips zero-hit experts, `-35.7%` DMA); `kPartAuto = 16384` (fits 16K prompts in 1 part).
- Per-expert host RAM cache under `--resident-experts`: skips experts already in VRAM slots and keeps the prompt's
  lent-slot tail in RAM; with `--vram-reserve-mib 1600 --ram-reserve-mib 4096` on a 64 GiB host this removes the
  offloaded mapped experts (prefill 14,856 tokens: 1,033 -> 1,932 tok/s; 0 mapped stream blobs).
- Prompt-seeded VRAM cache, non-blocking pinned `adapt_vram_slots` (`warmup=24`, `steady=16`, chunked `refill=2048/64`), and intra-block MTP cold-to-hot swaps.
- AVX2 `[7/6]` Pade `fast_tanh_pos` and 5 ms worker spin-window in `cpu_experts.cpp`.

## Implemented

- Optimized sm_86 CUDA kernels ([kernels](kernels.md)): register-resident `wide_write_read`, `BV=8` / fused coalesced
  `gdp_recur`, FP16 TC `index_topk`, 32-split BF16 TC `sparse_mqa`, 3-stage `cp.async` FP16 TC `experts_groups`,
  `128x128x32` `cp.async` `bf16_linear`.
- AVX2+FMA planar MXFP4 `CpuExpertPool` overlapped with GPU `shared_expert` and VRAM experts, plus double-buffered
  prefill DMA for high-multiplicity misses.
- Native Q8_0 trunk/head/MTP/embedding path (`q8_planes` shared between decode MMVQ and `prefill::q8` INT8 TC GEMM).
- Per-`(n, record)` CUDA graphs for decode windows, fused input projections (`gdp_in`, `attn_in`), and adaptive VRAM
  expert promotion with fast cold warmup.
- `mistral5_gguf_pack.py` extended for native `mistral5` MC-MXFP4-Q8_0 GGUFs (lossless MXFP4 planar repack, raw Q8_0
  carry, MTP section + `mtp0`, Tekken merge reconstruction).

## Not done

- Tool-call grammar and parser.
- Running-state checkpoints and conversation cells (`running_state`, `save_cells`).
- Multi-slot batching and `basalt-bench --kld` quality gate against a release reference.

## Native-IQ GGUF pack (option 3)

- Converter path: `mistral5_gguf_pack.py --native-iq [--attach-from PACK]` for legacy `nemochonk` IQ/Q8_0 GGUFs.
  `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf` (28,141,301,344 B = 26.19 GiB; experts 22.54 GiB, dense 3.66
  GiB) becomes `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS-native.basalt` at **31,646,157,329 B = 29.47 GiB**:
  raw IQ dense trunk 3.57 GiB, raw native-IQ expert slices 24.13 GiB (28 MoE blocks plus copied GGML MXFP4 `mtp0`
  1.59 GiB), copied vision 1.67 GiB, MTP 0.08 GiB, tokenizer/meta ~0.01 GiB. The old requantising path wrote 57.3 GiB
  for the same source because it expanded experts to planar MXFP4 (46.22 GiB) and dense to BF16 (9.31 GiB).
- Data checks: every MoE block/expert 0 and 511 slice byte-identical to the source GGUF; `mtp0` expert 0/511 lossless
  inverse of the old planar MXFP4 blob; all pack sections verify. Engine loader validates native `block_bytes` against
  `NativeExpertLayout`/`NativeFmt` (768->4096->768, `relu2_cap=16`).
- Parity (`mistral5_iq_test`): 12 unique `(up_type,down_type)` pairs at real geometry vs double dequantized reference:
  CPU relative 9.1e-3 to 1.33e-2, GPU 5.7e-3 to 8.40e-3, CPU-GPU 1.0e-2 to 1.46e-2 (activation quantization only).
  Native dense projection paths for types 16/17/18/19/21/22/29/8/14: decode (`iq_mmvq`, Q6_K via `native_mmvq`) RMS
  5.1e-3 to 5.6e-3, prompt (MMQ) RMS 5.2e-3 to 5.5e-3, strided output bit-equal with untouched guards;
  `bf16_linear_strided` bit-equal to `bf16_linear`; `experts_weight_bf16` bitwise. The decode-once `Split` kernels
  are bit-identical to the old per-column kernels at N=1..5 and row-count invariant; native sub8 experts are
  bit-identical to the generic kernels at G=24 T=1/2/4/8/16/32 (8-entry wide pass for large prompt groups).
  `mistral5_compact_memory_test` passes. Existing `mistral5_kernels_parity`, `mistral5_geometry_test` and
  `mistral5_cpu_experts_test` remain PASS.
- Runtime memory (compact slots/arena, dense raw): on the required flags the native pack with `--spec 0` places
  **11,682 of 14,336** experts in VRAM (**18.36 GiB**, 1,648 KiB average slot; MTP slots own their 3,342,336 B size
  instead of padding trunk slots) and **3,358** in a page-locked RAM arena (**5.28 GiB**, 0 mapped); with `--spec 2`
  and the 41 MiB draft head it places **11,178 of 14,848** in VRAM (**18.16 GiB**) and **4,361** in RAM (**7.09 GiB**,
  0 mapped). The RAM arena includes copies of the slots whose bytes share the prompt-part workspace tail and of the
  lent-slot tail, so eviction/restore and prompt streaming do not fall back to the mapped file. Dense weights stay raw
  (trunk + MTP ~2.15 GiB instead of 9.31 GiB BF16).
- Engine smoke (RTX 3090 @ 290.5 W, required flags `--vram-reserve-mib 1600 --ram-reserve-mib 4096
  --resident-experts --kv int8`, no profiler, background desktop GPU load): spec0 20-token prompt prefill 83 ms,
  prompt 104 ms, 12 tokens 145 ms; spec2 same prompt prefill 89 ms, prompt 105 ms, 12 tokens 235 ms (0/11 drafts on
  arbitrary token ids); repeated-token prompt 16 tokens agree spec0/spec2 (`4/12` drafts accepted, draft 1.45 ms,
  verify 17.10 ms, 199 vs 223 ms). 299-token prompt prefill 342 ms spec0 / 328 ms spec2 (prompt 357/339 ms, one chunk;
  previously 564 ms); 3-token prompt CPU-only 156 ms (2 prefill tokens 131 ms); legacy planar-MXFP4 Q8_0 pack spec2
  still runs (4 tokens 112 ms, MTP drafts, same flags). Native-IQ dense stays in raw IQ/Q8_0/BF16 segments (`iq_mmvq`
  decode, `prefill::mmq` prompt, `bf16_linear_strided` for BF16 slices); native experts run from raw slices with the
  shared IQ kernels, and prompt parts are enabled for native packs through `native_part_groups`.

## Upstream v0.11 merge kernel wins (local merge, not pushed)

- Shared router (`src/kernels/cuda/router.cu`): upstream v11's 3072-wide BF16 early-staging / formatted prompt
  router kernels, 512-expert top-10 sigmoid selection and xreg stage kept beside Amperite's 8-token prompt path.
  `router_logits_parity` and `router_geometry_test` pass (bitwise single/multi-token, 102,820 tokens checked).
- Shared IQ/MXFP4 kernels (`amperite/sm86/kernels/cuda/iq_kernels*.cuh`, `mxfp4_*`): upstream v11's sparse
  column-major MXFP4 down path, relu2 half-warp fused masks, sparse sector/down kernels and `kGu2MinBlocks`
  launch bounds merged into the sm86 twins; `native_expert_parity --gateless/--mxfp4/--q8k-quant` and NVFP4
  synthetic parity pass (bitwise/CPU-GPU parity lines above updated on the merged build).
- `gdn_prompt` twin ported upstream v11 generation-header support; `iq_kernels`/`i8_gemm` twins follow upstream
  header API additions (slice `act_scales`; `--q8k` unchanged). CPU pool + native expert merged upstream
  sector/sparse-down additions beside Amperite MS/FITQ/Q4_U paths; all Mistral5 kernel/geometry/CPU-expert tests pass.
- Suffix drafter twin ported upstream `propose_series`/`lookup_rows` series verification; `suffix_shadow_burst_test`
  passes. Blackwell-only block-scaled MMA paths (Muse STQ MXFP8 prompt / MXFP4 dense, sm90+ cluster/TMA paired
  window gemm, qwen4 tensor TP2) are not active in this sm86 build; Amperite model/kernel forks for qwen4exp and
  museglimmer stay on their existing sm86 implementations.
