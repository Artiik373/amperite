# Mistral 5 Nano: status

## Verified (RTX 3090 sm_86 @ 290.5 W, Windows x64, CUDA 13.5)

All tests pass: `mistral5_geometry_test`, `mistral5_compact_memory_test`, `mistral5_kernels_parity`,
`mistral5_cpu_experts_test`, `mistral5_iq_test` (pack and kernel cases), `test_mistral5_tekken.py`,
`test_mistral5_gguf_pack.py`, `test_checkpoint_mistral5.py`. Platform-boundary and stderr-logging checks pass with 0
hits.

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
| `cpu_experts 24x T=1` (14T AVX2, DDR5-4000) | — | 1464.42 us (54.8 GB/s) | — |
| `cpu_experts 24x T=2` (14T AVX2, DDR5-4000) | — | 1556.30 us (51.5 GB/s) | — |

### End-to-end development A/Bs (RTX 3090 @ 290.5 W, i5-13600KF 14T, 64 GiB DDR5-4000)

Runs below were measured with background desktop GPU load (`~121–136 W`, `2–29%` util).

| Pack & mode | Resident experts | Decode | Prefill |
|---|---:|---:|---|
| MC-MXFP4-Q8_0 `--spec 2` (`p2200`, 1024 out) | 5,150 / 14,848 (16.03 GiB) | 79.2–81.1 tok/s (`run=15.18–15.57 ms`, `draft=2.22–2.24 ms`, 89.1% hit rate) | 2,431 tok: 1,753 ms layers (1,387 tok/s), 3,061–3,101 ms incl. cold first-sync |
| MC-MXFP4-Q8_0 `--spec 2` (`p8582`, 3 parts `4096`) | 5,122 / 14,848 (15.94 GiB) | — | 8,581 tok: 6,942 ms (1,236 tok/s), 18,427 DMA blobs |
| MC-MXFP4-Q8_0 `--spec 2` (`p8582`, 1 part `8704`) | 4,971 / 14,848 (15.47 GiB) | — | 8,581 tok: 5,084–5,335 ms (1,608–1,688 tok/s), 3,658–3,814 ms layers (2,250–2,346 tok/s), 7,296–7,304 DMA blobs |

### Implemented (recent)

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
- RAM-backed adaptive cache: evicted resident experts are staged GPU-to-host asynchronously into the promoted expert's
  host arena slot, commit is two-phase and non-blocking, warm-up cap 24 / steady cap 16, minimum hot heat 1.2, and
  prompt refill is capped at 256 experts. With `--spec 2 --max-new 512` on the required flags: verify `20.9 ms/window`
  (`run=20.0 ms`, `cpu_w=5.7 ms`, `cpu=68` jobs, `vram=378` groups) vs `34.3 ms/window` (`cpu_w=23.4 ms`, 32% resident
  groups) with `--adapt-every 0`; 96-token verify `27.7 ms/window`, draft `3.2 ms`.
- 16,384-row auto prompt parts with bf16 wide-residual streams (`wide_*_b16`, bit-identical) and bf16 wide expert
  outputs; part CPU hybrid offload for misses with `<= 8` pairs (compact token gather/scatter, `gather_rows_flat`,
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
- Prompt-seeded VRAM cache, non-blocking pinned `adapt_vram_slots` (`warmup=24`, `steady=16`, `refill=256`), and intra-block MTP cold-to-hot swaps.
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
  `bf16_linear_strided` bit-equal to `bf16_linear`; `experts_weight_bf16` bitwise.
  `mistral5_compact_memory_test` passes. Existing `mistral5_kernels_parity`, `mistral5_geometry_test` and
  `mistral5_cpu_experts_test` remain PASS.
- Runtime memory (compact slots/arena, dense raw): on the required flags the native pack places **11,156 of 14,848**
  experts in VRAM (**18.13 GiB**, 1,704 KiB average slot; MTP slots own their 3,342,336 B size instead of padding trunk
  slots) and **3,692** in a page-locked RAM arena (**6.00 GiB**, 0 mapped), versus the earlier `4,136` uniform-stride
  slots (`12.87 GiB` allocated for roughly 6.9 GiB of expert data) and `10,712` arena copies (`33.34 GiB`). Dense weights
  stay raw (trunk + MTP ~2.15 GiB instead of 9.31 GiB BF16); CPU-only (`--vram-reserve-mib 30000`, spec0) puts all 14,336
  non-MTP experts in the compact RAM arena at **22.54 GiB**. `--vision` still stages the 3.11 GiB encoder (10,631 slots,
  17.28 GiB).
- Engine smoke (RTX 3090 @ 290.5 W, required flags `--vram-reserve-mib 1600 --ram-reserve-mib 4096
  --resident-experts --kv int8`): spec2 20-token prompt prefill 160 ms (19 tokens), 12 tokens 150 ms (4/7 drafts
  accepted); spec0 same 12 greedy tokens agree; 299-token prompt prefill 564 ms; 3-token prompt CPU-only 205 ms;
  legacy planar-MXFP4 Q8_0 pack spec2 still runs (MTP drafts, same flags). Native dense stays in raw IQ/Q8_0/BF16
  segments (`iq_mmvq` decode, `prefill::mmq` prompt, `bf16_linear_strided` for BF16 slices); native experts run from
  raw slices with the shared IQ kernels; prompt parts remain disabled for native packs (eager 256-row chunks).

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
