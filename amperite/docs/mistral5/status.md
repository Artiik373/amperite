# Mistral 5 Nano: status

## Verified (RTX 3090 sm_86 @ 290.5 W, Windows x64, CUDA 13.5)

All tests pass: `mistral5_geometry_test`, `mistral5_kernels_parity`, `mistral5_cpu_experts_test`,
`test_mistral5_tekken.py`, `test_mistral5_gguf_pack.py`. Platform-boundary and stderr-logging checks pass with 0 hits.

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

- Streaming register MXFP4 GEMV (`mx4_gemv_narrow_kernel`) for `T <= 2` (`experts_forward T=2`: `136.7 -> 99.0–100.2 us`).
- 4-token tiled `recur_bv8_r2_kernel` in `gdp.cu` (`gdp_recur T=256`: `680 -> 470 us`).
- Selective prefill expert streamer (skips zero-hit experts, `-35.7%` DMA) and `kPartAuto = 8704` (fits 8K prompts in 1 part).
- Per-expert host RAM cache under `--resident-experts`: skips experts already in VRAM slots and keeps the prompt's
  lent-slot tail in RAM; with `--vram-reserve-mib 1600 --ram-reserve-mib 4096` on a 64 GiB host this removes the
  offloaded mapped experts (prefill 14,856 tokens: 1,033 -> 1,932 tok/s; 0 mapped stream blobs).
- Prompt-seeded VRAM cache, non-blocking pinned `adapt_vram_slots` (`warmup=48`, `steady=16`, `refill=2048`), and intra-block MTP cold-to-hot swaps (`draft`: `2.44 -> 2.22 ms`).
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
