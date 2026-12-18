# Mistral 5 Nano: status

## Verified (RTX 3090 sm_86 @ 290.5 W, Windows x64, CUDA 13.5)

All tests pass: `mistral5_geometry_test`, `mistral5_kernels_parity`, `mistral5_cpu_experts_test`,
`test_mistral5_tekken.py`, `test_mistral5_gguf_pack.py`. Platform-boundary and stderr-logging checks pass with 0 hits.

### Kernel microbenches (RTX 3090 @ 290.5 W)

| Kernel | Baseline | Optimized (sm_86) | Speedup |
|---|---:|---:|---:|
| `wide_write_read T=16` | 17.35 us | 8.21 us (191.5 GB/s) | 2.11x |
| `wide_write_read T=512` | 84.91 us | 68.26 us (737.4 GB/s) | 1.24x |
| `gdp_recur T=1` | 12.53 us | 9.95 us (158.0 GB/s) | 1.26x |
| `gdp_recur T=256` | 1128.14 us | 746.19 us (29.6 GB/s) | 1.51x |
| `index_topk ctx=32768 T=1` | 240.79 us | 92.87 us (48.0 GB/s) | 2.59x |
| `sparse_mqa T=1 topk=2048` | 57.02 us | 42.05 us (49.9 GB/s) | 1.36x |
| `experts_forward T=1` | 143.16 us | 91.14 us (366.7 GB/s) | 1.57x |
| `experts_forward T=16` | 1867.88 us | 345.50 us (232.2 GB/s) | 5.41x |
| `bf16_linear T=512 3072->9216` | 1679.67 us | 747.32 us (109.4 GB/s) | 2.25x |
| `cpu_experts 24x T=1` (14T AVX2) | — | 1580.27 us (50.8 GB/s) | — |

### End-to-end development A/Bs (RTX 3090 @ 290.5 W, i5-13600KF 14T)

| Pack & mode | Resident experts | Decode | Notes |
|---|---:|---:|---|
| Q3_K_M BF16 `--spec 0` (baseline) | 4,282 / 14,336 (13.33 GiB) | 20.48 tok/s (64 tok) | prefill 255 tok: 298.6 tok/s |
| Q3_K_M BF16 `--spec 0` (optimized) | 4,312 / 14,336 (13.42 GiB) | 42.85 tok/s (128 tok) | 2.09x; prefill 255 tok: 396.0 tok/s |
| MC-MXFP4-Q8_0 `--spec 0` | 5,376 / 14,336 (16.73 GiB) | 50.43 tok/s (128 tok) | 2.46x vs baseline; `mtp0` skipped |
| MC-MXFP4-Q8_0 `--spec 2` (default) | 5,327 / 14,848 (16.58 GiB) | 53.78 tok/s (128 tok), 67.10 tok/s (512 tok) | 3.28x vs baseline; 74.7% draft acceptance |
| MC-MXFP4-Q8_0 `--spec 4` | 5,327 / 14,848 (16.58 GiB) | 38.29 tok/s (128 tok) | 1.91 tok/win; RAM-bound by 3.9x distinct CPU experts |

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

- Vision encoder (`--vision` not wired).
- Tool-call grammar and parser.
- Running-state checkpoints and conversation cells (`running_state`, `save_cells`).
- Multi-slot batching and `basalt-bench --kld` quality gate against a release reference.
