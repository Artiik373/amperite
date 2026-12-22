# Ampere execution and validation

Amperite targets Ampere (sm_86) only. The paths below replace upstream's Hopper and Blackwell
instructions with what sm_86 has. Upstream measurements in [qwen38-flash-next.md](qwen38-flash-next.md) and the pages
beside it are not Amperite results.

## Targets

`include/basalt/cuda_target.hpp` accepts compute capability 8.6 only; `CMAKE_CUDA_ARCHITECTURES` takes `86`, anything
else is a configure error. `gpu "auto"` selects every visible sm_86 card; an explicit
card of another capability stops the start. No kernel uses FP8 or FP4 tensor instructions (NVFP4 runs as integer MMQ),
so no weight pack or KV format is excluded on 8.6 by design.

Hy4-flash runs on an RTX 3090 (the README's measurements). Still open on Ampere:

- Kernel parity tests of the ported cluster kernels (GDN window, `gdn_gating_proj`) against the CPU references.
- Decode-path PPL/KLD against the BF16 reference (`basalt-bench --kld`) for Hy4-flash and Qwen3.8-Flash-Next.
- Memcheck of the `cp.async` copy paths.
- Fast paths gated on SM count and their fallback on smaller cards.

Measurements in the table below that name a 450 W power limit were taken by upstream Adamant on an RTX 4090 (sm_89); they are not rerun on sm_86.

## Execution changes

| Operation | Amperite implementation | Numerical consequence requiring validation |
|---|---|---|
| MMQ prompt experts | Existing integer MMA tiles, without programmatic dependent launch; all configured formats retained | No arithmetic or tile-selection changes intended. Cross-device equality is not assumed. |
| NVFP4 prompt experts | Integer MMQ at all prompt sizes, not native FP4 tensor instructions | Activations use MMQ's q8_1 rounding instead of E2M1/UE4M3 rounding for long prompts. This changes numerics relative to upstream's native FP4 path. Weight bytes remain in the same format. |
| Dense tensor-core projections and QSA middle | Local async-copy staging and supported integer MMA instructions | Must compare scale application and reduction order to the reference and test token-width invariance. |
| Fused hyper-connection read | Cooperative async copies replace tensor-map transfers; hc8 storage and the unfused implementation remain | Copy/layout equivalence and unchanged arithmetic are design intentions, not measured bitwise identity. Selecting this read instead of the unfused read can change numerics. |
| Fused GDN recurrence and norm | Four column groups in one block, with local shared-memory exchange instead of distributed shared memory | Each rank's arithmetic and the order of norm partials are intended to match the reference. Requires output/state parity and synchronization validation. The separate recurrence/norm path remains. |
| Persistent GDN middle | Not part of the Ampere implementation; projections, recurrence, and norm execute as separate kernels | Path selection and reduction order can differ from the upstream persistent path. Evaluate quality rather than assuming identity. |
| Staged GPU expert rows | Cooperative async copies and block barriers replace bulk-copy completion barriers | Weight bytes and row-dot arithmetic are intended to remain unchanged. Validate stage reuse, tail work items, and peer execution. |
| Grouped expert launches | Ordered stream launches replace dependent launches | The existing fused SwiGLU/q8_1 arithmetic remains; validate ordering and exact output. |
| Scalar CPU quantizers and activation parity references | Host compilation disables multiply-add contraction | Q8_K rounds its product to fp32 before integer rounding, matching explicit-rounding SIMD and GPU kernels. This can change scalar quantization compared with a compiler-contracted build; validate exact ties and tiny activations. |
| Weight prefetch | Per-cache-line prefetch replaces bulk prefetch | No model arithmetic changes intended. Profile independently; no speed claim is made. |
| Native GR RMSNorm weight prefetch | Loads gamma values before the original input reduction for supported row widths, then uses them in the output pass; the input accumulation loop is unchanged | `native_gr_norm_parity` matches the previous kernel bitwise and compares against a double-precision CPU reference. Development A/B at 450 W: 2560 columns, baseline→prefetch 2.769→2.493 µs; 4096 columns, 2.615→2.683 µs. Results vary by width; no end-to-end speed claim. Technique follows NInfer Apache-2.0 commit `9954867a`; no source was copied. |
| Native MMQ expert gather and output map | One grouped gather handles each native expert group after waits on its staged slots; identity row destinations are derived from expert bounds instead of a per-run iota buffer | Weight bytes and MMQ arithmetic are unchanged. Grouped/per-expert parity passed; IQ4_XS focused memcheck and racecheck reported zero errors and hazards. A deployed-pack memcheck completed a 511-token prefill and reached verify capture, then timed out without a sanitizer summary; it is incomplete. |
| Shared expert gate/up MMVQ pair | One launch handles two same-format Q8_0 or Q6_K projections over the same Q8_1 inputs; each output uses the existing exact-layout MMVQ row and reduction code | CPU reference and focused GPU parity pass; final-binary deployed-pack greedy check passed 900 tokens across 3 requests. Pair eligibility is restricted to 2–8 columns, exact multi-column mode, and a shared stream; other calls keep the prior launches. One matched development A/B at 450 W used the deployed IQ4_XS pack, profile `c31d790a…`, 7,461 resident slots, CPU share 0.60, PCIe share 0.55, context 262144, int8 KV, spec 4, chunk 32768, seed 1: 4096-token prefill 2777.34→2775.68 ms; decode conversion 152.396→153.537 ms, struct 232.277→234.923 ms, prose 152.182→152.530 ms; struct verify window 17.197→17.003 ms and verify 14.096→13.905 ms (58.15→58.81 tokens/s). This is one development pair with mixed small changes; it does not establish a general speedup. Full-model memcheck is incomplete. BF16 quality comparison is pending because a usable BF16 reference run was unavailable. |

### 0.3.1 paths

- **Mixed gate/up layers** (`experts.layout` v7: UD-IQ1_S layer 18 is IQ2_S gate with IQ2_XXS up). Each half is decoded in its
  own format by the same row code; the decode glue and the persistent peer kernel have mixed builds, the MMQ prompt slot is
  padded to whole blocks of both types, and the CPU tier runs each half through its type's row kernel. Intended bitwise-equal
  to the uniform kernels; `mixed_gu_parity` passed bitwise on sm_89 in upstream Adamant.
- **Peer prompt share** (`prefill::PeerShare`). The second card computes its experts' prompt rows from staged group buffers
  with the same MMQ formats and the same q8_1 activations the main card writes, then returns the rows. Intended bitwise-equal
  to the main card's rows; upstream's `peer_share_parity` checks the gathered bytes. `peer_share_parity` and
  `peer_experts_parity` need two GPUs and skip on one; not measured on Ampere. The FP4 streamed-chunk fallback is not
  carried, so chunks at or above `stream_all_min()` stay on the primary.
- **Glue-path formats** (Q5_K/Q6_K gate/up rows, IQ4_XS gate/up rows, (IQ3_S|IQ4_XS)/Q8_0 pairs). Same row dots and
  accumulation order, fused launches only; `dec_moe_parity --kq` and `native_grouped_parity --glue` passed bitwise on sm_89 in upstream Adamant.
- **Batch K/V streaming** (`kv_stream`'s segment resolve, `--kv-resident` with `--batch`). Same rows through a segment
  cursor; `kv_stream_parity` passed on sm_89 in upstream Adamant.

On the deployed IQ4_XS pack, 64 greedy tokens (prose ids, int8 KV, expert cache 700, swaps 0, one RTX 4090 at 450 W, upstream Adamant) were
identical between the pre-merge build and this one.

## Upstream Basalt 0.6.2 merge

What the merge changes on sm_86. Numerics change on the paths marked so; none of them is measured on Ampere yet.

| Path | Change | Numerics |
|---|---|---|
| Flash-Next EXL3 experts | Upstream's EXL3 format and kernels replace the earlier local EXL3 format ([EXL3 packs](exl3.md)). A pack built with the earlier format is refused; convert it again with `convert.py --exl3`. | Changed: upstream's mul1 trellis decode and Hadamard order. |
| Hy4-flash Engram norm | The gate norm runs on the GPU (`engram_norm`) for E4M3 (type 43) and Q4_0 (type 2) rows, before the host computed it. `hy4flash_kernels_parity` compares both types with the host `engram_row`. | Changed: the GPU's fp32 reduction order. |
| ERNIE-5.5, GLM-5.3 expert tiles | `expert_tile.cuh` decodes E2M1 and E4M3 in software (exact, table and half conversions) in place of the sm_100 `cvt` pairs; kernels build for sm_80 and up. | Intended exact; the tile parity tests are not run on sm_86. |
| Bulk L2 prefetch (Inkling 2 glue, ERNIE-5.5) | One `prefetch.global.L2` per 128-byte line. | None. |
| Qwen4exp persistent GDN middle (`mid_chain`) | Not carried (sm_90 only); the separate kernels run. | None against the earlier build. |
| Inkling 2 window attention | Upstream's KV pool and `--kv nvfp4` are carried. The fused cluster window kernel is not: a window runs prepare, slices and merge. | `--kv nvfp4` is new; other formats unchanged. |
| Inkling 2 batched drafter head | Upstream's int8 MMA head step replaces the local per-slot loop and its CUDA graphs. | Drafts may differ; the target verifies every token. |
| Inkling 2 LoopCD and QSA indexer | Kept on upstream's memory plan: LoopCD's weak-coda buffers and the QSA state are counted in the plan. | Off by default; unchanged when off. |
| Qwen4exp DFlash 2 drafter | Upstream's drafter (`--drafter dflash2`, `dflash2_tap`) replaces the local copy. | Drafts may differ; the target verifies every token. |
| Qwen4exp 8-bit hyper-connection read (`hc8_gr`) | One CTA computes every stream's partials in turn in its own shared memory, in place of a cluster of one CTA per stream. | None against upstream: each stream's sums are the same operations in the same order. No parity run on sm_86 yet. |
| Qwen4exp verify L2 prefetch, `qsa_qproj_half` | One `prefetch.global.L2` per 128-byte line; `qsa_qproj_half` is not used (it needs `dense_tc`). | None. |
| Inkling 2 DFlash 2 drafter | Not carried: its products are FP4 block-scaled MMA. A pack with it is refused at load; DSpark packs run as before. | None. |
| Flash-Next peer prompt share | No 767-row cap for NVFP4 packs: every card reads NVFP4 through MMQ, so a peer takes up to 2,559 rows. | None (placement of rows only). |

## Upstream Basalt 0.7.1 merge

What the merge changes on sm_86. None of it is measured on Ampere yet.

| Path | Change | Numerics |
|---|---|---|
| Qwen4exp fused hyper-connection read (`hc_fused`) | The cp.async read stays; upstream's window tiling (up to 256 rows), its dependent-launch points and its combine of `c_parts` inside the read are ported. The int8-row and FP8 (`hc_fp8`) forms are not carried. | Changed: the sigmoid uses `expf`, and `c_parts` sums in the read's order. |
| Qwen4exp `dense_tc` | Upstream's split of a projection into row tiles, staged with cp.async; the wide int8-row kernels stay off. | Intended exact (same tiles, same sums); no parity run on sm_86. |
| Qwen4exp GDN prompt | Upstream's recurrence with the conv fused in, BF16 qkv and z rows. | Changed: BF16 activations into the recurrence. |
| Qwen4exp DFlash 2 head | Upstream's int8 head top-k is added beside the local Q8_0 screen; the pack's head form selects it. | Drafts may differ; the target verifies every token. |
| Qwen4exp `dense_i8` prompt products (`prefill::i8`) | A producer warp fills the same 128-byte-swizzled tiles with zero-filled `cp.async` and `mbarrier.test_wait`; TMA is gone. | None intended: the int8 MMA, its K order and the epilogue are unchanged; `i8_gemm_epilogue_test` matches a CPU reference bit for bit. |
| Qwen4exp `hc_fp8` read, decode and verify (`hc_fp8_mix`) | CUDA-core kernels (combine and norm; down and inject in 8 K chunks summed in order; up and mix) replace the TMA and FP8-MMA chain; a verify window is one read. The fused 8-bit read (`hc_fused`) is off for these packs. | Changed: FP32 activations in place of E4M3 codes; `hc_fp8_mix_parity` is within 2.5e-6 of a double CPU reference, and a token's bits do not depend on its window. |
| Qwen4exp `hc_fp8` prompt products | The E4M3 m16n8k32 product runs as two m16n8k16 f16 products on exactly converted codes (`e4m3_mma.cuh`), in the up-mix kernel and in a new 64x64 tile `fp8_a8_gemm_*`. | Changed sum order only (fp32 sums of exact products); `fp8_a8_gemm_test` is within 4e-6 of the sum of the products' magnitudes. |
| Routed-expert tile kernels (`moe_tile`, `expert_tma.cuh`; the zero-doorbell verify graph's MoE tail) | The producer/consumer pipeline runs on sm_86: `mbarrier.test_wait` replaces `try_wait`, and the async-proxy fences are gone (plain `cp.async` is in the generic proxy). Before, the kernel trapped on sm_86 and a fully resident decode crashed. Not selected by default: `Verifier::tile_type` keeps sm_86 decode on the grouped kernels, which are faster here (RTX A5000, Qwen4-35B-A3B NVFP4, GPU clock locked at 1400 MHz, conv/struct/prose: 160/313/138 tok/s on the tiles, 180/354/152 grouped). `AMPERITE_TILE=1` selects the tiles. | None intended: the MMA and the sum order are unchanged; `moe_ffn_parity` passes. |
| Qwen4exp staged expert share | Kept: upstream removed it. | None against the earlier build. |
| Prompt FP4 experts and dense rows | Not carried (FP4 block-scaled MMA). | None against the earlier build. |

## Upstream Basalt 0.7.3 merge

Upstream commit `0d61bea7`. Nothing here is measured on Ampere yet, and no GPU parity test has run on this merge.

| Path | Change | Numerics |
|---|---|---|
| Qwen4exp wide Q8_0 projections (`dense_sk_q8`) | New upstream; its sm_90 gate is lowered to sm_80 (int8 MMA and `cp.async` only). `dense_tc` launches it past eight tokens. | Intended exact (`dense_tc`'s sum order); `dense_tc_parity` covers it. |
| Expert tiles (`expert_tile.cuh`) | Upstream split gate/up and down into per-item functions; the kernels keep the sm_80 gate. | None intended. |
| NVFP4 experts on tiles, main and peer card | Upstream runs them on the tensor-core tiles in every tier, and on peer cards. Here both stay on the grouped kernels; `AMPERITE_TILE=1` selects the tiles. | None by default. With the switch, activations are f16 in place of q8_1. |
| Staged GPU expert rows | A window can hold more entries per expert: the shared-memory kernel runs a group in tiles, as upstream's does. | None: every entry's rows are its own dot products. |
| STQ-PAIR1 experts | New upstream format, carried in the EXL3 kernel twin and the grouped kernels. | New format; other formats unchanged. |
| NVFP4 K/V verify and batch attention | Upstream's tensor-core NVFP4 attention (`qsa_dec_attn`), converted with the fp4_cvt fallback. | Changed for `--kv nvfp4` only. |
| Hy4-flash Q8_0 dense projections and FP8 prompt attend | Upstream's `prefill::q8` products; the attend accumulates QK and PV in fp32. | Changed, as upstream. |
| `hc_fp8` stream-route combine | Not carried: it speeds up the TMA kernel, while `sm_86` runs the CUDA-core `hc_fp8_mix` twin (which already handles `a.c_parts` via `Mode::Parts`). | None. |
| `basalt-probe` | Removed upstream and here. | None. |

## Upstream Basalt 0.8.0 merge

Upstream commit `2e7b482a` (`basalt/main`). Nothing here is measured on Ampere yet, and no GPU parity test has run on this merge.

| Path | Change | Numerics |
|---|---|---|
| `i8_gemm.cu` | Ported again to `sm_86`: keeps `cp.async` loads and carries upstream's `route()`, 16-byte stores, scales in shared memory and bit-plane decode. | Intended exact; `i8_gemm_epilogue_test` not yet run on `sm_86`. |
| `hc_fused.cu` wide `hc8` | Upstream's wide-window `hc8` path (`T > 8` up to `kHcMaxWindow`) ported to `sm_86` (`Cfg` templates, `cp.async` router loads); `hc_fused_parity` wide tests added. | Intended bitwise identical to `T = 1` tiles; not yet run on `sm_86`. |
| `native_bf16.cu` | Upstream's new `pair_x2048` kernel not carried; twin keeps its own `sm_86` chunk/register kernels for that shape. | Unchanged; open A/B on GPU. |
| `hc_fp8_mix.cu`, `moe_fp4.cu` | Fork twins kept as-is; upstream's wide-window K-segment change in `hc_fp8_mix` does not affect the fork. | Unchanged. |
| Inkling 2 DSpark (`dspark.cpp`) | Batched drafting now keeps upstream's D2H copies of draft ids and confidences (fixes stale `take()` reads). | Drafts in batched mode now reflect the current step; target verifies every token. |
| Split twins and patches | `layer.cpp` twin replaced by patches in `layer_internal.hpp`, `layer_ops.cpp`, `layer_run.cpp`; `dflash2_load.cpp` patched for 2-bit screen budget and `tap_mean`; `iq_kernels` parts and converter twins (`convert.py`, `convert_sources.py`, `model_sections.py`, `checkpoint_draft.py`, `checkpoint_tensors.py`) reconciled. | None intended. |

## Upstream Basalt 0.10.0 merge

Upstream tag `v0.10.0` (`cad2bacd`). Out-of-scope targets (`deepseek41`, `qwen35`, `qwen35moe`, `gemma4`, `mid_chain`, `PEER_ADA`, `PEER_AMPERE`, and `hc_fp8_mix_ref_parity`) stay out.

| Path | Change | Numerics |
|---|---|---|
| `native_bf16.cu` | L2 weight prefetch before `pdl_wait()` in `bf16_f32_mmvf_kernel`; keeps `rb = 2` register-cached multi-token kernel. | None. |
| `row_norm.cu` | Added `layernorm_rows` (`block_total` + `layernorm_rows_kernel`). | Within `1.66e-7` of FP64; row-independent. |
| `shared_expert.cu` | `shared_tiles(n_tok)` routes 2–3 token windows to tiled INT8-row MMVQ kernels. | None intended. |
| `verify_kernels.cu`, `mtp/{forward,load}.cpp` | Removed duplicate `gather_rows`, added draft `cap` word in `mtp_chain_keep`, exposed `dec_draft_hcf()`, ported `MtpDrafter::{host_bytes,working_floor_bytes}` and in-place VMM batch-window page-table views (`view_stores_possible`/`in_place`/`pass_alloc`). | None intended. |
| `head_split.cpp`, `record_qsa.cpp` | Added `peer_head_compiled` guard; fused QSA selection branch (`bf16_gemv_fp32_mmvf_pair` + `qsa_dec_idx_post`) for non-batch windows. | None intended. |
| `dflash2.{hpp,cpp}` | Added `ring_set_bytes`, `ring_cells`, and CUDA graph capture for drafter layers; preserves BF16 head and 2-bit Q8_0 screen; runs `head_pick` directly when `temperature > 0`. | Drafts only; target verifies every token. |
| `iq_kernels.{cu,cuh}`, `iq_kernels_formats.cuh`, `mxfp4_{cpasync,expert_staged}.cuh` | Added `cp.async` staged MXFP4/native gate-up/down kernels, `native_expert_gateless`, `Relu2` (with `pdl_launch_dependents()`), `native_scales_supported`, and `cpu::kNvfp4Tail`. Upstream `src/kernels/cuda/iq_kernels{,_launch}` stay at `HEAD` because `dec_moe_prelude.cuh` includes them directly. | Bitwise equal to prior kernels on `iq_multi_parity`. |
| `moe_mxfp8.cu` | Added `relu2_act` / `relu2_cap` squared-ReLU MXFP8 plane epilogue and `w_mxfp4` (`E2M1 -> fp16` exact decode into `m16n8k16` MMA, double-buffered `cp.async`). | Default fp32-acc `moe_mxfp8_test` passes (`MXFP4` `max_rel 1.192e-7`; squared-ReLU `0` of `86,528` codes/scales differ). |
| `tools/convert/` twins | Ported `v0.10.0` `muse_glimmer` (`--drafter`, `--verify --checkpoint --drafter`) and `mistral5` dispatch, `vision_extra` `fix_types`, keyword-only `dim` in `PleNvfp4`/`PleFp8`, and shard tracking in `convert_sources.py`. | Conversion only. |
| Muse Glimmer 1.5 (`museglimmer`) | Added `sm_86` twins: `window_gemm_nvfp4.cu` (`TM=false`, pure `cp.async` + software `e2m1x8_bf16x2_scaled` + `m16n8k16`), `attn_prompt.cu` (double-buffered `cp.async` FlashAttention-2 for FP16/FP8/INT8/NVFP4 KV), and `prompt.cpp` (W4A16 BF16 Tensor Core dequant + `cublasGemmEx(CUBLAS_COMPUTE_32F)`). Guarded TMA asm in `window_gemm.cuh` at `__CUDA_ARCH__ >= 900`; fixed `split_forward.cpp` `a4_rows()` peer copy size (`n*E*2` BF16 below `sm_120`). | Prompt uses W4A16 instead of W4A4; end-to-end KLD not run (no local pack). |
| Mistral 5 Nano (`mistral5`) | Kept Amperite's own `sm_86` stack and WIP optimizations (upstream `src/models/mistral5/` uses `sm_90+` clusters/mbarrier/`mxf8f6f4`); added 4x batched `uint2` loads in `gather_kernel` (`glue.cu`). | Unchanged. |

Development checks on RTX 3090 (`sm_86`, 290.50 W, CUDA 13.5, Windows x64): `museglimmer_{adapter_test,attn_parity,glue_parity,kv_nvfp4_parity}`, `mistral5_{geometry_test,cpu_experts_test,kernels_parity}`, `moe_mxfp8_test` (default fp32 acc), `iq_multi_parity`, `bf16_gemv_parity`, `row_norm_parity`, `window_gemm_parity`, `narrow_bf16_parity`, and `shared_expert_parity` all passed. `moe_mxfp8_test` `mxfp4`: up `19.6 ms` (`26.2 TOP/s`), down `20.4 ms` (`25.3 TOP/s`) at `290.50 W`; opt-in `BASALT_MXFP8_F16_ACC=1` exceeds strict parity (`max_down_rel 4.70e-2`). `museglimmer_kv_nvfp4_parity` prompt NVFP4 vs double ref: max abs `0.000234–0.000293`, rms `7.2e-5–8.3e-5`. `row_norm_parity` `layernorm_rows`: worst `1.66e-7` of FP64; `layernorm_affine_rows`: `0 ULP`.

Muse Glimmer 1.5 `sm_86` kernel tuning (`narrow_bf16.cuh` `prmt` E2M1->BF16 LUT, `window_gemm_nvfp4.cu` `RS_W=64, MW_W=1, RS_WG=32, ST=2`, `window_gemm.cuh` `kPerSub=true` below `sm_90`, and `museglimmer/prompt.cpp` output-row `gate`/`up` tiling with `nvfp4_to_bf16_slice` + `swiglu_bf16_slice`; bitwise-preserving on `narrow_bf16_parity`, `window_gemm_parity`, `museglimmer_attn_parity`, and greedy tokens). On INT8 prefill (`amperite/sm86/models/museglimmer/`): `attn_prompt.cu` runs `C=8, kKeys=32, kStages=2, kMinBlks=2` for `F16` and generic `I8` below `512` rows, and `attn_prompt_i8_chunked_kernel` for `I8` chunks of at least `512` rows (16-warp global blocks from `pos0 + rows >= 4096`, 8-warp sliding-window blocks; register-prefetched codes decoded into double-buffered fp16 stages, one barrier per tile, FP16-accumulate QK flushed every `32` dimensions and PV every `128` tiles = `4096` keys; verified against CPU double `rel_rms 7.7e-5-8.9e-5`), keeps `C=7, kKeys=96, kStages=2` for `rows < 512`, and fuses per-row `amax` into `swiglu_i32_bf16_slice_amax` with 1-pass `quantize_bf16_with_amax` (`prompt.cpp` also overlaps `w.down` unpack behind `dq` and next-layer `w.qgkv` unpack behind `ffn_end + attn_input` on non-tap layers). On speculative decode (`T = 2..16`), `w4a8_nvfp4_sm86.cuh` uses `mma.m16n8k16.s8`, XOR-swizzled `xs`, folded `256x` UE4M3 scale, and Split-K (`NM=1`), auto-enabled for MuseGlimmer `T >= 2` (`BASALT_NVFP4_W4A8=0` forces BF16); solo `batch_draft.cpp` skips the unused `candidate_path` walk. RTX 3090 (`290.50 W`, `--kv int8`): `16,541`-tok `prefill.ids` prefill `11608 (FP16) -> 8082 (INT8) -> 7078 -> 6945–7056 ms` (`2,344–2,382 tok/s`); `--spec 16` (128 tok, background desktop/NVIDIA Broadcast load ~120 W idle): `struct` `65.34 -> 46.40 ms/win` (`188 tok/s` at `BASALT_NVFP4_W4A8=1` / `115 tok/s` default `T>=2`), `prose` `57.81 -> 49.25 ms/win` (`59.8 -> 68.3 tok/s`), `conv` `47.65 ms/win` (`76.7 tok/s`). KLD against BF16 is not yet measured.

## Qwen4exp packs kept as stored

`python amperite/sm86/tools/convert/convert.py --exl3 DIR --as-stored --out PACK` packs a BF16-cored EXL3 checkpoint
(`Qwen4-35B-A3B-RedShift-6bpw`) from its own files alone, every tensor in the form it stores it. The code is Amperite's
own (twins in `amperite/sm86/`, tests in `amperite/tests/`). The kernel tests below pass on sm_86; the pack's KLD
against BF16 is not measured yet.

| Stage | Format |
| --- | --- |
| Routed experts | EXL3 mul1 as stored: gate and up K 5, down K 5 (K 6 on layers 22, 23, 26, 31, 38 and 39) |
| Dense projections, router, hyper-connections, GDN, QSA, indexer, shared expert, PLE key/value | BF16 as stored |
| Hyper-connections in decode | int8 copy (`hc8`) of the BF16 matrices, as for every pack |
| Norms, GDN state tensors | F32: the BF16 values widened; norms with the "+1" folded in, GDN A as -exp(A_log) in double rounded to F32 |
| PLE conv taps | BF16 as stored |
| n-gram table (PLE) | FP8 E4M3 codes as stored, one scale (BF16, widened to F32) |
| Output head, token embedding | BF16 as stored |
| MTP drafter | BF16 as stored; experts' E4M3 codes as stored in F8_B128 blocks with their FP32 block scale |
| Vision tower | BF16 matrices as stored; biases, norms and embeddings widened to F32 |
| DFlash 2 drafter | None in the checkpoint; `convert.py --drafter DIR --into PACK` adds one (Q8_0 projections); the drafter reads the BF16 head |
| Draft vocabulary | None (the checkpoint has none) |
| KV cache | fp16 (default) or int8 |

The GPU paths these formats take:

| Path | Implementation | Numerics |
|---|---|---|
| BF16 projections, decode and verify (type 30) | Served from `gguf` as stored; `bf16_gemv_fp32_mmvf` reads the fp32 activation. The GDN window takes its unfused path so its gated norm stays fp32. Covers attention, GDN, QSA, shared expert, the drafter's projections and the head (whole or split). | No activation rounding (the quantized forms round the input to q8_1); fp32 sums. |
| BF16 head, DFlash 2 drafter | The drafter's candidate logits read a BF16 head with `bf16_gemv_fp32_mmvf_multi` on the fp32 normed rows. | No activation rounding; drafts only, every output is verified. |
| BF16 projections, prompt | `Gemm::bf16_x16` splits each fp16 activation row into BF16 high and low parts (their sum is the fp16 value exactly) and runs two BF16 GEMMs into one fp32 output. `prefill_bf16_x16_test` checks the split exhaustively and the real shapes against a double reference. | Exact operands; fp32 sums of two products. |
| BF16 PLE conv taps | The conv kernels read BF16 words when `conv1d_bf16` is set. `ple_win_parity` checks every conv kernel on BF16 words against F16 words of the same values, bitwise. | Exact values. |
| F8_E4M3 n-gram table (type 44) | Codes as stored, one FP32 scale (`per_layer_token_embd.scale`). `ple_f8_parity` (CPU) passes. | Exact decode. |
| F8_B128 drafter experts (type 47) | 128 E4M3 codes and one FP32 scale per block (the 128 x 128 block's scale on each of its rows); MXFP8's dot order times the scale. `f8b128_expert_parity` checks it against a CPU reference and bitwise against MXFP8 on power-of-two scales. | Exact weights; q8_1 activations as for the other expert formats. |

## Prompt memory and peer execution

Integer MMQ sizes intermediate buffers for all routed rows. Large NVFP4 prompt
chunks can therefore require substantially more scratch memory than the native
FP4 implementation; automatic fitting may select a smaller chunk. Validate actual
allocation sizes and long prompts rather than extrapolating from short fixtures.
Only routed-only prompt chunks are shared with the peer; chunks at or above
`stream_all_min()` stay on the primary. Both peer-exclusive streaming and ordinary
peer placement require separate coverage on a second card.

Prompt splitting retains its existing NVFP4 pack-eligibility check using weight
metadata, independently of the removed execution API. Its inherited cost model
and chunk thresholds have not been calibrated for integer MMQ on Ampere; neither
split correctness nor its performance benefit has been established.

## Upstream width-invariant prompt products

Upstream pins one cuBLAS Lt algorithm per dense prompt product shape so a token's bits do not depend on the chunk
width. On the RTX 3090 `prefill_width_test` finds rows that still differ between a 512-row run and narrower or wider
runs for the 6144 x 2560 and 640 x 2560 shapes, in FP16 and BF16 (14 of 40 batches differ, worst |diff| 4.6e-4); the
2560 x 6144 and 2560 x 2560 shapes match. Open: the cause per shape, and whether the Ampere heuristic
offers no algorithm valid at every width.

## Required evidence

The [contribution requirements](../../CONTRIBUTING.md) apply, in particular the
parity test every new or changed kernel needs. Existing kernel and prompt-path
parity tests must pass against the current reference kernels and independent CPU
references, including non-finite output rejection, model geometry, window widths,
and token positions.

Memory, race, initialization, and synchronization checks are required for changed
copy and synchronization paths. Resource and graph-capture behavior must be
verified on the target GPU, not inferred from a successful host test.

The completed port requires decode-path PPL/KLD and top-1 agreement against the
BF16 reference ([method](quality.md#the-bf16-reference)), plus prefill/long-context and
MTP on/off checks. Report the exact
model and fixture identities, pinned expert placement, reference provenance,
configuration, and enforced GPU power limit with results. Do not treat the
short quality fixture as coverage of every prompt path.

The gate is not complete. Kernel parity and memory, race, initialization and
synchronization checks passed on sm_89 in upstream Adamant; end-to-end quality results and performance
claims have not been established. The development measurements taken so far, with
their power limit and configuration, are in the [README](../../README.md#measured-on-ampere).

## Inkling 2 Mini

Upstream's Inkling 2 line, ported to sm_86:

| Operation | Amperite implementation | Numerical consequence |
|---|---|---|
| Decode window attention | Preparation, slices and merge as three kernels (no thread-block clusters) | None: upstream's fused kernel computes the same arithmetic in the same order; `inkling2_kernels_parity` checks every window bitwise |
| Decode attention kernels | Upstream's split, shared-KV MMA and INT8-cache kernels as they are; E4M3 codes through `cuda_fp8.h` (software conversion below compute capability 8.9) | None: the conversion is exact; the kernels replace Amperite's own window grouping and its tensor-core switch at 4,096 keys |
| Prompt Q8_0 projections (`prefill::q8`) | 64x64 swizzled `cp.async` tiles with zero fill and `mbarrier.test_wait` replace TMA; upstream's 128x128 TMA tile is left out | None intended: the int8 MMA and its K order are unchanged; `inkling2_prompt_parity` passes |
| Prompt NVFP4 experts | MMQ (q8_1 activations) instead of two FP4 terms on FP4 tensor cores | Changes prompt numerics; upstream measured MMQ at 0.00252 KLD against 0.00264 for its FP4 path (20 chunks) |
| Prompt MXFP8 experts | Each k32 block's E4M3 codes as f16 (exact) through two m16n8k16 f16 products, fp32 sums times the UE8M0 scales | Changes prompt numerics (the scales apply after each block's fp32 sum); `moe_mxfp8_test` passes against a double CPU reference |
| DSpark window products (`window_gemm`) | E4M3/E2M1 codes decoded in integer arithmetic, `mul.bf16x2` as `fma.bf16x2` with a -0 addend | None: the same bf16 bits; `narrow_bf16_parity` checks every input against the host values |
| L2 read-ahead | Per-line prefetch replaces bulk prefetch; the expert read-ahead spreads its lines over the warp | None |

DSpark's pick read the picked token from global memory after a barrier through a `__restrict__` pointer; on sm_86 the load
was not ordered after the barrier and the drafter's next input took another candidate's row. It is now a volatile read
(`inkling2_dspark_parity` "the pick's w1 row copied out").

Development checks, one RTX 3090 at its 294 W power limit, the `NVFP4-MX8` pack, the whole model on the card:

- `inkling2_kernels_parity`, `inkling2_dspark_parity`, `inkling2_prompt_parity`, `moe_mxfp8_test` and
  `narrow_bf16_parity`: 0 failures.
- Greedy decoding with drafting equals `--spec 1` on the prose and struct fixtures (200 tokens each).
- The 15,806-token `prefill.ids` prompt reads in 4.06 s (about 3,900 tokens/s); its answer is coherent.

After the Basalt 0.5.7 merge (INT8 caches, shared-KV MMA attention, peer and split modes, staging changes) none of the checks
above has run again: the merge was built and tested on no machine yet. They, the frozen hashes in `inkling2_kernels_parity`
and `inkling2_kv_int8_parity`, and LoopCD on the new decode path are open. In `inkling2_kernels_parity` the three frozen
FP16/FP8 attention hashes do not match on sm_86. All other checks pass, and so do the QSA indexer kernels
([QSA indexer](inkling2-options.md#qsa-indexer)).

Open: decode-path PPL/KLD against the BF16 reference (`basalt-bench --quality`; no Inkling 2 base is built locally), the
`NVFP4-DQ8` pack, experts in RAM, and two cards.

## Qwen4-35B-A3B

Amperite's own model on the `qwen4exp` path ([precision](qwen4-35b-a3b.md)). All `qwen4exp` decode, verify, draft, MoE tail
(`down_sub8`), hyper-connection/router (`hc_fused`), `q80p_vhead`, `dec_gdn_rec`, and QSA attention (`qsa_dec_attn` at 8 and 12
query heads per KV head, including `--batch` segments) kernels support this shape. Flash-Next's token ids are unchanged. Development
check, one RTX 3090 at 350 W: PPL 7.368, KLD 0.02204 (same top-1 93.96%) against llama.cpp on the same GGUF (20 chunks); there is no
BF16 base yet.

## Muse Glimmer 1.5 on Ampere

With the Q4_U prompt path below (`--kv int8`, RTX 3090 at 290.5 W, development runs): `basalt-bench -p 16384 --spec 0
-r 3` (16,546 tokens) reads 2,460 +- 21 tok/s and `-p 131072` (131,234 tokens) reads 1,541 tok/s; the earlier pre-Q4_U-
prompt binary in the same harness read 1,701 and 1,131 tok/s. Desktop GPU load made run-to-run clocks vary (earlier
quieter runs of the Q4_U path read 2,518 and 1,685 tok/s). The Q4_U MLP prompt path uses 4-bit per-256-block
activations on `mma.m16n8k64.s4.s4` with fused SwiGLU (`q4u_prompt_*`), a 128-row x 128-token block with double-buffered
`cp.async` activation staging, fused RMSNorm+quantization, and fused o dequantization+residual post-attention norm; this
removes the per-chunk Q4_U-to-INT8 unpack for gate/up/down while attention projections stay per-row INT8
(`cublasGemmEx`). I8 prompt attention for chunks of at least 512 rows runs the chunked kernel for both 13 global layers
from position 4096 on (16-warp blocks) and 39 sliding-window layers (8-warp blocks), prefetching raw I8 codes into
registers and decoding into double-buffered fp16 stages, with FP16-accumulate QK (flushed every 32 dimensions) and PV
(flushed every 128 tiles, 4096 keys). `q4u::to_i8_slice` still unpacks each Q4_U matrix for the attention projections,
its 6656x19968 microbench 306.7-311.7 us.

Decode window time grows slowly with context: over `struct`'s 6,162 tokens, verify rose from about 25.5 to 29.3 ms and
commit stayed about 4.5 ms, while throughput tracked accepted drafts per window: `--spec 16 --seed 1` gave conv 137
tok/s (22.4% accepted, 14.75 draft len), struct 484 tok/s (98.5%, 14.90) and prose 95 tok/s (13.1%, 14.89). A slow stretch
during long thinking is low draft acceptance at roughly 30 ms a window, not attention time growing; speed recovers when
draft acceptance returns. Swapping `attn_mma`'s grid order keeps a chunk's cache tiles for the rows of the window together
in L2.

## Overlay optimizations (`amperite/sm86/`)

Additions kept entirely inside `amperite/` (twins in `amperite/sm86/`, tests in `amperite/tests/`) so upstream Basalt files stay untouched:

| Area | Overlay | Numerics & parity |
| --- | --- | --- |
| Tokenizer segment LRU | `amperite/sm86/program/tokenizer/bpe.cpp` caches whole plain segments (`>=64` B) between special tokens / cuts | Bitwise identical; `tokenizer_seg_lru_test` and `tokenizer_test` pass |
| Shadow-view & BurstEdit suffix drafter | `amperite/sm86/spec/suffix_drafter.cpp` adds JSON-escaped/diff shadow views and predicted-output AIMD cursor | Target verifies every draft; `suffix_shadow_burst_test` passes |
| In-graph MoE verify mask & MTP override | `amperite/sm86/kernels/cuda/verify_moe_mask.cu` masks low-confidence draft rows' expert IDs; `BASALT_MTP_OVERRIDE` in `mtp/load.cpp` | Active rows unchanged; `verify_moe_mask_parity` passes on sm_86 |
| `sm_86` prefill & decode kernels | `qsa_mid.cu` (enables `qsa_qproj_half` on `sm_86`, >=64 SMs), `native_bf16.cu` (`__ldg` + `PPT=5,6` reg-cached `2560`/`3072` paths), `hc_fp8_mix.cu` (128-bit `uint4` `__ldg` loads), `ms_experts.cu` (`NE=4` entry batching), `i8_gemm.cu` & `q8_gemm.cu` (2-producer-warp `cp.async.cg`), `exl3_kernels.cu` (1-block-ahead L1 tile prefetch + `__ldg`), `row_norm.cu` (128-bit `float4` `__ldg` aligned weight/input loads), `moe_mxfp8.cu` (`BASALT_MXFP8_F16_ACC=1` opt-in f16 MMA + k32 fp32 fold), plus standalone `sage_attn_sm86.cu`, `gdn_transposed_sm86.cu`, `small_m_bf16_gemv_sm86.cu`, `had128_reg_sm86.cu` | `qsa_mid_parity` bitwise OK; `bf16_gemv_parity` 0 failures; `hc_fp8_mix_parity` 0 mismatches (`max 1.12e-6`); `ms_gpu_parity` all ok; `i8_gemm_epilogue_test` 0 differ; `exl3_gpu_parity` & `row_norm_parity` pass; `inkling2_prompt_parity` `q8::gemm` checks pass; default `moe_mxfp8_test` passes (`max_down_rel 6.7e-6`); `sm86_kernels_parity` passes |
| Qwen4-35B-A3B Q4_U experts (`sm_86`) | `amperite/sm86/kernels/cuda/q4u_experts_sm86.cu` + `q4u_experts.hpp` (type 50, 133 B/256 affine uniform INT4, `mma.m16n8k64.s4.{s4\|u4}` with 12-bit 3-plane activations): grouped decode, batched direct prompt path (up to 64 experts on FP16 rows, gate/up+SwiGLU+down), CPU scalar rows; converter `qwen4_q4u.py`, `--experts-q4u` / `--drafter-q4u`; DFlash2 loader accepts `Q4_U`; one GPU only (peer/split refused) | `q4u_expert_parity` passes at 2048x512 (`rms_rel` 0.000867 grouped, 0.000762 prompt, 0.000209 dequant); microbench grouped 34.7 us/window (377 GB/s), prompt 48.9 us/8-expert batch (535 GB/s). RTX 3090 (290 W, `--kv int8`, all experts resident): `pp16384` 3,302 tok/s (NVFP4 pack 2,411); `--drafter dflash2 --spec 16` prose 187 tok/s (56.0%, 2.26 draft len) vs NVFP4 168 tok/s (54.5%, 2.00); default DMTP conv/struct/prose 217/418/197 tok/s (60.1/91.9/55.7%). Full KLD against BF16 not yet measured |
| Offload & host memory | `wc_handoff.cu` (write-combined mapped host + `cuStreamWaitValue32`), `miss_burst_budget.hpp` (`BASALT_MISS_BURST_SWAPS=1` in `tiers.cpp`), `uva_embedding.cu`, `mapped_file.cpp` (`PrefetchVirtualMemory`), `page_cache_prewarm.hpp` | Bitwise identical; `offload_overlays_test` passes on sm_86 |
| NVFP4 `window_gemm` (`sm_86`) | `src/kernels/cuda/window_gemm.cuh` decodes E2M1 -> FP16 scaled by exact `E4M3 * 2^-8` into `mma.m16n8k16.f32.f16.f16.f32`, rescaling by `256.0f` in FP32, with `xchg` sized to `RS * (NT * 8 * CS)` and `cp.async`-staged activation rows for NVFP4 `CS=1, NT<=2`. `w4a8_nvfp4_sm86.cuh` (`m16n8k16.s8` with XOR-swizzled `xs`, Split-K at `NM=1`, PTX `prmt` sign-mask, `CH=256, ST=2`; auto-enabled for Muse Glimmer `T>=2`, `BASALT_NVFP4_W4A8=0|1` overrides) | Default `f16` path preserves `f32` accumulation; `window_gemm_parity` passes (`8.94e-7` gate, `9.21e-7` down, `4.08e-7` SwiGLU, `2.33e-8` drafter gate, bitwise `T=1..131`). RTX 3090 (`290.50 W` w/ ~120 W desktop load, `--kv int8`, `--spec 16`): `struct` `65.34 -> 46.40 ms/win` (`188.2 tok/s` at `W4A8=1`), `prose` `57.81 -> 47.11 ms/win` (`71.5 tok/s`), `conv` `47.65 ms/win` (`76.7 tok/s`) |
| Muse Glimmer `Q4_U` & DFlash2 graphs (`sm_86`) | `amperite/sm86/kernels/cuda/q4u_sm86.cu` (`Format::Q4U`, type 50, 133 B/256 uniform INT4 via `museglimmer_q4u_pack.py` from Meta's uniform `Q4_K` GGUF, unpermuting GGUF interleaved Q/K RoPE rows) runs 12-bit 3-plane activations (`u4_quantize_bf16<3>`) on `mma.m16n8k64.s4.{s4\|u4}`, plus `q4u::embed_rows` and `q4u::to_i8_slice` (one block per row, packed words staged once in shared memory) for INT8 prefill; `attn_mma.cu` launches chunks last so one chunk's rows share cache tiles in L2; `drafter.cpp`/`batch_draft.cpp` capture solo `draft_blocks` and `draft_commit` CUDA graphs | Changes decode/verify numerics to 12-bit 3-plane activations + exact uniform `Q4_K` weights. `q4u_parity` passes (`rms_rel <= 5.3e-4` Store/Add `T=1..64`, `<= 1.9e-3` AddBf16/SwiGLU, `0.0` `embed_rows`, `5.25e-3` `to_i8_slice`; GEMM microbench up to `774 GB/s`; `to_i8_slice` 6656x19968 `480.6 -> 306.7-311.7 us`); `museglimmer_batch_draft_test` picks & solo trees pass (4-vs-2 slot confidences differ by ~`1e-3` because `nw` varies with `T`). RTX 3090 (`290.50 W` w/ ~120 W desktop load, `--kv int8`, `15.12 GiB` weights+drafter, 128 tok): `struct` `49.3 / 224.2 / 300.5 tok/s` (`--spec 0/8/16`; `10.62 tok/win`, `4.73+28.00 ms`), `prose` `46.9 / 108.6 / 117.9 tok/s` (`3.66 tok/win`, `4.92+26.08 ms`), `conv` `46.5 / 146.8 / 143.0 tok/s` |
| Muse Glimmer prompt (`sm_86`) | `amperite/sm86/models/museglimmer/prompt.cpp` defaults single-card prefill (and `PromptPath::product` drafter taps/commits) to per-row INT8 `cublasGemmEx` (`CUDA_R_8I -> CUDA_R_32I`, `CUBLAS_COMPUTE_32I`) with single-read `rms_norm_i8_smem`, fast 128-thread `nvfp4_to_i8_slice` and Q4_U `q4u::to_i8_slice`, 2D-grid `i32_to_f32_scaled`, `int4` `swiglu_i32_bf16_slice`, `beside_` unpack overlap for `w.o`; Q4_U packs run the MLP as 4-bit per-256-block activations on `mma.m16n8k64.s4.s4` with a `128`-row x `128`-token block, double-buffered `cp.async` activation staging, fused SwiGLU, fused `q4u_prompt_rms_quant_norm`, and fused o `i32_to_f32_scaled_add_norm` (`attn_prompt.cu`); register-prefetched `I8` prompt attention with double-buffered fp16 stages (`kKeys=96` below 512 rows, 16-warp global / 8-warp window chunked kernels above); `BASALT_MG_PREFILL_F16=1` selects `CUBLAS_COMPUTE_16F` | Changes prompt numerics (per-row INT8 projections/activations; Q4_U MLP additionally 4-bit per 256-block activations; chunked attention FP16-accumulate QK/PV). `museglimmer_q4u_prompt_parity` passes vs CPU double (bf16 gemm rel `4.06e-8`, normed `8.52e-8`, SwiGLU `1.68e-3`; fused RMSNorm+quant bits equal); `museglimmer_attn_parity` passes including chunked global/window ranges and ring wraps (`rel_rms 7.7e-5-8.9e-5`); `KvType::I8` verified vs CPU double (`rel_rms <= 5.30e-4`). RTX 3090 (`290.50 W`, `--kv int8`, dev A/B with desktop GPU load): `-p 16384` 2,460 +- 21 tok/s (pre-Q4_U-prompt binary 1,701 tok/s), `-p 131072` 1,541 tok/s (pre 1,131 tok/s); BF16 KLD for the Q4_U prompt path not yet measured |
| Mistral 5 (`sm_86`) | `amperite/sm86/models/mistral5/kernels/`: `gdp.cu` (16-lane Gram-decoupled `gdp_recur` for `T>8` and `T<=8`), `experts.cu` (bank-free `kQsStride=80`, `kRing=2`, `kWarps=4` down, `tanh.approx.f32` in `grouped_mma_kernel`, FP32-accum `mx4_gemv_narrow_kernel` for `T<=2`), `attention.cu` (double-BF16 `P*V` on `mma_bf16`, branchless `__vabs4` `i8->bf16`, `kSplits=16`), `indexer.cu` (multi-token `kBT=8/4/2` logits tiling) | Bitwise window invariance preserved across all four kernels (`gdp`, `experts` `T=1` vs `T=6` `max_rel 4.35e-3`, `sparse_mqa` `max_rel 6.71e-3`, `sparse_mqa_int8` `max_rel 7.63e-3` and `rms_rel 2.67e-2` vs BF16 cache, `indexer` `max_rel 8.68e-6`); `mistral5_kernels_parity`, `mistral5_geometry_test`, `mistral5_cpu_experts_test` pass; `nvcc --Werror all-warnings` clean. RTX 3090 (`290.50 W`, `--kv int8`, `Mistral5-Nano-NemoChonk`): 14,851-tok `prefill.ids` `--spec 0` `7,041 ms` (warm chunk 2: `2,427.9 tok/s`, `att_index` `250.9->122.3 ms`, `att_mqa` `232.7->175.1 ms`, `gdp_recur` `507.2->398.0 ms`, `moe_dma` `968.8 ms` at `28.4 GB/s` PCIe ceiling); 64-tok decode `70.9 tok/s` (`--spec 0`) / `75.9 tok/s` (`--spec 4`, `vram_exp` `5.57->3.72 ms`) |
