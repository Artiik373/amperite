# Mistral 5 Nano precision

Status: kernels, pack converter and engine are written, nothing has run. No number on this page is measured. Design:
[amperite/docs/mistral5](../../amperite/docs/mistral5/README.md).

## Weights

| Tensor | Stored | Engine reads |
|---|---|---|
| routed experts | MXFP4 (E2M1, E8M0 per 32) | as stored, no repack |
| attention, dense FFN, shared experts, `mtp_linear`, indexer `wq_b` | BF16 plus F32 `qscale_weight [out, in/32]` | BF16, scale not applied |
| everything else (embedding, head, norms, router, GDP projections, vision) | BF16 / F32 | as stored |

The release's reference fake-quantises the "FP8" projections to MXFP8 weights and quantises their activations to MXFP8 on
the fly. The engine does neither. If the BF16 values are exactly E4M3 times UE8M0 the weight side is lossless; the
activation side is not reproduced: the engine keeps activations in fp32, which is at least as accurate. See
[status](../../amperite/docs/mistral5/status.md), decisions 1 and 2.

## Activations and accumulation

- Activations are fp32 on the device; bf16 rounding is applied at the points the reference rounds (wide-residual write
  and read, expert product, clamped value, square, weighted down product).
- GDP state is fp32 `[24][64][128]`; the recurrence sums in fp32, the CPU reference in double.
- Indexer: q and k are quantised to E4M3 with a power-of-two scale, as the reference does; the logit sum is fp32.
- Router: sigmoid score, bias in score space, weights sum-normalised times 3.16.
- Logits are fp32.

## Forward

Projections up to 8 rows run `bf16_gemv_fp32_mmvf_multi` (fp32 accumulation, activations already bf16-valued), larger ones the
tensor-core `bf16_linear`; their outputs are rounded to bf16 as the reference's are. Decode windows and prompt chunks therefore
use different summation orders for the same projection. The drafter (MTP) only proposes tokens; the main model verifies each one.

## Order of reduction

Kernel sums differ from the double references in order; parity tolerances are set per kernel in `kernels_parity.cpp`.
Window invariance (one pass of T tokens equals narrower passes) is checked bit for bit for GDP, attention and experts.
The expert kernel decodes each E2M1 code exactly (a half with the value scaled by 2^-14, which the block scale takes back) and sums
each 32-weight unit in fp32 before its scale: the order differs from a per-8 sum, so results move in the last fp32 bits.

## Packs from a GGUF

`amperite/sm86/tools/convert/mistral5_gguf_pack.py` builds a pack from a K-quant GGUF ([gguf-pack](../../amperite/docs/mistral5/gguf-pack.md)).
Its dense weights are the GGUF's dequantised values rounded to BF16; its experts are the dequantised Q3_K and Q4_K values requantised to
MXFP4 (relative RMSE about 0.07 over the dequantised values); the wide-residual logits and `A_log` are recovered from llama.cpp's
transformed values (error 1e-7, retention 1e-4). Such a pack has no MTP head. Its quality gate is against the GGUF's own build or the
release run through its own code, not against the release's tensors.

## Quality gate

Not run. It needs a BF16 reference of this model (the release is MXFP4 for experts, so the reference is the release run
through its own code, not a true BF16 base). The plan is `basalt-bench --kld` against that run, then the conversation suite.
