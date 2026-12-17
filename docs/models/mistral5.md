# Mistral 5 Nano

NemoChonk-Nano-95B-A7B-Preview: 95B parameters, 7B active, 72 sublayers (32 gated delta product, 8 sparse attention with a
DSA indexer, 28 latent MoE with 512 MXFP4 experts, 4 dense), a three-stream wide residual and an MTP drafter. Amperite runs it
on sm_86 with the experts in pinned host memory and as many as fit in VRAM slots.

The design, the pack layout, the kernels and the open checks are in [amperite/docs/mistral5](../../amperite/docs/mistral5/README.md);
the precision notes are in [precision/mistral5.md](../precision/mistral5.md).

```powershell
python amperite/sm86/tools/convert/mistral5_pack.py --src <release dir> --out mistral5-nano.basalt
```
