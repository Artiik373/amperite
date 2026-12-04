# Precision

**Amperite:** the port's paths on Ampere (sm_86) and their validation state are in
[Ampere execution and validation](ampere.md).
The optional [DFlash2 drafter](dflash2.md) has its own precision and validation record.

Amperite's own measurements are in the [README](../../README.md#measured-on-ampere). The pages below describe upstream
Basalt on Blackwell; their setup and numbers are not Amperite results.

Each model has one page for what it computes in and what each rounding costs. The method is shared.

- [Qwen3.8-Flash-Next](qwen38-flash-next.md): stages, prefill, the measured costs, drafting and the lossy flags.
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) (Amperite): the pack's roundings, the kernels at its shape, KLD against llama.cpp.
- [How quality is measured](quality.md): the gate, the BF16 reference, greedy identity and reproduction commands.
