# Mistral 5 Nano: status

## Done (written, never built or run)

- Design: [README](README.md), [kernels](kernels.md), [pack](pack.md).
- Kernels, CPU references, block plan, parity and geometry tests, CMake (`amperite/mistral5.cmake`, included from `tests.cmake`).
- Pack converter `amperite/sm86/tools/convert/mistral5_pack.py`.
- Precision page `docs/precision/mistral5.md`.

## Not done

- Model adapter, session and forward orchestration; expert tier and cache wiring; KV, indexer and GDP state pools.
- MTP block run, vision encoder, tekken tokenizer use in the server, the `[THINK]` and tool-call dialect.
- Registration: `cmake/models.cmake`, `src/models/registry_table.cpp`, `docs/models/models.json`, `data/flags.toml`.
  Each is a small `patch` entry in `overrides.toml`; they come with the adapter.
- Chunked GDP for long prompts (now one block a head, sequential), tiled expert GEMM for prefill (now re-reads per group).

## Open questions (need the user)

1. Are the BF16 projection weights exactly E4M3 times UE8M0 under `qscale_weight`? If not, the engine and the reference differ.
2. The reference quantises activations to MXFP8 on those linears. The engine drops it. Keep that, or add an activation fake-quant?
3. MoE activation rounding: the kernel rounds mid-way (the reference's fallback path); the dense FFN rounds at the end. The
   fast path of the real release is unknown. Decide by KLD.
4. Nibble order of the MXFP4 experts is assumed low nibble first. The first parity run on real bytes must confirm it.
5. The converter keeps every tensor as stored (no deviation). Confirm that the vision and MTP sections should ship in the first pack.

## Commands for later (GPU and CPU; none was run)

```powershell
cmake --preset amperite
cmake --build --preset amperite --target mistral5_geometry_test mistral5_kernels_parity
ctest --preset amperite -R mistral5 -j
```

Microbench lines: run `mistral5_kernels_parity` and read the `bench` lines. Pack check without writing:

```powershell
python amperite/sm86/tools/convert/mistral5_pack.py --src <release dir> --out <name>.basalt --dry-run
```

Ask before any of these: they use the GPU and the CPU.
