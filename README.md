# Amperite

**[Basalt](https://github.com/jesdga95/basalt), built for NVIDIA Ampere (sm_86).**

Amperite runs large mixture-of-experts models on one RTX 30-series or RTX A-series card (compute capability 8.6). It is
Basalt's engine, server and web UI with the kernels that need Hopper or Blackwell instructions ported to what Ampere has.
The hot experts stay in VRAM, the rest live in page-locked system RAM or on a second GPU, and the server speaks the
OpenAI and Anthropic APIs.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900)
![sm_86](https://img.shields.io/badge/GPU-Ampere%20sm__86-76b900)

> **Status: early development.** Expect breakage. The numbers below are development runs on one card. What is still
> unvalidated on Ampere is listed in [Ampere execution and validation](docs/precision/ampere.md).

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#models">Models</a> ·
  <a href="#measured-on-ampere">Benchmarks</a> ·
  <a href="#how-amperite-relates-to-basalt">Relation to Basalt</a> ·
  <a href="#keeping-up-with-basalt">Upstream sync</a>
</p>

<p align="center"><img src="docs/img/frontend.gif" alt="The web UI while a reply streams" width="720"></p>

<p align="center">
  <a href="https://github.com/sponsors/artiik373"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://www.paypal.com/donate/?hosted_button_id=6JDA4WJHY9Y58"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Requirements

- An NVIDIA Ampere GPU with compute capability 8.6 (RTX 3060 to 3090 Ti, RTX A2000 to A6000). Other cards are refused
  at start.
- Linux x86-64 with AVX2 (AVX-512 is used when present), or Windows 10 1903+ x64 ([platforms](docs/platforms.md)).
- CUDA 13, CMake 3.25 or newer, Ninja, GCC 13 or newer on Linux, and Python 3.12 or newer.
- Enough system RAM for the experts that do not fit in VRAM.

There are no prebuilt archives: build from source.

## Quick start

```sh
git clone https://github.com/Artiik373/amperite && cd amperite
cmake --preset amperite                 # sm_86, Release, Ninja, Amperite's model set, into build/
cmake --build --preset amperite         # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

On Windows, run the two `cmake` lines from an x64 VS 2022 prompt ([building on Windows](docs/platforms.md#building-on-windows)).
To build fewer models, configure by hand with a shorter list, for example
`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="qwen4exp;inkling2"`
([building](docs/building.md#building-only-some-models)). `CMAKE_CUDA_ARCHITECTURES` accepts only `86`.

Put your settings in `basalt_config.json`. The `models` list names the packs, and each entry's own `gpu` and `kv` win over
the top-level `engine` block ([models and the router](docs/configuration/models.md)):

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt", "gpu": "0", "kv": "int8" }],
  "engine": { "expert-cache": "auto", "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md). With two cards, `"gpu": "0,1", "gpu-mode": "peer"` puts experts
on the second one ([GPUs](docs/configuration/gpus.md)).

The binaries, the config file and the `.basalt` pack format keep Basalt's names on purpose: Amperite reads the same packs
Basalt publishes, so every existing model file works unchanged.

## Models

The `amperite` preset builds these architectures:

| Model | Id | Drafter | Pack | Guide |
| --- | --- | --- | --- | --- |
| Qwen3.8-Flash-Next | `qwen4exp` | MTP | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [guide](docs/models/qwen38-flash-next.md) |
| Qwen4-35B-A3B | `qwen4exp` | MTP, DFlash 2 | converted locally ([pack](docs/models/qwen4-35b-a3b.md#pack)) | [guide](docs/models/qwen4-35b-a3b.md) |
| Hy4-flash | `hy4flash`, `hy4` | DFly2 | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([pack](docs/models/hy4-flash.md#pack)) | [guide](docs/models/hy4-flash.md) |
| Inkling 2 Mini | `inkling2` | DSpark | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [guide](docs/models/inkling2.md) |
| ERNIE-5.5-Flash | `ernie55` | DSpark | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [guide](docs/models/ernie55.md) |
| GLM-5.3-Flash | `glm5next` | next-n, off by default | converted from Unsloth's GGUFs ([pack](docs/models/glm-5-3-flash.md#pack)) | [guide](docs/models/glm-5-3-flash.md) |
| GigaChat4-37B-A4B | `gigachat4` | MTP | converter in the tree, does not run yet | [status](docs/models/gigachat4.md) |

ERNIE-5.5-Flash and GLM-5.3-Flash are compiled for sm_86 but not yet measured on Ampere. Basalt's DeepSeek-V4.1-Flash,
Qwen3.8-27B, Qwen3.6-35B-A3B and Gemma 4 sources are in the tree, unchanged, but are not part of the Amperite build.

Context limits, flags, KV formats, multi-GPU modes and video support per model: [models](docs/models/index.md).

## Measured on Ampere

One RTX 3090 (24 GB), `basalt-bench` fixtures, expert cache auto, the remaining experts in page-locked RAM.

| Pack | Power | Prefill 16k | Decode conv | struct | prose |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hy4-flash AD-IQ2_S-IQ2_XXS, DFly2 drafter on | 304 W | 1,377 t/s | 50 tok/s | 81 tok/s | 46 tok/s |
| Qwen4-35B-A3B NVFP4, MTP on, int8 KV | 350 W | 4,593 t/s | 206 tok/s | 272 tok/s | 205 tok/s |
| Qwen4-35B-A3B NVFP4, DFlash 2 (`--drafter dflash2`), int8 KV | 350 W | 4,281 t/s | 140 tok/s | 144 tok/s | 120 tok/s |
| Qwen3.8-Flash-Next UD-IQ3_XXS, MTP on, int8 KV | 350 W | 1,178 t/s | 54 tok/s | 148 tok/s | 87 tok/s |
| Inkling 2 Mini NVFP4-MX8, DSpark on | 350 W | 4,282 t/s | 135 tok/s | 289 tok/s | 115 tok/s |

Draft acceptance (conv, struct, prose): Hy4-flash 70%, 99.9%, 58%; Qwen4-35B-A3B 69%, 79%, 68% (MTP) and 64%, 58%, 58%
(DFlash 2); Flash-Next IQ3_XXS 72%, 94%, 64%; Inkling 2 Mini 58%, 79%, 49%. The spread between columns is how well the
drafter predicts each kind of text, not engine speed.

Measurements in Basalt's own docs (the model and precision pages) are Blackwell runs, not Amperite results.

## How Amperite relates to Basalt

Amperite is a fork of [jesdga95/basalt](https://github.com/jesdga95/basalt), which targets Blackwell (sm_120). The goal is
to stay a thin layer on top of it: Basalt's files stay as upstream has them wherever possible, and what Amperite needs
lives in its own folder, [`amperite/`](amperite/README.md), so that upstream changes merge cleanly.

**What changes for sm_86.** Thread-block clusters, tensor maps (TMA), programmatic dependent launch and native FP8/FP4
tensor-core MMA do not exist on Ampere. Kernels that use them have sm_86 versions: TMA copies become `cp.async`, NVFP4
experts run through the integer MMQ path, and MXFP8 products are emulated on fp16 MMA. NVFP4 numerics therefore differ
from a Blackwell run; IQ and K-quant formats use the same kernels as upstream. Every change and its validation status:
[Ampere execution and validation](docs/precision/ampere.md).

**What Amperite adds.** A second Hy4-flash engine (`hy4`) for packs built from a GGUF, with the DFly2 drafter;
GigaChat4 (in progress); LoopCD contrastive decoding for Inkling 2 (`--loopcd`, off by default,
[details](docs/precision/inkling2-options.md#loopcd)); and EXL3 and MS (Mad Shift) trellis weights, with the MS converter in
`tools/convert/` ([MS trellis](docs/ms-trellis-qwen4exp.md), [MS pack precision](docs/precision/ms-pack.md)).

### The `amperite/` overlay

| Path | What it does |
| --- | --- |
| `overlay.cmake`, `twins.cmake` | The build hook. The root `CMakeLists.txt` includes `overlay.cmake` (one line); at the end of configure it swaps each Basalt source listed in `twins.cmake` for its sm_86 twin. A twin for a model that is not built is skipped. |
| `sm86/` | The twins, mirroring Basalt's paths (`sm86/prefill/q8_gemm.cu` replaces `src/prefill/q8_gemm.cu`). Basalt's original stays in `src/`, untouched and not compiled. |
| `overrides.toml` | Every Basalt file Amperite changes or replaces, with its kind (`patch`, `twin`, `twin-candidate`) and the Basalt commit it was last reconciled with. |
| `drift.py` | Lists the files in `overrides.toml` whose upstream copy changed since that commit; `--diff` shows what to port, `--bump` records the new commit. |
| `sync.sh` | Merges Basalt's `main` into a `sync/upstream` branch and writes a report with the drift list. |
| `setup.sh` | One-time setup per clone: the `upstream` remote, the `merge=ours` driver that keeps this README on upstream merges, and `rerere`. |

The root `CMakePresets.json` adds the `amperite` preset. `cmake/target_arch.cmake` and
`include/basalt/cuda_target.hpp` pin the build and the device check to 8.6.

A few Basalt files still carry small in-place patches (gates and `#else` fallbacks, kind `patch`), and some rewritten
kernels still sit in Basalt's files waiting to move into `sm86/` (kind `twin-candidate`). `overrides.toml` lists all of
them.

Rules for new changes: don't edit or delete a Basalt file unless the change is a small gate or fallback; put a rewritten
kernel in `amperite/sm86/` with a `twins.cmake` entry; keep models and kernels that exist only in Amperite in their own
directories.

## Keeping up with Basalt

The sync never runs on its own. Start it from the Actions tab (**upstream sync**, Run workflow), or run it locally:

- **Clean merge:** the workflow pushes `sync/upstream` and opens or updates a pull request titled "Merge upstream Basalt",
  with the drift report in its description.
- **Conflicts:** no branch is pushed; it opens or updates an issue titled "Upstream sync has conflicts" listing the
  files, and the report is also in the run summary.

CI does not run on pull requests opened with the default workflow token. Add a repository secret `SYNC_TOKEN` (a personal
access token with contents and pull-requests write) and the workflow uses it, so the sync PR is built and tested
before you merge it.

By hand:

```sh
amperite/setup.sh                   # once per clone
git merge upstream/main             # resolve conflicts
python3 amperite/drift.py --diff    # Amperite's files that Basalt also changed: port what matters
python3 amperite/drift.py --bump    # then record the new upstream commit
```

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [GPUs](docs/configuration/gpus.md), [adaptive tier](docs/configuration/adaptive.md), [sampling](docs/configuration/sampling.md),
  [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality.md), [Ampere port](docs/precision/ampere.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md),
  [overlay](amperite/README.md), [contributing](CONTRIBUTING.md).

## Credits

- [Basalt](https://github.com/jesdga95/basalt) by jesdga95 and contributors (MIT): the engine, server and web UI Amperite
  builds on. Amperite started from [Adamant](https://github.com/nixcat-dev/adamant) (sm_89), a Basalt fork, and now
  tracks Basalt directly.
- [Strata](https://github.com/Niko1221/Strata) (MIT), the project Basalt forks; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); [Infernix](https://github.com/Wallawalla47/Infernix) and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0),
  whose kernels are adapted; [stb_image](https://github.com/nothings/stb) and [FFmpeg](https://ffmpeg.org) declarations.
  Licences and what each covers: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- Models are under the licences on their cards: [Qwen](https://huggingface.co/Qwen), [Tencent](https://huggingface.co/tencent)
  (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), Z.ai
  (GLM-5.3-Flash) and Sber (GigaChat4); [Unsloth](https://huggingface.co/unsloth)'s GGUFs and [NVIDIA](https://huggingface.co/nvidia)'s
  NVFP4 checkpoints.
- Methods: [QTIP](https://arxiv.org/abs/2406.11235) and [exllamav3](https://github.com/turboderp-org/exllamav3) (EXL3 trellis);
  [MS (Mad Shift)](https://doi.org/10.5281/zenodo.24145285) and [ms-llama.cpp](https://github.com/devvexus/ms-llama.cpp);
  [LoopCD](https://arxiv.org/abs/2610.02185) (`--loopcd`); [GSQ](https://arxiv.org/abs/2604.18556) and
  [RCO](https://arxiv.org/abs/2605.00649) (IST Austria DAS Lab).

## License

MIT, see [LICENSE](LICENSE).
