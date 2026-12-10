<div align="center">

# Amperite

**High-throughput MoE inference for NVIDIA Ampere (`sm_86`) — forked from [Basalt](https://github.com/jesdga95/basalt).**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
![CUDA 13](https://img.shields.io/badge/CUDA-13-76b900?style=flat-square&logo=nvidia&logoColor=white)
![Ampere sm_86](https://img.shields.io/badge/Arch-Ampere%20sm__86-76b900?style=flat-square)
![Platforms](https://img.shields.io/badge/OS-Linux%20%7C%20Windows%20x64-475569?style=flat-square)

[Quick start](#quick-start) · [Models](#models) · [Benchmarks](#benchmarks) · [Overlay & Sync](#overlay--upstream-sync) · [Docs](#documentation)

<br>

<img src="docs/img/frontend.gif" alt="Amperite web UI streaming a reply" width="760">

<br>

<a href="https://github.com/sponsors/artiik373"><img src="assets/donate/github.svg" height="40" alt="Sponsor on GitHub"></a>
&nbsp;
<a href="https://www.paypal.com/donate/?hosted_button_id=6JDA4WJHY9Y58"><img src="assets/donate/paypal.svg" height="40" alt="Donate on PayPal"></a>

</div>

---

> [!NOTE]
> **Active development.** Targets NVIDIA Ampere `sm_86` exclusively (RTX 3060–3090 Ti, RTX A2000–A6000; other cards are refused). See [Ampere precision & validation](docs/precision/ampere.md) for current parity status.

### Why Amperite?

- **Runs massive MoE models on one 24 GB card** — hot experts stay resident in VRAM; cold experts stream from page-locked RAM or a second peer GPU.
- **Tuned for `sm_86` silicon** — Hopper/Blackwell TMA & cluster kernels ported to `cp.async.cg`, 2-producer-warp INT8/Q8 MMA, MXFP8 prefill, EXL3 & MS trellis weights, and `sm_86` decode overlays.
- **Drop-in `.basalt` compatible** — reads upstream Basalt packs unchanged and serves **OpenAI** + **Anthropic** APIs with a built-in web UI.
- **Thin overlay architecture** — Ampere twins live in [`amperite/`](amperite/README.md) so upstream Basalt updates merge cleanly.

---

## Quick start

**Requirements:** RTX 30/A-series (`sm_86`) · CUDA 13 · CMake 3.25+ · Ninja · GCC 13+ (Linux) or VS 2022 (Windows) · Python 3.12+ · AVX2 CPU (AVX-512 used when available).

```sh
git clone https://github.com/Artiik373/amperite && cd amperite
cmake --preset amperite                 # sm_86, Release, Ninja -> build/
cmake --build --preset amperite         # bin/basalt, basalt-bench, basalt-probe, basalt-vision
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

Create `basalt_config.json` and launch:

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

<sub>Windows: run the two `cmake` commands from an x64 VS 2022 prompt (<a href="docs/platforms.md#building-on-windows">guide</a>). Build a subset of models with <code>-DBASALT_MODELS="qwen4exp;inkling2"</code> (<a href="docs/building.md#building-only-some-models">details</a>). Multi-GPU peer experts: <code>"gpu": "0,1", "gpu-mode": "peer"</code> (<a href="docs/configuration/gpus.md">GPUs</a>).</sub>

---

## Models

| Model | Target | Drafter | Pack | Docs |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** | `qwen4exp` | DFlash 2, MTP | Local convert ([pack](docs/models/qwen4-35b-a3b.md#pack)) · NVFP4 / EXL3 / MS | [Guide](docs/models/qwen4-35b-a3b.md) |
| **Qwen3.8-Flash-Next** | `qwen4exp` | MTP | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [Guide](docs/models/qwen38-flash-next.md) |
| **Hy4-flash** | `hy4flash`, `hy4` | DFly2 | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) | [Guide](docs/models/hy4-flash.md) |
| **Inkling 2 Mini** | `inkling2` | DSpark | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [Guide](docs/models/inkling2.md) |
| **ERNIE-5.5-Flash** | `ernie55` | DSpark | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [Guide](docs/models/ernie55.md) |
| **GLM-5.3-Flash** | `glm5next` | next-n | From GGUF ([pack](docs/models/glm-5-3-flash.md#pack)) | [Guide](docs/models/glm-5-3-flash.md) |
| **GigaChat4-37B-A4B** | `gigachat4` | MTP | Converter in tree *(WIP)* | [Status](docs/models/gigachat4.md) |

<sub>ERNIE-5.5-Flash and GLM-5.3-Flash build for `sm_86` but are not yet benchmarked on Ampere. Full matrix: <a href="docs/models/index.md">docs/models</a>.</sub>

---

## Benchmarks

Single **RTX 3090 (24 GB)**, `basalt-bench`, `expert-cache: auto`, remaining experts in page-locked RAM:

| Model & Pack | Power | Prefill 16k | Conv | Struct | Prose |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** NVFP4, MTP, `int8` KV | 350 W | 4,593 t/s | 206 tok/s | 272 tok/s | 205 tok/s |
| **Inkling 2 Mini** NVFP4-MX8, DSpark | 350 W | 4,282 t/s | 135 tok/s | 289 tok/s | 115 tok/s |
| **Qwen3.8-Flash-Next** UD-IQ3_XXS, MTP, `int8` KV | 350 W | 1,178 t/s | 54 tok/s | 148 tok/s | 87 tok/s |
| **Hy4-flash** AD-IQ2_S-IQ2_XXS, DFly2 | 304 W | 1,377 t/s | 50 tok/s | 81 tok/s | 46 tok/s |

<sub>Note: Numbers in Basalt's model/precision pages outside <code>ampere.md</code> and <code>qwen4-35b-a3b.md</code> are upstream Blackwell runs.</sub>

---

## Overlay & Upstream Sync

Amperite keeps upstream Basalt files untouched wherever possible. All `sm_86` kernel twins, extra formats (**EXL3**, **MS trellis**, **LoopCD**, **Hy4 GGUF engine**), and tests live under [`amperite/`](amperite/README.md).

<details>
<summary><strong>How the <code>amperite/</code> overlay works</strong></summary>

| Path | Role |
| :--- | :--- |
| `amperite/overlay.cmake`, `twins.cmake` | Included once from root `CMakeLists.txt`; swaps listed `src/` files for `amperite/sm86/` twins at configure time. |
| `amperite/sm86/` | `sm_86` kernel and host twins mirroring `src/` and `include/`. Originals stay untouched. |
| `amperite/overrides.toml` | Manifest of every twin/patch and the upstream Basalt commit it was reconciled with. |
| `amperite/drift.py`, `sync.sh`, `setup.sh` | Automated upstream drift inspection (`--diff`, `--bump`) and `sync/upstream` merge tooling. |

</details>

<details>
<summary><strong>Syncing with upstream Basalt</strong></summary>

Trigger **Actions → upstream sync → Run workflow** (set repo secret `SYNC_TOKEN` so CI runs on the generated PR), or sync manually:

```sh
amperite/setup.sh                   # once per clone
git merge upstream/main             # resolve conflicts
python3 amperite/drift.py --diff    # inspect upstream changes to overridden files
python3 amperite/drift.py --bump    # record the reconciled upstream commit
```

</details>

---

## Documentation

| Topic | Links |
| :--- | :--- |
| **Run & configure** | [Running](docs/running.md) · [Configuration](docs/configuration/index.md) · [Examples](docs/configuration/examples.md) · [Multi-GPU](docs/configuration/gpus.md) · [Adaptive tier](docs/configuration/adaptive.md) · [Platforms](docs/platforms.md) |
| **Models & packs** | [Model matrix](docs/models/index.md) · [`.basalt` format](docs/model-file.md) · [MS trellis](docs/ms-trellis-qwen4exp.md) · [LoopCD](docs/precision/inkling2-options.md#loopcd) |
| **Quality & port** | [Ampere validation](docs/precision/ampere.md) · [Qwen4-35B-A3B precision](docs/precision/qwen4-35b-a3b.md) · [Methodology](docs/precision/quality.md) |
| **Develop** | [Building](docs/building.md) · [Overlay guide](amperite/README.md) · [Contributing](CONTRIBUTING.md) |

---

## Credits & License

Built on [Basalt](https://github.com/jesdga95/basalt) (MIT, forked via [Adamant](https://github.com/nixcat-dev/adamant) and [Strata](https://github.com/Niko1221/Strata)), with kernels and methods adapted from [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), [Infernix](https://github.com/Wallawalla47/Infernix), [NInfer](https://github.com/Neroued/ninfer), [QTIP](https://arxiv.org/abs/2406.11235) / [exllamav3](https://github.com/turboderp-org/exllamav3), [MS (Mad Shift)](https://doi.org/10.5281/zenodo.24145285), and [LoopCD](https://arxiv.org/abs/2610.02185). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and [LICENSE](LICENSE) (MIT).
