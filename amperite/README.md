# Amperite overlay

Amperite is Basalt built for sm_86. This folder holds what keeps it mergeable with upstream Basalt: Amperite's changes
to Basalt files are listed, tracked against upstream, and (over time) moved out of Basalt's files into replacements here.

| File | Purpose |
| --- | --- |
| `overrides.toml` | Basalt files Amperite changes, each with the Basalt commit it was last reconciled with |
| `drift.py` | After a sync, lists listed files whose upstream copy changed since then; `--diff` shows what to port |
| `overlay.cmake`, `twins.cmake` | Build hook (included from the root `CMakeLists.txt`): swaps a Basalt source for its sm_86 twin in `amperite/sm86/` |
| `sm86/` | The twins. `src/prefill/q8_gemm.cu` is the first: upstream's file stays untouched in `src/`, Amperite's is built instead |
| `sm86/include/` | Header twins: this folder comes first on every target's include path, so `#include "basalt/..."` finds Amperite's copy |
| `sm86/tools/convert/` | Converter twins and Amperite's converter code; run `python amperite/sm86/tools/convert/convert.py`, which puts this folder before `tools/convert/` on `sys.path` |
| `tests/`, `tests.cmake` | Tests of Amperite's own code, registered by `tests.cmake` (called from `overlay.cmake`) |
| `sync.sh`, `.github/workflows/upstream-sync.yml` | The upstream sync, started by hand: merges Basalt into `sync/upstream`, opens a PR with the drift report (or an issue when the merge conflicts) |
| `setup.sh` | One-time per clone: `upstream` remote, `merge=ours` driver for `README.md`, `rerere` |

Build: `cmake --preset amperite && cmake --build --preset amperite` (needs CUDA 13 and an sm_86 card to run).

Sync with Basalt:

```
amperite/setup.sh                 # once
git merge upstream/main           # resolve what conflicts
python3 amperite/drift.py --diff  # files Amperite changes that Basalt also changed: port what matters
python3 amperite/drift.py --bump  # after porting, record the new upstream commit
```

Rule for new changes: do not edit or delete Basalt files unless the change is a small gate or fallback (`kind = "patch"`
in `overrides.toml`); a rewritten source goes in `amperite/sm86/` with a `twins.cmake` entry (a header in `sm86/include/`, a converter module in `sm86/tools/convert/`); models and kernels that
exist only in Amperite stay in their own directories.

The sync never runs on its own: start it from the Actions tab (Run workflow) or run `amperite/sync.sh` locally. CI does not run on a pull request opened with the
default token; add a repository secret `SYNC_TOKEN` (a personal access token with contents and pull-requests write) so
the sync branch is built and tested before you merge it.

## Docs

Amperite-only features are documented in [docs/](docs/), not in the Basalt pages:
[FITQ packs](docs/fitq.md), [DFlash 2 on Qwen3.8-Flash-Next](docs/dflash2-flash-next.md).
