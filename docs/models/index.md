# Models

A model is one `.basalt` file, mixture-of-experts or dense. The server reads the architecture from the
file and picks the chat format, tool syntax and thinking switch. Several models can share one address ([router](../configuration/models.md)).
[models.json](models.json) lists the same models for programs to read. What each model supports:

|  | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Hy4-flash | Inkling 2 Mini | ERNIE-5.5-Flash | GLM-5.3-Flash |
| --- | --- | --- | --- | --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4exp` | `hy4flash` | `inkling2` | `ernie55` | `glm5next` |
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | no published pack: `Qwen4-35B-A3B`, converted from Qwen's BF16 checkpoint or RadixArk's NVFP4 one ([guide](qwen4-35b-a3b.md#pack)) | `Hy4-flash-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt), built from Tencent's BF16 checkpoint ([model file](../model-file.md#hy4-flash-nvfp4-pack)) | `Inkling-2-Mini-NVFP4-MX8`, [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt), built from the official release ([guide](inkling2.md#pack)) | `ERNIE-5.5-Flash-Preview-MXFP4`, [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt), built from Baidu's official release ([guide](ernie55.md#pack)) | no published pack: `GLM5.3-Flash-UD-IQ1_S` and `-IQ2_XXS`, converted from Unsloth's GGUFs ([pack](glm-5-3-flash.md#pack)) |
| Layers, experts | 48 (36 GDN, 12 QSA); 512 per layer, top-10 | 40 (30 GDN, 10 QSA); 256 per layer, top-8, plus one shared | 42 (12 sparse MLA with an indexer, 30 sliding-window); layer 0 dense, then 512 per layer, top-16, plus one shared | 24 visited 48 times a token (a core of 12 run three times; 4 full attention, 20 sliding-window); 128 per layer, top-8 | 43 (37 HCA, 6 sparse MLA-DSA with an indexer); layer 0 dense, then 512 per layer, top-10, plus one shared | 46 blocks (45 plus one next-n); KDA with sparse-MLA blocks between; 3 dense, then 288 per layer, top-8 plus one shared |
| Context | default 8,192; `--max-context` sets it | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; `--max-context` sets it, 1,024 to 1,048,576 | the pack's own `context_length`; `--max-context` sets it |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | MTP drafter in the pack, on; `--spec` default 8; `--drafter dflash2` for an attached DFlash 2 block drafter | DFly2 block drafter in the pack, on; `--spec` default 6 | DSpark drafter in the pack, on; `--spec` default 8 | DSpark drafter in the pack, on; `--spec` default 8 | the pack's next-n block (`blk.45`), off unless asked; `--spec` default 0 |
| Chat, tools, thinking | yes; `<tool_call>` tools | yes; `<tool_call>` tools, Qwen's own encoder | yes; `<tool_calls>` tools | yes; JSON tool calls | yes; `<ernie:tool_call>` XML tools | tool_call>` tools |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | `none` (off), `low`, `medium` and `high` (`high`), `max` (`xhigh`); a number is refused | `none`, `low`, `medium`, `high`, `max` (all but `none` and `max` are `high`); a number is refused | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or 1 to 100 | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | not measured |
| Images | `--vision dynamic`, a GPU number or `cpu` | `--vision dynamic` | `--vision dynamic` only | `--vision dynamic` only | no (text-only preview) | not ported |
| Video | with images, and FFmpeg on the machine ([video](../running.md#video)) | with images, and FFmpeg on the machine | no | no | no | no |
| `--kv` | fp16 (default), int8, q4_0, k8v4 | fp16 (default), int8 | fp16 (default), fp8 | fp16 (default), fp8, int8, nvfp4 | fp8 (default: compressed HCA, FP8 MLA-DSA, MXFP4 indexer), fp16 | fp16; alternatives not measured |
| `gpu-mode peer` | up to 4 cards: experts and prompt layers | not measured | up to 4 cards: experts | 2 cards: the experts that spill from the main card | up to 4 cards: experts, a block of layers each | 2 cards: experts, an sm_89 peer with `-DPEER_ADA=ON` |
| `gpu-mode split` | up to 8 cards | not measured | refused | 2 cards | refused | not measured |
| Cards by default | the main card alone | the main card alone; on a 16 GB card the experts it cannot hold in RAM | the main card alone | the main card, experts in RAM when the context needs their room | the main card alone | the main card alone; experts in RAM, with as many copies a layer as the card's free memory takes |
| Parallel slots | yes; each slot drafts | yes; each slot drafts | not measured | not measured | sequential (1 slot per pass) | no: one sequence, the KDA state is per sequence |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` (off) | as Flash-Next (off) | none | none | `--route-prior`, `--route-tail-skip` (off) | `--route-prior`, `--route-tail-skip` (off) |
| Idle sleep, wake | yes (Linux) | yes (Linux) | yes (Linux) | yes (Linux) | yes (Linux); a second-card sleep may be refused | not measured |
| `basalt-bench --quality` | yes | yes | yes | yes | yes | no, and why ([parity](glm-5-3-flash.md#parity)) |
| Guide | [guide](qwen38-flash-next.md) | [guide](qwen4-35b-a3b.md) | [guide](hy4-flash.md) | [guide](inkling2.md) | [guide](ernie55.md) | [guide](glm-5-3-flash.md) |
| Precision | [precision](../precision/qwen38-flash-next.md) | [precision](../precision/qwen4-35b-a3b.md) | [precision](../precision/hy4-flash.md) | [precision](../precision/inkling2.md) | [precision](../precision/ernie55.md) | [parity](../models/glm-5-3-flash.md#parity) |

The adapter registry in `src/models/builtin.cpp` is the list of architectures the engine can run; a model's own code lives in
`src/models/<model>` ([adding a model](../architecture/adding-a-model.md)).

ERNIE-5.5-Flash and GLM-5.3-Flash come from upstream Basalt; their columns are upstream's, not yet measured on
Ampere.

GigaChat4-37B-A4B has its architecture and kernels in the tree but does not run yet ([status](gigachat4.md)).

Qwen4-35B-A3B and transformers' other Qwen4-MoE widths run on the `qwen4exp` architecture; the [Qwen4-MoE page](qwen4-moe.md) says what is checked at each width.

GLM-5.3-Flash (`glm5next`) is KDA blocks with sparse-MLA between them and an expert tier of its own; what it
answers and what it does not is on its [page](glm-5-3-flash.md), in
[Not measured](glm-5-3-flash.md#not-measured) - including its number in the [BF16 gate](../precision/quality.md) next to
the engine measured against llama.cpp over the same IQ1_S bytes, and what its expert tier does to the
reproducibility of any measurement in this table.
