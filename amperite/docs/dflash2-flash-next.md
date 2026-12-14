# DFlash 2 on Qwen3.8-Flash-Next

A DFlash 2 block drafter ([incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2))
joins a pack as its `dflash2` section and needs no MTP drafter (`--drafter dflash2`). It was trained on its target layers'
outputs, so it takes `--tap-mean`:

```
python amperite/sm86/tools/convert/convert.py --drafter Qwen3.8-Flash-Next-DFlash2 --tap-mean --into PACK.basalt --undo-dir UNDO
```
