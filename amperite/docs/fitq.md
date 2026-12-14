# FITQ packs (Qwen4-35B-A3B)

## Packs

A [FITQ 1.0](https://github.com/Morrowmake/fitq) `.fitq` file converts with every stored value kept: the routed experts and
the rotated dense matrices stay as the file's codes, signs and scales ([precision](#precision)).
The `.fitq` file has no drafter and no tokenizer: the drafters (MTP, DFlash 2) come from a pack of the same model, the
tokenizer and config from a checkpoint directory.

```sh
python3 amperite/sm86/tools/convert/convert.py --fitq Qwen4-35B-A3B-FITQ-5.00bpw.fitq \
    --checkpoint Qwen4-35B-A3B --drafter-from Qwen4-35B-A3B-NVFP4.basalt --out Qwen4-35B-A3B-FITQ-5bpw.basalt
bin/basalt serve Qwen4-35B-A3B-FITQ-5bpw.basalt --kv int8 --resident-experts
```

- Experts of one layer differ in code, so they run in verify windows only. `basalt serve` takes `--spec 0`; the one-shot
  generate run needs `--spec` 2 or more.
- At 5 bits the experts take 18.3 GiB. A 24 GB card holds most of them; the rest stay in RAM.
- DFlash 2 (the default) is faster than `--drafter mtp` with this pack, and both are slower than the NVFP4 pack.

## Precision

The pack of a 5.00 bpw [FITQ](https://github.com/Morrowmake/fitq) file keeps the file's values. What the engine rounds:

| Stage | Format |
| --- | --- |
| Routed experts, rotated dense matrices, output head | the file's records: t3 to t6 trellis codes or int8 (`plain8`), Hadamard signs, row scales |
| Their activations | sign flip and Hadamard in fp32, then int8 with one scale (amax / 127) per row; int32 products; output rotation in fp32 |
| Decode windows, dense matrices | the input arrives as q8_1 and is rounded again after the rotation; the prompt path rotates the fp16 rows and rounds once |
| n-gram table, int8 tables | Q8_0, the file's row scale in each block |
| Hyper-connections | `hc8` copies, as in the NVFP4 pack. The draft layer's down and up matrices are the drafter pack's FP8 rows decoded to BF16 first (drafts only) |

The CPU experts do the same integer products (gate and up rows bit for bit with the card).

Quality against BF16 over the whole suite (417 conversations, 205,459 rows, `--kv int8 --resident-experts`, RTX 3090): KLD
mean 0.0502 ± 0.0026, median 0.0003, top-1 94.77% ± 0.20, PPL ratio 1.021.
