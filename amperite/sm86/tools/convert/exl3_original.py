"""A qwen4exp pack from an EXL3 checkpoint and the original model (convert.py --exl3 DIR --checkpoint ORIGINAL).

The language model is the EXL3 checkpoint's, as convert.py --exl3 reads it: the experts' trellis words, the other
tensors converted once, the n-gram table's rows byte for byte.  Metadata, tokenizer, MTP drafter and vision tower
come from the original checkpoint (its mtp.* and model.visual.* tensors), the DFlash 2 block drafter from --drafter.
ORIGINAL needs only its config and tokenizer files and the shards that hold the drafter, the vision tower and the
n-gram table's constants.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing
import pathlib
import tempfile
import time

import checkpoint as C
import exl3_checkpoint as E
from model_file import TENSOR_ALIGN, Stream

S = C.S
UNUSED = ("[PAD", "<|reserved_token_")   # the names an unassigned id gets


def same_tokens(exl3: dict, kv: dict, d: pathlib.Path) -> None:
    """The EXL3 checkpoint's tokenizer (its tokenizer.json) must give the original's token at every assigned id, and
    the same end-of-sequence id."""
    mine, theirs = kv["tokenizer.ggml.tokens"], exl3["tokenizer.ggml.tokens"]
    if len(mine) != len(theirs):
        raise S.ConvertError(f"{d}: {len(theirs)} tokens, the original has {len(mine)}")
    bad = [i for i, (x, y) in enumerate(zip(mine, theirs))
           if x != y and not (x.startswith(UNUSED) and y.startswith(UNUSED))]
    if bad:
        raise S.ConvertError(f"{d}: token {bad[0]} is {theirs[bad[0]]!r}, the original's {mine[bad[0]]!r} "
                             f"({len(bad)} ids differ)")
    key = "tokenizer.ggml.eos_token_id"
    if exl3.get(key) != kv.get(key):
        raise S.ConvertError(f"{d}: {key} is {exl3.get(key)}, the original's {kv.get(key)}")


def build(a, conv) -> None:
    """`conv`: convert.py's module (Job, fingerprint, die, the draft vocabulary and the licence record)."""
    import checkpoint_qwen35 as Q35
    import dflash2_attach as DF
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        conv.die(f"{out} exists (use --force to overwrite)")
    dsrc = dcfg = None
    if a.drafter:
        dsrc, dcfg = pathlib.Path(a.drafter) / "model.safetensors", pathlib.Path(a.drafter) / "config.json"
        if not dsrc.is_file() or not dcfg.is_file():
            conv.die(f"{a.drafter}: expected model.safetensors and config.json")
    try:
        ck = E.Exl3Checkpoint(a.exl3)
        og = C.Checkpoint(a.checkpoint)
        experts = E.Exl3Experts(ck)
        dense_src = E.Exl3Dense(ck, not a.dense_q8_0)
        e = dense_src.tensors["token_embd.weight"]   # a BF16 embedding table stays BF16
        if ck.t[e.src][2] == "BF16":
            dense_src.tensors[e.name] = C.Tensor(e.name, "BF16", e.src, e.how, e.ne, e.rows, e.qsrc)
            dense_src.where[e.name] = (None, dense_src.tensors[e.name], ck.t[e.src][0])
        dense = S.Dense(dense_src, False)
        file_type = 18 if any(t.type_name == "Q6_K" for t in dense_src.tensors.values()) else 7
        kv = C.model_kv(og, file_type, a.name)
        mtp = C.CheckpointMtp(og)
        E.check_config(ck, kv)
        same_tokens(C.tokenizer_kv(ck), kv, ck.dir)
        ngram = E.ngram_table(ck.dir / E.NGRAM_FILE, kv)
    except (S.ConvertError, C.Q.SpecError) as e:
        conv.die(str(e))
    if not (og.dir / "preprocessor_config.json").is_file():
        conv.die(f"{og.dir} has no preprocessor_config.json (the vision tower's image mean and std)")
    print(E.ngram_source(ngram, ck.dir, "", "", False), flush=True)
    n_vocab = len(kv["tokenizer.ggml.tokens"])
    draft_vocab = conv.qwen4_draft_vocab(n_vocab)
    partial, w = S.stage_pack(out)
    job = conv.Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool, contextlib.ExitStack() as stack:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            job.chunks("experts", experts.chunks(pool))
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts, names = [], list(dense_src.tensors)
            for n, info in dense_src.tensors.items():
                parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool))
                             if info.type_name in ("Q8_0", "Q6_K") else dense_src.bytes(n).tobytes())
            if ngram.bias is not None:
                parts.append(ngram.bias)
                names.append(E.NGRAM_BIAS_NAME)
            parts.append(ngram.part())
            names.append(E.NGRAM_NAME)
            offs = dict(zip(names, w.add_parts("gguf", parts, TENSOR_ALIGN)))
            job._report("gguf", w.entries[-1][2], time.time() - t)
            job.chunks("mtp/dense", mtp.dense_chunks())
            job.bytes("mtp/dense.index", mtp.dense_index())
            job.chunks("mtp/experts", mtp.expert_chunks(pool), mtp.expert_bytes)
            if draft_vocab is not None:
                job.bytes("mtp/draft_vocab", draft_vocab)
            mp, tv = pathlib.Path(tmp) / "mmproj.gguf", pathlib.Path(tmp) / "text_vocab.gguf"
            Q35.mmproj(og, mp, a.name or ck.dir.name)
            Q35.text_vocab({k: v for k, v in kv.items() if not k.startswith("qwen4exp.ple.")}, tv)
            job.file("vision/mmproj", mp)
            job.file("vision/text_vocab", tv)
            job.hc8()
            dflash2 = None
            if dsrc is not None:
                dflash2 = DF.dflash2_record(dsrc, json.loads(dcfg.read_text()), int(kv["qwen4exp.embedding_length"]),
                                            n_vocab, int(kv["qwen4exp.block_count"]))
                dtmp = stack.enter_context(DF.staged_file(out.parent, ".dflash2-"))
                DF.write_section(dsrc, dflash2["tensors"], dtmp)
                dflash2["bytes"] = dtmp.tell()
                dtmp.close()   # the job reads it by name
                job.file("dflash2", pathlib.Path(dtmp.name), 0, dflash2["bytes"])
            tensors = {n: {"type": i.type_name, "type_id": i.type_id, "shape": [int(d) for d in i.ne],
                           "bytes": i.expected_bytes(), "offset": offs[n]} for n, i in dense_src.tensors.items()}
            tensors.update(conv.ngram_tensors(ngram, {E.NGRAM_NAME: {"shape": [ngram.dim, ngram.rows]}}, offs))
            kv["general.name"] = a.name or ck.dir.name
            sources = ck.shards + [ngram.path] + og.shards
            meta = {
                "format": "basalt", "version": 2, "name": kv["general.name"],
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": conv.fingerprint(p)} for p in sources],
                "gguf_kv": kv,
                "tensors": tensors,
                "conversions": {"compat_bf16": False, "tensors": []},
                "license": conv.model_license(kv),
                "mtp": {"source_sha256": mtp.source_sha256(), "expert_format": "q2_0",
                        "draft_vocab": draft_vocab is not None, "dense": {"tuning": None}, "from": "checkpoint mtp.*"},
                "vision": {"mmproj": "vision/mmproj", "mmproj_bytes": mp.stat().st_size, "extra": ["vision/text_vocab"],
                           "from": "checkpoint model.visual.* (projector qwen3vl_merger)"},
                "exl3": {
                    "dir": pathlib.Path(a.exl3).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "quantization_config": {k: v for k, v in ck.quant.items() if not isinstance(v, (dict, list))},
                    "experts": {"format": "exl3 mul1", "source": "trellis (int16 tiles), suh, svh (fp16)",
                                "repack": "trellis words unchanged, tiles reordered output-major; vectors unchanged",
                                "bits_per_weight_gate_up/down": experts.bitrates()},
                    "dense": {"stored <- source": dense_src.source_types(),
                              "rounded_to_bf16": {"tensors": len(dense_src.rounded),
                                                  "values": sum(dense_src.rounded.values())}},
                    "n_gram_table": f"{E.NGRAM_FILE}'s {ngram.form} byte for byte"
                                    + (" and head_bias" if ngram.bias is not None else ""),
                    "original": {"dir": og.dir.name,
                                 "config_sha256": hashlib.sha256((og.dir / "config.json").read_bytes()).hexdigest()}},
            }
            if dflash2 is not None:
                meta["dflash2"] = dflash2
                meta["sources"].append(conv.source_record(dsrc))
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        conv.die(str(e))
    finally:
        if not ok:
            with contextlib.suppress(OSError):
                w.f.close()
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
