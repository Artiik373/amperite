"""`convert.py --fitq FILE --checkpoint DIR --drafter-from PACK`: a qwen4exp pack from a FITQ 1.0 .fitq file.

Every stored value is kept.  The rotated matrices and the routed experts become FITQ1 matrix records (signs, scales and
streams as in the file); the exact tensors stay as they are; int8row tables become Q8_0 (the row scale in each block)
and the vision tower's int8 matrices as int8 with their fp16 row scales.  Config and tokenizer come from DIR, the drafters (mtp/*, dflash2) from PACK, a pack of the
same model.

A matrix record (basalt/kernels/fitq1_blob.hpp), every part padded to 64 bytes:
  header: u32 magic, code, rows, cols, rot_in, rot_out; f32 unit; u32 flags (1: in_perm, 2: out_perm)
  u32 in_signs[cols / 32], fp16 s_row[rows], u32 out_signs[rows / 32], data (tile streams or u8 [rows][cols]),
  i32 in_perm[cols], i32 out_perm[rows]
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import pathlib
import struct
import tempfile
import time

import numpy as np

import checkpoint as C
import fitq_file as F
import gguf_writer
from as_stored import Qwen4ExpAsStored
from model_file import TENSOR_ALIGN, ModelFile, Stream

S = C.S
gguf_writer.TYPE_IDS["I8"] = 24           # ggml's I8, for the vision tower's int8 rows
MAGIC = 0x314D5146                       # "FQM1"
CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8")
TYPE_ID = {f"FITQ1_{c.upper()}": 140 + i for i, c in enumerate(CODES)}
EXPERT = "model.language_model.layers.{}.mlp.experts.{}.{}"


def pad64(n: int) -> int:
    return (n + 63) // 64 * 64


def record_bytes(code: str, rows: int, cols: int, in_perm: bool = False, out_perm: bool = False) -> int:
    data = rows * cols if code == "plain8" else rows // F.TILE * (cols // F.TILE) * F.ring_words(code, 256) * 4
    return (64 + pad64((cols + 31) // 32 * 4) + pad64(2 * rows) + pad64((rows + 31) // 32 * 4) + pad64(data)
            + (pad64(4 * cols) if in_perm else 0) + (pad64(4 * rows) if out_perm else 0))


def code_of(rec: dict) -> str:
    return "plain8" if rec["kind"] == "plain8" else rec["code"]


def record(q: F.FitqFile, name: str, in_perm=None, out_perm=None) -> bytes:
    """One rotated matrix of the file as a matrix record."""
    rec = q.tensors[name]
    rows, cols = rec["shape"]
    code = code_of(rec)
    if (rows % F.TILE or cols % 32 or cols % rec["rot_in"] or rows % rec["rot_out"]):
        raise S.ConvertError(f"{name}: {rows} x {cols} with rotations {rec['rot_in']} / {rec['rot_out']}")
    none = np.zeros(0, np.uint8)
    parts = [q.part(rec["sign_in"], "bits") if rec["rot_in"] > 1 else np.zeros((cols + 31) // 32 * 4, np.uint8),
             q.part(name, "s_row"),
             q.part(name, "out_signs") if rec["rot_out"] > 1 else np.zeros((rows + 31) // 32 * 4, np.uint8),
             q.part(name, "u8" if code == "plain8" else "streams"),
             none if in_perm is None else np.asarray(in_perm, "<i4").view(np.uint8),
             none if out_perm is None else np.asarray(out_perm, "<i4").view(np.uint8)]
    head = struct.pack("<6IfI", MAGIC, CODES.index(code), rows, cols, rec["rot_in"], rec["rot_out"],
                       rec.get("unit", 1.0), (in_perm is not None) | (out_perm is not None) << 1)
    out = head.ljust(64, b"\0") + b"".join(p.tobytes().ljust(pad64(p.nbytes), b"\0") for p in parts)
    if len(out) != record_bytes(code, rows, cols, in_perm is not None, out_perm is not None):
        raise S.ConvertError(f"{name}: a part has the wrong size for {rows} x {cols} {code}")
    return out


def q8_0(u: np.ndarray, scale: np.ndarray) -> bytes:
    """int8row rows (u [R, d] uint8, fp16 scale [R]) as Q8_0 blocks, exactly: int8 u - 128 and the row's scale."""
    R, d = u.shape
    out = np.empty((R, d // 32, 34), np.uint8)
    out[:, :, :2] = scale.astype("<f2").view(np.uint8).reshape(R, 1, 2)
    out[:, :, 2:] = (u ^ 0x80).reshape(R, d // 32, 32)
    return out.tobytes()


class FitqCheckpoint(C.Checkpoint):
    """The .fitq file's tensors under their checkpoint names, beside DIR's config and tokenizer files.  Exact records
    read as a safetensors tensor does; dtype I8ROW and FITQ1 mark the int8row tables and the rotated matrices."""

    def __init__(self, fitq: pathlib.Path, d: pathlib.Path):
        self.dir = pathlib.Path(d)
        cfg = self.dir / "config.json"
        if not cfg.is_file() or not (self.dir / "tiktoken.model").is_file() and not (self.dir / "tokenizer.json").is_file():
            raise S.ConvertError(f"{self.dir}: config.json and tiktoken.model (or tokenizer.json) of the source model")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        self.text = self.config.get("text_config", self.config)
        self.path = pathlib.Path(fitq)
        self.q = F.FitqFile(self.path)
        self.shards = [self.path]
        self.t, self.order = {}, []
        for name, rec in self.q.tensors.items():
            kind = rec["kind"]
            if kind == "signs" or ".mlp.experts." in name:
                continue
            if kind == "exact":
                off, n = rec["parts"]["data"]
                self.t[name] = (self.path, self.q.base + off, rec["dtype"], list(rec["shape"]), n)
            elif kind in ("int8row", "plain8", "packed"):
                dt = "I8ROW" if kind == "int8row" else "FITQ1"
                self.t[name] = (self.path, 0, dt, list(rec["shape"]), 0)
            else:
                raise S.ConvertError(f"{name}: a {kind} record is not converted")
            self.order.append(name)

    def int8_rows(self, name):
        """(int8 q bytes, fp16 row scale bytes, [rows, cols]) of an int8row matrix; None for another record."""
        if self.t[name][2] != "I8ROW" or ".visual." not in name:
            return None
        u = np.asarray(self.q.part(name, "u8"), np.uint8)
        return (u ^ 0x80).tobytes(), np.asarray(self.q.part(name, "scale", np.float16)).tobytes(), self.t[name][3]

    def values(self, name) -> np.ndarray:
        if self.t[name][2] == "I8ROW":
            return self.q.table(name, slice(None))
        return super().values(name)


class FitqTensor(C.Tensor):
    def __init__(self, t: C.Tensor, type_name: str, nbytes: int, perm=(None, None)):
        self.__dict__.update(t.__dict__)
        self.type_name, self.nbytes, self.perm = type_name, nbytes, perm
        self.type_id = TYPE_ID.get(type_name, 8)

    def expected_bytes(self) -> int:
        return self.nbytes


class FitqDense(C.CheckpointDense):
    """CheckpointDense over a FitqCheckpoint: exact projections stay BF16, rotated matrices become FITQ1 records (GDN
    row and column order as reorder tables of the record) and the int8row embedding Q8_0."""

    def __init__(self, ck: FitqCheckpoint):
        super().__init__(ck, q6k=False)
        k_heads, v_heads, head = self.gdn
        for name, t in list(self.tensors.items()):
            dt = ck.t[t.src][2]
            if name.endswith(".ple_conv1d.weight"):      # kept BF16, as the file holds it
                self.tensors[name] = FitqTensor(t, "BF16", 2 * int(np.prod(t.ne)))
                self.tensors[name].type_id = C.TYPE_ID["BF16"]
            elif dt == "I8ROW":
                cols, rows = t.ne
                self.tensors[name] = FitqTensor(t, "Q8_0", rows * (cols // 32) * 34)
                self.sources[name] = "int8row (u8 codes, one fp16 scale a row)"
            elif dt == "FITQ1":
                rec = ck.q.tensors[t.src]
                rows, cols = rec["shape"]
                in_perm = out_perm = None
                if t.how in ("vrows", "zrows"):
                    first = self.gdn_first if t.how == "vrows" else 0
                    out_perm = np.argsort(S.gdn_index(rows, first, v_heads, k_heads, head))
                elif t.how == "vcols":
                    in_perm = np.argsort(S.gdn_index(cols, 0, v_heads, k_heads, head))
                elif t.how != "id":
                    raise S.ConvertError(f"{t.src}: a rotated matrix cannot be transformed ({t.how})")
                code = code_of(rec)
                n = record_bytes(code, rows, cols, in_perm is not None, out_perm is not None)
                self.tensors[name] = FitqTensor(t, f"FITQ1_{code.upper()}", n, (in_perm, out_perm))
                self.sources[name] = f"FITQ1 {code}"
        self.where = {n: (None, t, ck.t[t.src][0]) for n, t in self.tensors.items()}

    def source_types(self) -> dict:
        """stored type <- source type -> count, for the pack's metadata."""
        out = {}
        for t in self.tensors.values():
            key = f"{t.type_name} <- {self.ck.t[t.src][2]}"
            out[key] = out.get(key, 0) + 1
        return out

    def _mat_type(self, key, ne) -> str:
        dt = self.ck.t[key][2]
        if dt not in ("BF16", "FITQ1"):
            raise S.ConvertError(f"{key} is {dt}")
        return "BF16"      # a FITQ1 matrix's type is set from its record above

    def _source(self, name, dt, shape, f32=False):
        if dt in ("I8ROW", "FITQ1"):
            return None, dt
        return super()._source(name, dt, shape, f32)

    def chunks(self, name, pool, depth: int = 64):
        t = self.tensors[name]
        if t.type_name.startswith("FITQ1"):
            yield record(self.ck.q, t.src, *t.perm)
        elif self.ck.t[t.src][2] == "I8ROW":
            u = self.ck.q.part(t.src, "u8").reshape(t.ne[1], t.ne[0])
            scale = self.ck.q.part(t.src, "scale", np.float16)
            for r in range(0, len(u), 4096):
                yield q8_0(np.asarray(u[r:r + 4096]), scale[r:r + 4096])
        else:
            x = self.values(name).view(np.uint32)
            if np.count_nonzero(x & 0xFFFF):
                raise S.ConvertError(f"{name}: a value that is not BF16")
            yield (x >> 16).astype("<u2").tobytes()


class FitqArch(Qwen4ExpAsStored):
    def dense_q8(self, name, type_name, ne0):
        return type_name.startswith("FITQ1") or super().dense_q8(name, type_name, ne0)


class FitqPle:
    """The n-gram table's int8row shards as one Q8_0 table."""

    type_name, type_id = "Q8_0", 8

    def __init__(self, ck: FitqCheckpoint):
        found = {}
        for name, rec in ck.q.tensors.items():
            head, sep, tail = name.partition(".ngram_embedding.shard_")
            if sep:
                found[int(tail.split(".")[0])] = name
        if not found or sorted(found) != list(range(len(found))):
            raise S.ConvertError("the n-gram table's shards are not 0 .. n-1")
        self.ck, self.names = ck, [found[i] for i in range(len(found))]
        shapes = [ck.q.tensors[n]["shape"] for n in self.names]
        self.dim = shapes[0][1]
        if any(s[1] != self.dim for s in shapes) or self.dim % 32:
            raise S.ConvertError("the n-gram shards differ in width")
        self.rows = sum(s[0] for s in shapes)
        self.nbytes = self.rows * (self.dim // 32) * 34
        self.paths = [ck.path]
        self.conversion = {"src_type": "int8row", "dst_type": "Q8_0", "exact": True,
                           "method": "u8 - 128 as int8, the row's fp16 scale in each block"}

    def chunks(self, pool=None):
        for name in self.names:
            rows = self.ck.q.tensors[name]["shape"][0]
            u = self.ck.q.part(name, "u8").reshape(rows, self.dim)
            scale = self.ck.q.part(name, "scale", np.float16)
            for r in range(0, rows, 1 << 16):
                yield q8_0(np.asarray(u[r:r + (1 << 16)]), scale[r:r + (1 << 16)])


class FitqExperts:
    """The `experts` section, expert by expert [gate_up record | down record], and its v8 `experts.layout`."""

    def __init__(self, ck: FitqCheckpoint):
        tc = ck.text
        self.q = ck.q
        self.n_layers, self.n_expert = int(tc["num_hidden_layers"]), int(tc["num_experts"])
        h, ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        self.blobs = []     # (layer, expert, gu code, down code, bytes, gate_up name, down name)
        for layer in range(self.n_layers):
            for e in range(self.n_expert):
                names = [EXPERT.format(layer, e, p) for p in ("gate_up", "down")]
                recs = [self.q.tensors.get(n) for n in names]
                if None in recs:
                    raise S.ConvertError(f"layer {layer} expert {e} is missing")
                if [r["shape"] for r in recs] != [[2 * ff, h], [h, ff]]:
                    raise S.ConvertError(f"layer {layer} expert {e}: shapes {[r['shape'] for r in recs]}")
                gu, dn = code_of(recs[0]), code_of(recs[1])
                n = record_bytes(gu, 2 * ff, h) + record_bytes(dn, h, ff)
                self.blobs.append((layer, e, gu, dn, n, *names))
        self.total = sum(b[4] for b in self.blobs)

    def layout_text(self) -> bytes:
        out = [f"# experts v8: layer gu_type d_type offset max_blob up_type, then e layer expert gu d up bytes "
               f"(n_expert {self.n_expert}, total {self.total})\n"]
        offset = 0
        for layer in range(self.n_layers):
            own = [b for b in self.blobs if b[0] == layer]
            wide = max(own, key=lambda b: b[4])
            gu, dn = TYPE_ID[f"FITQ1_{wide[2].upper()}"], TYPE_ID[f"FITQ1_{wide[3].upper()}"]
            out.append(f"{layer} {gu} {dn} {offset} {wide[4]} {gu}\n")
            if len({(b[2], b[3], b[4]) for b in own}) == 1:   # a uniform layer: the layer line says it all
                offset += wide[4] * len(own)
                continue
            for _, e, g, d, n, _, _ in own:
                gu, dn = TYPE_ID[f"FITQ1_{g.upper()}"], TYPE_ID[f"FITQ1_{d.upper()}"]
                out.append(f"e {layer} {e} {gu} {dn} {gu} {n}\n")
                offset += n
        return "".join(out).encode("utf-8")

    def chunks(self):
        for layer, e, _, _, n, gate_up, down in self.blobs:
            yield record(self.q, gate_up) + record(self.q, down)


def draft_hc(base: ModelFile, base_meta: dict) -> tuple[list[tuple[str, int, int, bytes]], bytes]:
    """The draft layer's hyper-connection matrices that PACK holds only as FP8 (its hc_fp8 section, which this pack
    does not carry): (mtp/dense name, rows, cols, BF16 bytes) each, and the codes' values rounded once to BF16."""
    fp8 = (base_meta.get("hc_fp8") or {}).get("tensors") or {}
    index = base.read("mtp/dense.index")
    have = {line.split()[0] for line in index.decode("utf-8").splitlines() if line and not line.startswith("#")}
    missing = sorted(n for n in fp8 if n.startswith("mtp.") and n[4:] not in have)
    if not missing:
        return [], index
    sec, _ = base.section("hc_fp8")
    out = []
    for name in missing:
        e = fp8[name]
        rows, cols = e["rows"], e["cols"]
        codes = np.memmap(base.path, np.uint8, "r", offset=sec + e["codes"], shape=(rows, cols))
        scales = np.memmap(base.path, "<u2", "r", offset=sec + e["scales"], shape=(rows,))
        values = C.E4M3[codes] * S._bf16_to_f32(np.ascontiguousarray(scales))[:, None]
        out.append((name[4:], rows, cols, C._round_bf16(values).tobytes()))
    return out, index


def build(a, Job, fingerprint, model_license, die) -> None:
    import multiprocessing
    import checkpoint_qwen35 as Q35
    import tokenizer
    out, src = pathlib.Path(a.out), pathlib.Path(a.drafter_from)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    for p in (pathlib.Path(a.fitq), src):
        if not p.is_file():
            die(f"missing input: {p}")
    try:
        ck = FitqCheckpoint(a.fitq, a.checkpoint)
        dense_src = FitqDense(ck)
        experts = FitqExperts(ck)
        ple = FitqPle(ck)
        kv = C.model_kv(ck, 32, a.name)
        dense = S.Dense(dense_src, False, FitqArch())
    except (S.ConvertError, C.Q.SpecError) as e:
        die(str(e))
    base = ModelFile(str(src))
    base_meta = json.loads(base.read("meta"))
    base_kv = base_meta.get("gguf_kv", {})
    for key in ("tokenizer.ggml.tokens", "qwen4exp.embedding_length", "qwen4exp.block_count"):
        if base_kv.get(key) != kv.get(key):
            die(f"{src}: {key} differs from {a.checkpoint}'s; its drafters belong to another model")
    drafters = [n for n in base.names() if n.startswith("mtp/") or n == "dflash2"]
    if not drafters:
        die(f"{src} has no drafter")
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool, contextlib.ExitStack():
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            job.chunks("experts", experts.chunks(), experts.total)
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts, names = [], []
            for n, info in dense_src.tensors.items():
                streamed = info.type_name.startswith("FITQ1") or info.type_name == "Q8_0"
                parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool)) if streamed
                             else dense_src.bytes(n).tobytes())
                names.append(n)
            parts.append(Stream(ple.nbytes, ple.chunks(pool)))
            names.append("per_layer_token_embd.weight")
            offs = dict(zip(names, w.add_parts("gguf", parts, TENSOR_ALIGN)))
            job._report("gguf", w.entries[-1][2], time.time() - t)
            added, index = draft_hc(base, base_meta)
            rebuilt = ("mtp/dense", "mtp/dense.index") if added else ()
            for name in drafters:
                off, size = base.section(name)
                if name not in rebuilt:
                    job.file(name, src, off, size)
            if added:   # mtp/dense with the added matrices after PACK's bytes
                dense_bytes, lines = [base.read("mtp/dense")], []
                at = len(dense_bytes[0])
                for name, rows, cols, data in added:
                    pad = -at % TENSOR_ALIGN
                    lines.append(f"{name} bf16 {rows} {cols} {at + pad} {len(data)}\n")
                    dense_bytes += [b"\0" * pad, data]
                    at += pad + len(data)
                job.chunks("mtp/dense", iter(dense_bytes))
                job.bytes("mtp/dense.index", index + "".join(lines).encode("utf-8"))
            mp, tv = pathlib.Path(tmp) / "mmproj.gguf", pathlib.Path(tmp) / "text_vocab.gguf"
            Q35.mmproj(ck, mp, a.name or ck.path.stem)
            Q35.text_vocab({k: v for k, v in kv.items() if not k.startswith("qwen4exp.ple.")}, tv)
            job.file("vision/mmproj", mp)
            job.file("vision/text_vocab", tv)
            job.hc8()
            for name, _, _, digest in w.entries:
                if name in drafters and name not in rebuilt and digest != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            tensors = {n: {"type": i.type_name, "type_id": i.type_id, "shape": [int(d) for d in i.ne],
                           "bytes": i.expected_bytes(), "offset": offs[n]} for n, i in dense_src.tensors.items()}
            tensors["per_layer_token_embd.weight"] = {"type": ple.type_name, "type_id": ple.type_id,
                                                      "shape": [ple.dim, ple.rows], "bytes": ple.nbytes,
                                                      "offset": offs["per_layer_token_embd.weight"]}
            meta = {
                "format": "basalt", "version": 2, "name": a.name or ck.path.stem,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": ck.path.name, "size": ck.path.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(ck.path)}],
                "gguf_kv": kv,
                "tensors": tensors,
                "conversions": {"compat_bf16": False,
                                "tensors": [{"name": "per_layer_token_embd.weight", **ple.conversion}]},
                "license": model_license(kv),
                "mtp": base_meta.get("mtp"),
                "dflash2": base_meta.get("dflash2"),
                "vision": {"mmproj": "vision/mmproj", "mmproj_bytes": mp.stat().st_size,
                           "extra": ["vision/text_vocab"], "from": "fitq model.visual.* (projector qwen3vl_merger)"},
                "fitq": {"activation_route": ck.q.meta.get("activation_route"),
                         "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                         "experts": "FITQ1 records: signs, scales and streams as in the file",
                         "dense": {"stored <- source": dense_src.source_types()},
                         "sections_from": {"path": src.name, "size": src.stat().st_size,
                                           "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                                           "copied": [n for n in drafters if n not in rebuilt],
                                           **({"hc_fp8_as_bf16": [n for n, *_ in added]} if added else {})}},
            }
            meta = {k: v for k, v in meta.items() if v is not None}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            with contextlib.suppress(OSError):
                w.f.close()
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
