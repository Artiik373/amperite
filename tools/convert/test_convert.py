"""Tests for convert.py and model_sections.py on a tiny synthetic model, drafter and side files.

    python3 -m unittest discover -s tools/convert -p 'test_convert.py'"""
import contextlib
import hashlib
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_twins = Path(__file__).resolve().parents[2] / "amperite" / "sm86" / "tools" / "convert"   # the sm_86 converter twins win, as in the build
if _twins.is_dir():
    sys.path.insert(0, str(_twins))
import convert  # noqa: E402
import ggufq  # noqa: E402
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter, append_section  # noqa: E402

N_EXPERT, N_LAYERS = 4, 2
TOKENS = ["a", "b", "c", "d", "e", "f"]


def small_ints(rng, shape):
    """Float32 values that are exactly BF16."""
    return rng.integers(-8, 9, size=shape).astype(np.float32)


class ConvertTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.t = t
        rng = np.random.default_rng(0)
        g = GGUFWriter()
        g.add("general.architecture", "qwen")
        g.add("general.quantized_by", "Someone")
        g.add("qwen.block_count", N_LAYERS, "u32")
        g.add("qwen.rope.freqs", [0.5, 1.5], "array:f32")
        g.add("qwen.nan", float("inf"), "f32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        self.router = small_ints(rng, (8, N_EXPERT))
        self.attn = rng.standard_normal((3, 8)).astype(np.float32)
        self.embd = rng.standard_normal((5, 8)).astype(np.float32)
        self.conv = rng.standard_normal((2, 4)).astype(np.float32)
        self.ple = rng.standard_normal((2, 6)).astype(np.float32)
        self.q2 = rng.standard_normal((2, 64)).astype(np.float32)
        self.hc_down = small_ints(rng, (64, 2)) / 4         # GGUF order: ne0 (columns) first
        self.hc_up = small_ints(rng, (32, 64)) / 8
        self.experts = {}
        g.add_f32("token_embd.weight", self.embd)
        g.add_f32("per_layer_token_embd.weight", self.ple)
        for l in range(N_LAYERS):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", self.router)
            g.add_f32(f"blk.{l}.attn_q.weight", self.attn)
            for role, shape in (("gate", (3, 2, N_EXPERT)), ("up", (3, 2, N_EXPERT)), ("down", (2, 3, N_EXPERT))):
                a = rng.standard_normal(shape).astype(np.float32)
                self.experts[(l, role)] = a
                g.add_f32(f"blk.{l}.ffn_{role}_exps.weight", a)
        g.add_f32("blk.0.ple_conv1d.weight", self.conv)
        g.add_f32("blk.1.hc_attn_down.weight", self.hc_down)
        g.add_f32("output_hc_up.weight", self.hc_up)
        g.add_q2_0("blk.0.attn_gate.weight", self.q2, [64, 2])
        self.writer = g                     # the same tiny model, for a test that rewrites it with one more key or tensor
        self.gguf = g.write(t / "m-00001-of-00001.gguf")
        self.tok = {"tokenizer.json": b"{}", "vocab.json": b'{"a":0}', "merges.txt": b"a b\n",
                    "token_type.json": b"[1]", "chat_template.jinja": b"{{ x }}"}
        self.mmproj = rng.bytes(4321)
        (t / "mmproj.gguf").write_bytes(self.mmproj)
        self.vision = None
        self._orig = (convert.load_vision_helper, convert.export_tokenizer)
        convert.load_vision_helper = lambda: self.vision

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            for k, v in self.tok.items():
                (d / k).write_bytes(v)
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.load_vision_helper, convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def args(self, **kw):
        t = self.t
        d = dict(gguf=[str(self.gguf)], mmproj=str(t / "mmproj.gguf"), out=str(t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, name="Tiny",
                 compat_bf16=False, no_vision=False, force=False, sections_from=None)
        d.update(kw)
        return type("A", (), d)()

    def model(self):
        return ModelFile(str(self.t / "out.basalt"))

    def planned(self, **kw):
        """Section name -> size, from the listing a --dry-run prints."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            convert.convert(self.args(dry_run=True, **kw))
        return {m.group(1): int(m.group(3)) for m in re.finditer(r"^ {9}(\S+) +(\d+) +(\d+)$", out.getvalue(), re.M)}

    # ---------------------------------------------------------------- sections
    def test_sections(self):
        convert.convert(self.args())
        m = self.model()
        self.assertFalse((self.t / "out.basalt.partial").exists())
        want = {"hc8", "vision/mmproj", "dense", "dense.index", "experts", "experts.layout", "gguf", "meta"}
        want |= {"tokenizer/" + k for k in self.tok}
        self.assertEqual(set(m.names()), want)
        for k in m.names():
            self.assertTrue(m.verify(k), k)
        with open(m.path, "rb") as f:
            self.assertEqual(f.read(12)[8:], struct.pack("<I", 2))   # a one-file pack is version 2 (#2872)
        self.assertEqual(m.read("vision/mmproj"), self.mmproj)
        for k, v in self.tok.items():
            self.assertEqual(m.read("tokenizer/" + k), v)

    def test_experts_and_layout(self):
        convert.convert(self.args())
        m = self.model()
        blobs = b""
        for l in range(N_LAYERS):
            parts = [self.experts[(l, r)].reshape(N_EXPERT, -1) for r in ("gate", "up", "down")]
            blobs += np.concatenate(parts, axis=1).tobytes()
        self.assertEqual(m.read("experts"), blobs)
        blob = (24 * 3) // N_EXPERT * 4              # bytes per expert: gate + up + down, F32
        lines = m.read("experts.layout").decode().splitlines()
        self.assertEqual(lines[0], f"# experts v5: layer gu_type d_type offset blob_bytes "
                                   f"(n_expert {N_EXPERT}, total {2 * blob * N_EXPERT})")
        self.assertEqual(lines[1:], [f"0 0 0 0 {blob}", f"1 0 0 {blob * N_EXPERT} {blob}"])

    def test_dense(self):
        convert.convert(self.args())
        m = self.model()
        rows = [l.split() for l in m.read("dense.index").decode().splitlines()]
        self.assertEqual(rows[0], ["#", "dense", "index", "v3"])
        by = {r[0]: r for r in rows[2:]}
        pool = m.read("dense")
        # the router is BF16 in the pool (exact narrowing); a plain float tensor is stored as it is
        r = by["blk.0.ffn_gate_inp.weight"]
        self.assertEqual(r[2], "4")
        off, n = int(r[3]), int(r[4])
        self.assertEqual(pool[off:off + n], (self.router.view(np.uint32) >> 16).astype("<u2").tobytes())
        r = by["blk.0.attn_q.weight"]
        self.assertEqual(r[2], "2")
        self.assertEqual(pool[int(r[3]):int(r[3]) + int(r[4])], self.attn.astype("<f4").tobytes())
        # F32 PLE conv: kind 3 (narrowed by the loader), 2 bytes an element in the arena
        r = by["blk.0.ple_conv1d.weight"]
        self.assertEqual((r[2], int(r[4]), int(r[6])), ("3", self.conv.nbytes, self.conv.nbytes // 2))
        # a quantized tensor is only listed; the PLE table and the experts are not listed at all
        self.assertEqual(by["blk.0.attn_gate.weight"][4], "0")
        self.assertNotIn("per_layer_token_embd.weight", by)
        self.assertFalse(any("_exps" in k for k in by))
        self.assertEqual(rows[1][:2], ["#", "align"])
        arena = [int(r[5]) for r in rows[2:]]
        self.assertEqual(arena, sorted(arena))
        self.assertTrue(all(a % 64 == 0 for a in arena))
        self.assertEqual(int(rows[1][4]), (arena[-1] + (int(rows[-1][6]) + 63) // 64 * 64))

    def test_gguf_section_and_meta(self):
        convert.convert(self.args())
        m = self.model()
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["format"], "basalt")
        self.assertEqual(meta["name"], "Tiny")
        self.assertEqual(meta["gguf_kv"]["qwen.block_count"], N_LAYERS)
        self.assertEqual(meta["gguf_kv"]["qwen.rope.freqs"], [0.5, 1.5])
        self.assertEqual(meta["gguf_kv"]["qwen.nan"], "inf")
        tens = meta["tensors"]
        self.assertFalse(any("_exps" in k for k in tens))
        self.assertIn("per_layer_token_embd.weight", tens)
        self.assertEqual(tens["token_embd.weight"]["offset"], 0)
        gg = m.read("gguf")
        for name, arr in (("token_embd.weight", self.embd), ("per_layer_token_embd.weight", self.ple)):
            o = tens[name]["offset"]
            self.assertEqual(gg[o:o + arr.nbytes], arr.astype("<f4").tobytes(), name)
            self.assertEqual(o % 4096, 0)
        self.assertEqual(tens["blk.0.attn_gate.weight"]["type"], "Q2_0")
        self.assertEqual(meta["vision"]["mmproj"], "vision/mmproj")
        self.assertEqual(meta["sources"][0]["size"], self.gguf.stat().st_size)
        self.assertEqual(meta["version"], 2)
        for k in ("profile", "hc8", "sampling", "engine_args"):
            self.assertNotIn(k, meta)
        self.assertEqual(meta["converter"], {"tool": "tools/convert/convert.py"})
        self.assertEqual(meta["gguf_kv"]["general.sampling.top_k"], 20)
        self.assertIsNone(meta["mtp"])
        lic = meta["license"]
        self.assertEqual(lic["name"], "Qwen Community License 1.0")
        self.assertEqual(lic["text"], (Path(__file__).resolve().parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8"))
        self.assertEqual(lic["quantized_by"], "Someone")
        self.assertEqual(set(lic), {"name", "text", "quantized_by"})

    def test_without_drafter(self):
        convert.convert(self.args())
        m = self.model()
        self.assertFalse([n for n in m.names() if n.startswith("mtp/")])

    def test_hc8_from_the_pack_matrices(self):
        convert.convert(self.args())
        t = H.read_table(self.model().read("hc8"))
        self.assertEqual(list(t), ["blk.1.hc_attn_down.weight", "output_hc_up.weight"])
        for name, a in (("blk.1.hc_attn_down.weight", self.hc_down), ("output_hc_up.weight", self.hc_up)):
            rows, cols = a.shape[1], a.shape[0]
            u16 = (a.view(np.uint32) >> 16).astype(np.uint16).reshape(rows, cols)
            self.assertEqual(t[name][:2], (rows, cols))
            self.assertEqual(t[name][3], H.quantize(u16), name)

    def test_a_dry_run_plans_the_sections_a_build_writes(self):
        planned = self.planned()
        self.assertFalse((self.t / "out.basalt").exists() or (self.t / "out.basalt.partial").exists())
        convert.convert(self.args())
        m = self.model()
        self.assertEqual(planned, {k: m.sections[k][1] for k in m.names()})

    def test_dry_run_leaves_an_existing_partial_alone(self):
        partial = self.t / "out.basalt.partial"
        partial.write_bytes(b"other conversion")
        self.assertTrue(self.planned())
        self.assertEqual(partial.read_bytes(), b"other conversion")
        self.assertFalse((self.t / "out.basalt").exists())

    def test_two_staged_writers_do_not_overwrite_each_other_without_force(self):
        out = self.t / "shared.basalt"
        first, w1 = S.stage_pack(out)
        second, w2 = S.stage_pack(out)
        self.assertNotEqual(first, second)
        w1.add_bytes("data", b"first")
        w2.add_bytes("data", b"second")
        w1.close()
        w2.close()
        S.publish_pack(first, out, force=False)
        with self.assertRaisesRegex(SystemExit, "exists"):
            S.publish_pack(second, out, force=False)
        self.assertEqual(ModelFile(str(out)).read("data"), b"first")
        self.assertFalse(first.exists() or second.exists())

    # ---------------------------------------------------------------- refusals and options
    def test_no_vision_and_overwrite(self):
        convert.convert(self.args(no_vision=True))
        self.assertNotIn("vision/mmproj", self.model().names())
        with self.assertRaises(SystemExit):
            convert.convert(self.args())
        convert.convert(self.args(force=True))
        self.assertIn("vision/mmproj", self.model().names())

    def test_vision_sections(self):
        src = self.t / "extra.bin"
        src.write_bytes(b"0123456789")
        self.vision = lambda mm, nat, **kw: [("vision/a", b"inline", None, 0, 6), ("vision/b", None, str(src), 2, 5)]
        convert.convert(self.args())
        m = self.model()
        self.assertEqual(m.read("vision/a"), b"inline")
        self.assertEqual(m.read("vision/b"), b"23456")
        self.assertEqual(json.loads(m.read("meta"))["vision"]["extra"], ["vision/a", "vision/b"])

    def test_router_not_bf16_is_refused(self):
        g = GGUFWriter()
        g.add("general.architecture", "qwen")
        g.add_f32("blk.0.ffn_gate_inp.weight", np.full((8, N_EXPERT), 0.10001, dtype=np.float32))
        for role, shape in (("gate", (3, 2, N_EXPERT)), ("up", (3, 2, N_EXPERT)), ("down", (2, 3, N_EXPERT))):
            g.add_f32(f"blk.0.ffn_{role}_exps.weight", np.zeros(shape, dtype=np.float32))
        path = g.write(self.t / "bad.gguf")
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(path)]))
        self.assertIn("requires BF16", str(cm.exception))
        self.assertFalse((self.t / "out.basalt").exists())
        self.assertFalse((self.t / "out.basalt.partial").exists())

    # Non-standard GGUFs carrying unrecognized metadata namespaces or expert sidecar tensors (e.g. rotated-basis
    # formats like MACaQ) are refused rather than silently converted into a pack that serves wrong results (#333).
    def assert_unsupported_refused(self, path, expected_fragment):
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(path)]))
        self.assertIn(expected_fragment, str(cm.exception))
        self.assertFalse((self.t / "out.basalt").exists())

    def test_unsupported_metadata_namespace_is_refused(self):
        self.writer.add("macaq.hadamard_block", 64, "u32")
        self.assert_unsupported_refused(self.writer.write(self.t / "macaq-00001-of-00001.gguf"), "unsupported GGUF metadata")

    def test_foreign_architecture_metadata_namespace_is_refused(self):
        self.writer.add("deepseek41.block_count", N_LAYERS, "u32")
        self.assert_unsupported_refused(self.writer.write(self.t / "foreign-00001-of-00001.gguf"),
                                        "unsupported GGUF metadata")

    def test_unknown_metadata_namespace_is_warned_and_preserved(self):
        base_path = self.t / "base.basalt"
        convert.convert(self.args(out=str(base_path)))
        base = ModelFile(str(base_path))
        self.writer.add("wisp.base_head", "edited")
        self.writer.add("wisp.lambda", 0.25, "f32")
        self.writer.add("wisp.method", "weight-editor")
        path = self.writer.write(self.t / "wisp-00001-of-00001.gguf")
        output_path = self.t / "wisp.basalt"
        with self.assertWarnsRegex(UserWarning, "wisp") as caught:
            convert.convert(self.args(gguf=[str(path)], out=str(output_path)))
        self.assertEqual(len(caught.warnings), 1, "the unknown metadata prefix should be warned once")
        converted = ModelFile(str(output_path))
        self.assertEqual(set(converted.names()), set(base.names()))
        for section in set(base.names()) - {"gguf", "meta"}:
            self.assertEqual(converted.read(section), base.read(section), section)
        meta = json.loads(converted.read("meta"))
        self.assertEqual(meta["gguf_kv"]["wisp.base_head"], "edited")
        self.assertEqual(meta["gguf_kv"]["wisp.lambda"], 0.25)
        self.assertEqual(meta["gguf_kv"]["wisp.method"], "weight-editor")

    def test_unsupported_expert_tensor_is_refused(self):
        self.writer.add_f32("blk.0.ffn_gate_exps.pre_scale", np.ones((N_EXPERT, 8), dtype=np.float32))
        self.assert_unsupported_refused(self.writer.write(self.t / "macaq-00001-of-00001.gguf"), "unsupported expert tensor")

    def test_draft_vocab_needs_the_drafter(self):
        (self.t / "dv.bin").write_bytes(np.array([0, 1], dtype="<i4").tobytes())
        with self.assertRaises(SystemExit):
            convert.convert(self.args(draft_vocab=str(self.t / "dv.bin")))

    # ---------------------------------------------------------------- per-layer expert formats
    def mixed_gguf(self, gu_types):
        """A GGUF whose layer l has gate/up of gu_types[l] (K-quant blocks, random bytes) and Q8_0 down."""
        rng = np.random.default_rng(7)
        blk = {"Q5_K": 176, "Q6_K": 210}
        g = GGUFWriter()
        g.add("general.architecture", "qwen")
        g.add("qwen.block_count", len(gu_types), "u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add_f32("token_embd.weight", self.embd)
        g.add_f32("per_layer_token_embd.weight", self.ple)
        raw = {}
        for l, gt in enumerate(gu_types):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", self.router)
            for role, t, cols, nb in (("gate", gt, 256, blk[gt]), ("up", gt, 256, blk[gt]), ("down", "Q8_0", 32, 34)):
                data = rng.bytes(nb * 2 * N_EXPERT)
                raw[(l, role)] = data
                g.add_raw(f"blk.{l}.ffn_{role}_exps.weight", [cols, 2, N_EXPERT], t, data)
        return g.write(self.t / "mixed-00001-of-00001.gguf"), raw

    def test_mixed_k_quant_layers_are_copied_byte_for_byte(self):
        types = ["Q5_K", "Q6_K", "Q5_K"]
        path, raw = self.mixed_gguf(types)
        convert.convert(self.args(gguf=[str(path)]))
        m = self.model()
        out, off = m.read("experts"), 0
        lines = m.read("experts.layout").decode().splitlines()[1:]
        sizes = {"Q5_K": 176, "Q6_K": 210}
        for l, gt in enumerate(types):
            blob = 2 * (2 * sizes[gt]) + 2 * 34
            self.assertEqual(lines[l], f"{l} {13 if gt == 'Q5_K' else 14} 8 {off} {blob}")
            for e in range(N_EXPERT):
                want = b"".join(raw[(l, r)][e * (len(raw[(l, r)]) // N_EXPERT):(e + 1) * (len(raw[(l, r)]) // N_EXPERT)]
                                for r in ("gate", "up", "down"))
                self.assertEqual(out[off + e * blob:off + (e + 1) * blob], want, (l, e))
            off += blob * N_EXPERT
        self.assertEqual(off, len(out))

    def test_gate_up_of_two_types_write_a_v7_layout(self):
        g = GGUFWriter()
        rng = np.random.default_rng(1)
        g.add("general.architecture", "qwen")
        g.add("qwen.block_count", 2, "u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add_f32("token_embd.weight", self.embd)
        g.add_f32("per_layer_token_embd.weight", self.ple)
        raw = {}
        for l, (gt, ut) in enumerate((("Q5_K", "Q5_K"), ("Q5_K", "Q6_K"))):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", self.router)
            for role, t, cols, nb in (("gate", gt, 256, 176), ("up", ut, 256, 176 if ut == "Q5_K" else 210),
                                      ("down", "Q8_0", 32, 34)):
                raw[(l, role)] = rng.bytes(nb * 2 * N_EXPERT)
                g.add_raw(f"blk.{l}.ffn_{role}_exps.weight", [cols, 2, N_EXPERT], t, raw[(l, role)])
        path = g.write(self.t / "mix-00001-of-00001.gguf")
        convert.convert(self.args(gguf=[str(path)]))
        m = self.model()
        b0, b1 = 2 * (176 + 176 + 34), 2 * (176 + 210 + 34)
        lines = m.read("experts.layout").decode().splitlines()
        self.assertEqual(lines[0], f"# experts v7: layer gu_type d_type offset blob_bytes up_type "
                                   f"(n_expert {N_EXPERT}, total {(b0 + b1) * N_EXPERT})")
        self.assertEqual(lines[1:], [f"0 13 8 0 {b0} 13", f"1 13 8 {b0 * N_EXPERT} {b1} 14"])
        out = m.read("experts")
        e = 1
        want = b"".join(raw[(1, r)][e * (len(raw[(1, r)]) // N_EXPERT):(e + 1) * (len(raw[(1, r)]) // N_EXPERT)]
                        for r in ("gate", "up", "down"))
        self.assertEqual(out[b0 * N_EXPERT + e * b1:b0 * N_EXPERT + (e + 1) * b1], want)

    def test_sections_from_with_gguf(self):
        import pack_vision
        self.vision = pack_vision.vision_sections
        convert.convert(self.args(out=str(self.t / "base.basalt")))
        base = ModelFile(str(self.t / "base.basalt"))
        path, _ = self.mixed_gguf(["Q6_K", "Q5_K"])
        convert.convert(self.args(gguf=[str(path)], out=str(self.t / "new.basalt"), sections_from=str(self.t / "base.basalt"),
                                  mmproj=None, name="Mixed"))
        m = ModelFile(str(self.t / "new.basalt"))
        for n in m.names():
            self.assertTrue(m.verify(n), n)
        self.assertEqual(m.read("vision/mmproj"), base.read("vision/mmproj"))
        self.assertNotIn("profile", m.names())
        self.assertEqual(H.read_table(m.read("hc8")), {})        # the mixed GGUF has no hyper-connection matrices
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["sections_from"]["copied"], [n for n in base.names() if n != "vision/text_vocab"
                                                           and n.startswith(("mtp/", "vision/"))])
        self.assertEqual(m.read("vision/text_vocab"), pack_vision.vocab_only_gguf(str(path)))
        self.assertEqual(meta["vision"], json.loads(base.read("meta"))["vision"])
        self.assertEqual(m.read("experts.layout").decode().splitlines()[1].split()[:3], ["0", "14", "8"])

    def test_sections_from_copies_dflash2_and_leaves_out_an_mtp_layer_whose_matrices_only_hc_fp8_holds(self):
        # BASE as --one-copy leaves it: the MTP layer's hyper-connection matrices only in hc_fp8 (not copied), a DFlash 2
        # drafter beside it
        import pack_vision
        self.vision = pack_vision.vision_sections
        base = self.t / "base.basalt"
        convert.convert(self.args(out=str(base)))
        meta = json.loads(ModelFile(str(base)).read("meta"))
        meta.update(mtp={"draft_vocab": True}, dflash2={"section": "dflash2", "bytes": 64},
                    hc_fp8={"tensors": {"mtp.attn_hyper_connection.input_mix_weight_down.weight": {}}})
        sections = {"mtp/dense": b"\0" * 64, "mtp/dense.index": b"attn_hyper_connection.hc_norm.weight f32 1 8 0 32\n",
                    "mtp/experts": b"\0" * 64, "mtp/experts.layout": b"# experts\n", "mtp/draft_vocab": b"\1" * 16,
                    "dflash2": bytes(range(64))}
        for i, (name, data) in enumerate(sections.items()):
            (self.t / "section.bin").write_bytes(data)
            append_section(str(base), name, str(self.t / "section.bin"), json.dumps(meta).encode(), str(self.t / f"undo{i}"))
        path, _ = self.mixed_gguf(["Q6_K", "Q5_K"])
        with contextlib.redirect_stdout(io.StringIO()) as log:
            convert.convert(self.args(gguf=[str(path)], out=str(self.t / "new.basalt"), sections_from=str(base), mmproj=None,
                                      name="Mixed"))
        self.assertIn("MTP layer keeps its hyper-connection matrices only in hc_fp8", log.getvalue())
        m = ModelFile(str(self.t / "new.basalt"))
        new = json.loads(m.read("meta"))
        self.assertEqual(set(new["sections_from"]["copied"]), {"vision/mmproj", "mtp/draft_vocab", "dflash2"})
        self.assertTrue(set(convert.MTP_LAYER_SECTIONS).isdisjoint(m.names()))
        self.assertEqual((m.read("dflash2"), m.read("mtp/draft_vocab")), (bytes(range(64)), b"\1" * 16))
        self.assertEqual((new["dflash2"], new["mtp"]), (meta["dflash2"], None))

    def test_sections_from_dry_run_matches_real_build(self):
        import pack_vision
        self.vision = pack_vision.vision_sections
        convert.convert(self.args(out=str(self.t / "base.basalt")))
        path, _ = self.mixed_gguf(["Q6_K", "Q5_K"])
        planned = self.planned(gguf=[str(path)], out=str(self.t / "new.basalt"),
                               sections_from=str(self.t / "base.basalt"), mmproj=None, name="Mixed")
        self.assertFalse((self.t / "new.basalt").exists())
        convert.convert(self.args(gguf=[str(path)], out=str(self.t / "new.basalt"),
                                  sections_from=str(self.t / "base.basalt"), mmproj=None, name="Mixed"))
        m = ModelFile(str(self.t / "new.basalt"))
        self.assertEqual(planned, {k: m.sections[k][1] for k in m.names()})

    def test_verify_pack_handles_converted_dense_v7_up_type_and_multi_shard(self):
        import verify_pack
        # 1) Converted dense tensors (F32 -> BF16 router/hc + kind-3 ple_conv1d) must verify cleanly.
        self.tok["vocab.json"] = json.dumps({t: i for i, t in enumerate(TOKENS)}).encode()
        convert.convert(self.args())
        # Populate chat_template in gguf_kv match: self.gguf has no tokenizer.chat_template, so check our verify_pack
        # on a pack whose gguf has matching chat_template.
        from gguf_reader import GGUFFile
        g0 = GGUFFile(self.gguf)
        raw = self.gguf.read_bytes()
        gw = GGUFWriter()
        for k, v in g0.metadata.items():
            if isinstance(v, int) and not isinstance(v, bool):
                gw.add(k, v, "u32")
            elif isinstance(v, float):
                gw.add(k, v, "f32")
            else:
                gw.add(k, v)
        gw.add("tokenizer.chat_template", "{{ x }}")
        for t in g0.tensors:
            nb = t.expected_bytes()
            gw.add_raw(t.name, t.shape, t.type_name, raw[g0.data_start + t.offset:g0.data_start + t.offset + nb])
        g_tpl = gw.write(self.t / "with-tpl.gguf")
        out_tpl = self.t / "with-tpl.basalt"
        convert.convert(self.args(gguf=[str(g_tpl)], out=str(out_tpl)))
        self.assertTrue(verify_pack.verify(str(out_tpl), str(g_tpl), workers=1))

        # 2) v7 experts.layout: valid v7 passes, corrupted up_type fails, and multi-shard --gguf list passes.
        rng = np.random.default_rng(11)
        g1, g2 = GGUFWriter(), GGUFWriter()
        g1.add("general.architecture", "qwen")
        g1.add("qwen.block_count", 2, "u32")
        g1.add("tokenizer.ggml.tokens", TOKENS)
        g1.add("tokenizer.chat_template", "{{ x }}")
        for i, g in enumerate((g1, g2)):
            g.add("split.no", i, "u32")
            g.add("split.count", 2, "u32")
        g1.add_f32("token_embd.weight", self.embd)
        g1.add_f32("per_layer_token_embd.weight", self.ple)
        for l, (gt, ut) in enumerate((("Q5_K", "Q5_K"), ("Q5_K", "Q6_K"))):
            dst = g1 if l == 0 else g2
            dst.add_f32(f"blk.{l}.ffn_gate_inp.weight", self.router)
            for role, t, cols, nb in (("gate", gt, 256, 176), ("up", ut, 256, 176 if ut == "Q5_K" else 210),
                                      ("down", "Q8_0", 32, 34)):
                dst.add_raw(f"blk.{l}.ffn_{role}_exps.weight", [cols, 2, N_EXPERT], t, rng.bytes(nb * 2 * N_EXPERT))
        total_t = len(g1.tensors) + len(g2.tensors)
        g1.add("split.tensors.count", total_t, "u32")
        g2.add("split.tensors.count", total_t, "u32")
        s1 = g1.write(self.t / "part_a.gguf")
        s2 = g2.write(self.t / "part_b.gguf")
        out_v7 = self.t / "v7.basalt"
        convert.convert(self.args(gguf=[str(s1), str(s2)], out=str(out_v7)))
        self.assertTrue(verify_pack.verify(str(out_v7), [str(s1), str(s2)], workers=1))
        # CLI --verify with repeated --gguf must pass all shards, not drop a.gguf[1:].
        r = subprocess.run([sys.executable, str(Path(convert.__file__)), "--verify", str(out_v7),
                            "--gguf", str(s1), "--gguf", str(s2), "--workers", "1"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # Corrupt up_type in experts.layout (rewrite pack with wrong 6th column -> verify must fail).
        m_v7 = ModelFile(str(out_v7))
        bad_v7 = self.t / "bad_v7.basalt"
        w = ModelWriter(str(bad_v7))
        for n in m_v7.names():
            data = m_v7.read(n)
            if n == "experts.layout":
                data = data.replace(b" 14\n", b" 13\n")
            w.add_bytes(n, data)
        w.close()
        self.assertFalse(verify_pack.verify(str(bad_v7), [str(s1), str(s2)], workers=1))
        # The module is the command its name promises too (#2447: run on its own it wrote nothing and said
        # nothing, and exited 0); a failing pack is a non-zero exit, and a missing --gguf is a usage error.
        r = subprocess.run([sys.executable, str(Path(verify_pack.__file__)), str(out_v7),
                            "--gguf", str(s1), "--gguf", str(s2), "--workers", "1"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("verify: OK", r.stdout)
        r = subprocess.run([sys.executable, str(Path(verify_pack.__file__)), str(bad_v7),
                            "--gguf", str(s1), "--gguf", str(s2), "--workers", "1"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        r = subprocess.run([sys.executable, str(Path(verify_pack.__file__)), str(out_v7)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("--gguf", r.stderr)
        # a broken source is the command's error, not a traceback (#2447's command answers its own faults)
        lone = self.t / "lone-split.gguf"           # one shard claiming a split of two
        gw = GGUFWriter()
        gw.add("general.architecture", "qwen")
        gw.add("qwen.block_count", 1, "u32")
        gw.add("tokenizer.ggml.tokens", TOKENS)
        gw.add("tokenizer.chat_template", "{{ x }}")
        gw.add("split.count", 2, "u32")
        gw.add_f32("token_embd.weight", self.embd)
        gw.write(lone)
        r = subprocess.run([sys.executable, str(Path(verify_pack.__file__)), str(out_v7), "--gguf", str(lone)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("verify_pack:", r.stderr)

    def test_verify_pack_checks_a_merged_weight_as_the_halves_the_pack_holds(self):
        import verify_pack
        from gguf_reader import GGUFFile
        # llama.cpp writes ssm_beta and ssm_alpha as one ssm_beta_alpha weight; the converter splits it with the arch's
        # split_source, so the pack holds the halves and verify must compare them, not the merged name.
        v_heads = 2
        g0, raw = GGUFFile(self.gguf), self.gguf.read_bytes()
        gw = GGUFWriter()
        for k, v in g0.metadata.items():
            gw.add(k, v, "u32" if isinstance(v, int) and not isinstance(v, bool) else "f32" if isinstance(v, float) else None)
        gw.add("qwen4exp.ssm.time_step_rank", v_heads, "u32")
        gw.add("tokenizer.chat_template", "{{ x }}")   # the fixture's template and vocabulary, so only the tensors are in question
        self.tok["vocab.json"] = json.dumps({t: i for i, t in enumerate(TOKENS)}).encode()
        for t in g0.tensors:
            gw.add_raw(t.name, t.shape, t.type_name, raw[g0.data_start + t.offset:g0.data_start + t.offset + t.expected_bytes()])
        gw.add_f32("blk.0.ssm_beta_alpha.weight", small_ints(np.random.default_rng(1), (8, 2 * v_heads)))
        merged = gw.write(self.t / "merged.gguf")
        out = self.t / "merged.basalt"
        convert.convert(self.args(gguf=[str(merged)], out=str(out)))
        self.assertTrue(verify_pack.verify(str(out), str(merged), workers=1))

    def test_help(self):
        r = subprocess.run([sys.executable, str(Path(convert.__file__)), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        for flag in ("--gguf", "--mtp-source", "--mtp-dense", "--mmproj", "--draft-vocab"):
            self.assertIn(flag, r.stdout)
        for flag in ("--profile", "--hc8"):
            self.assertNotIn(flag, r.stdout)

    def test_checkpoint_path_takes_mtp_dense_only(self):
        run = lambda *x: subprocess.run([sys.executable, str(Path(convert.__file__)), "--sections-from", str(self.t / "b"),
                                         "--checkpoint", str(self.t), "--out", str(self.t / "o"), *x],
                                        capture_output=True, text=True)
        r = run("--mtp-dense", str(self.t / "missing.bin"))
        self.assertEqual(r.returncode, 2)
        self.assertIn("missing input", r.stderr)
        r = run("--mtp-source", str(self.t))
        self.assertEqual(r.returncode, 2)
        self.assertIn("--mtp-dense", r.stderr)
        r = run("--dry-run")
        self.assertEqual(r.returncode, 2)
        self.assertIn("takes only", r.stderr)


class DrafterTest(unittest.TestCase):
    """The draft layer's sections at tiny dimensions."""

    H, FF, NE = 64, 64, 2

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        self._dims = (S.MTP_H, S.MTP_FF, S.MTP_NE)
        S.MTP_H, S.MTP_FF, S.MTP_NE = self.H, self.FF, self.NE
        rng = np.random.default_rng(1)
        manifest, self.vals = [], {}

        def put(name, shape):
            u16 = (rng.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype("<u2")
            f = name.replace(".", "_") + ".bin"
            u16.tofile(self.src / f)
            self.vals[name] = (u16.astype(np.uint32) << 16).view(np.float32)
            manifest.append({"name": name, "shape": list(shape), "file": f, "sha256": "0" * 64})

        put("mtp.fc_embedding.weight", (4, 64))                       # Q8_0
        put("mtp.hyper_connection_mixer.hc_norm.weight", (8,))        # norm: F32, +1
        put("mtp.layers.0.mlp.gate.weight", (4, 64))                  # BF16 as it is
        put("mtp.layers.0.mlp.experts.gate_up_proj", (self.NE, 2 * self.FF, self.H))
        put("mtp.layers.0.mlp.experts.down_proj", (self.NE, self.H, self.FF))
        (self.src / "mtp-manifest.json").write_text(json.dumps(manifest))

    def tearDown(self):
        S.MTP_H, S.MTP_FF, S.MTP_NE = self._dims
        self.tmp.cleanup()

    def test_dense(self):
        m = S.Mtp(self.src)
        blob = b"".join(m.dense_chunks())
        lines = [l.split() for l in m.dense_index().decode().splitlines()]
        self.assertEqual([l[0] for l in lines],
                         ["fc_embedding.weight", "hyper_connection_mixer.hc_norm.weight", "mlp.gate.weight"])
        by = {l[0]: l for l in lines}
        kind, rows, cols, off, n = by["fc_embedding.weight"][1:]
        self.assertEqual((kind, rows, cols, off), ("q8_0", "4", "64", "0"))
        self.assertEqual(blob[:int(n)], S.q8_0(self.vals["mtp.fc_embedding.weight"]))
        kind, rows, cols, off, n = by["hyper_connection_mixer.hc_norm.weight"][1:]
        self.assertEqual((kind, rows, cols), ("f32", "1", "8"))
        self.assertEqual(int(off) % 256, 0)
        got = np.frombuffer(blob[int(off):int(off) + int(n)], dtype="<f4")
        np.testing.assert_array_equal(got, self.vals["mtp.hyper_connection_mixer.hc_norm.weight"] + 1.0)
        kind, rows, cols, off, n = by["mlp.gate.weight"][1:]
        self.assertEqual(kind, "bf16")
        got = np.frombuffer(blob[int(off):int(off) + int(n)], dtype="<u2")
        np.testing.assert_array_equal((got.astype(np.uint32) << 16).view(np.float32).reshape(4, 64),
                                      self.vals["mtp.layers.0.mlp.gate.weight"])

    def test_experts(self):
        m = S.Mtp(self.src)
        blobs = list(m.expert_chunks())
        self.assertEqual(len(blobs), self.NE)
        size = 3 * (self.H * self.FF * 18 // 64)
        self.assertTrue(all(len(b) == size for b in blobs))
        # layout: the gate/up code plane first (rows interleaved: gate r, up r), then the down codes, then the scales
        gu = self.vals["mtp.layers.0.mlp.experts.gate_up_proj"][1]
        q_gate0 = S.q2_0(gu[0]).reshape(1, 18)
        q_up0 = S.q2_0(gu[self.FF]).reshape(1, 18)
        codes = np.frombuffer(blobs[1], dtype=np.uint8)
        self.assertEqual(codes[0:16].tobytes(), q_gate0[0, 2:].tobytes())
        self.assertEqual(codes[16:32].tobytes(), q_up0[0, 2:].tobytes())
        scales_at = 2 * self.FF * 16 + self.H * (self.FF // 64) * 16
        self.assertEqual(blobs[1][scales_at:scales_at + 2], q_gate0[0, :2].tobytes())
        self.assertEqual(blobs[1][scales_at + 2:scales_at + 4], q_up0[0, :2].tobytes())

    def test_geometry_from_manifest(self):
        # Mtp reads (ne, ff, h) from gate_up_proj's shape without mutating module globals, and tolerates missing shape
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            ne, ff, h = 3, 64, 128
            np.zeros((ne, 2 * ff, h), dtype="<u2").tofile(p / "gu.bin")
            np.zeros((ne, h, ff), dtype="<u2").tofile(p / "dn.bin")
            mf = [{"name": "mtp.layers.0.mlp.experts.gate_up_proj", "shape": [ne, 2 * ff, h],
                   "file": "gu.bin", "sha256": "0" * 64},
                  {"name": "mtp.layers.0.mlp.experts.down_proj", "shape": [ne, h, ff],
                   "file": "dn.bin", "sha256": "0" * 64}]
            (p / "mtp-manifest.json").write_text(json.dumps(mf))
            before = (S.MTP_H, S.MTP_FF, S.MTP_NE)
            m = S.Mtp(p)
            self.assertEqual((m.h, m.ff, m.ne), (h, ff, ne))
            self.assertEqual((S.MTP_H, S.MTP_FF, S.MTP_NE), before)
            self.assertEqual(len(list(m.expert_chunks())), ne)
            # missing shape falls back to module defaults without KeyError
            del mf[0]["shape"]
            (p / "mtp-manifest.json").write_text(json.dumps(mf))
            m2 = S.Mtp(p)
            self.assertEqual((m2.h, m2.ff, m2.ne), before)

    def test_q2_0_is_a_valid_quantization(self):
        x = np.random.default_rng(2).standard_normal(256).astype(np.float32)
        b = S.q2_0(x).reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float32)
        back = ((codes - 1.0) * d).reshape(-1)
        self.assertLess(float(np.abs(back - x).mean()), 0.5 * float(np.abs(x).mean()))

    def test_in_a_model(self):
        t = ConvertTest("test_sections")
        t.setUp()
        try:
            (t.t / "dv.bin").write_bytes(np.array([0, 1, 5], dtype="<i4").tobytes())
            convert.convert(t.args(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin")))
            m = t.model()
            self.assertEqual({n for n in m.names() if n.startswith("mtp/")},
                             {"mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/draft_vocab"})
            self.assertEqual(len(m.read("mtp/experts")), self.NE * 3 * (self.H * self.FF * 18 // 64))
            self.assertEqual(m.read("mtp/draft_vocab"), (t.t / "dv.bin").read_bytes())
            self.assertEqual(t.planned(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin"), force=True),
                             {k: m.sections[k][1] for k in m.names()})
            # verify_pack must handle 6-col external mtp/dense.index without falsely flagging MTP tensors.
            import verify_pack
            from gguf_reader import GGUFFile
            g0 = GGUFFile(t.gguf)
            raw = t.gguf.read_bytes()
            gw = GGUFWriter()
            for k, v in g0.metadata.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    gw.add(k, v, "u32")
                elif isinstance(v, float):
                    gw.add(k, v, "f32")
                else:
                    gw.add(k, v)
            gw.add("tokenizer.chat_template", "{{ x }}")
            for ti in g0.tensors:
                nb = ti.expected_bytes()
                gw.add_raw(ti.name, ti.shape, ti.type_name, raw[g0.data_start + ti.offset:g0.data_start + ti.offset + nb])
            g_tpl = gw.write(t.t / "mtp-tpl.gguf")
            t.tok["vocab.json"] = json.dumps({tok: i for i, tok in enumerate(TOKENS)}).encode()
            out_mtp = t.t / "mtp-verify.basalt"
            convert.convert(t.args(gguf=[str(g_tpl)], out=str(out_mtp), mtp_source=str(self.src),
                                   draft_vocab=str(t.t / "dv.bin")))
            self.assertTrue(verify_pack.verify(str(out_mtp), str(g_tpl), workers=1))

            # Mtp.expert_chunks(pool) must be bit-exact against single-threaded Mtp.expert_chunks().
            import multiprocessing
            mtp = S.Mtp(self.src)
            serial = list(mtp.expert_chunks())
            with multiprocessing.Pool(2) as pool:
                parallel = list(mtp.expert_chunks(pool))
            self.assertEqual(parallel, serial)

            (t.t / "dv.bin").write_bytes(np.array([0, 6], dtype="<i4").tobytes())      # 6 is outside the 6 tokens
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin"), force=True))
        finally:
            t.tearDown()

    def test_tuned_dense(self):
        t = ConvertTest("test_sections")
        t.setUp()
        try:
            mtp = S.Mtp(self.src)
            plain = b"".join(mtp.dense_chunks())
            tuned = bytes(b ^ 0x5A for b in plain)
            f = t.t / "tuned.bin"
            f.write_bytes(tuned)
            convert.convert(t.args(mtp_source=str(self.src), mtp_dense=str(f)))
            m = t.model()
            self.assertEqual(m.read("mtp/dense"), tuned)
            self.assertEqual(m.read("mtp/dense.index"), mtp.dense_index())
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["mtp"]["dense"], {"tuning": "self_distilled", "sha256": hashlib.sha256(tuned).hexdigest()})
            f.write_bytes(tuned[:-1])
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_source=str(self.src), mtp_dense=str(f), force=True))
            with self.assertRaises(SystemExit):
                convert.convert(t.args(mtp_dense=str(f), force=True))
        finally:
            t.tearDown()

    def test_dense_graft_copies_pack_and_refuses_layout_or_size_mismatch(self):
        t = ConvertTest("test_sections")
        t.setUp()
        try:
            (t.t / "dv.bin").write_bytes(np.array([0, 1, 5], dtype="<i4").tobytes())
            convert.convert(t.args(mtp_source=str(self.src), draft_vocab=str(t.t / "dv.bin")))
            base = t.model()
            index = t.t / "mtp.index"
            index.write_bytes(base.read("mtp/dense.index"))
            formatted = t.t / "mtp-formatted.txt"
            formatted.write_text("\n".join("  " + "   ".join(line.split()) + "  " for line in reversed(index.read_text().splitlines())) + "\n")
            dense = t.t / "lamina.bin"
            original = base.read("mtp/dense")
            tuned = bytes(x ^ 0x5A for x in original)
            dense.write_bytes(tuned)
            with self.assertRaises(SystemExit):
                convert.graft_mtp_dense(type("A", (), {"sections_from": str(t.t / "out.basalt"), "mtp_dense": str(dense),
                    "mtp_dense_index": str(index), "mtp_dense_sha256": hashlib.sha256(tuned).hexdigest(),
                    "out": str(t.t / "out.basalt"), "force": True, "name": None})())
            convert.graft_mtp_dense(type("A", (), {"sections_from": str(t.t / "out.basalt"), "mtp_dense": str(dense),
                "mtp_dense_index": str(formatted), "mtp_dense_sha256": hashlib.sha256(tuned).hexdigest(),
                "out": str(t.t / "graft.basalt"), "force": False, "name": None})())
            graft = ModelFile(str(t.t / "graft.basalt"))
            self.assertEqual(graft.read("mtp/dense"), tuned)
            for name in base.names():
                if name not in {"mtp/dense", "hc8", "meta"}:
                    self.assertEqual(graft.read(name), base.read(name), name)
            old_hc8, new_hc8 = H.read_table(base.read("hc8")), H.read_table(graft.read("hc8"))
            self.assertEqual({n: v for n, v in old_hc8.items() if not n.startswith("mtp.")},
                             {n: v for n, v in new_hc8.items() if not n.startswith("mtp.")})
            self.assertEqual(json.loads(graft.read("meta"))["mtp"]["dense"]["sha256"], hashlib.sha256(tuned).hexdigest())
            rows = index.read_text().splitlines()
            at = next(i for i, line in enumerate(rows) if line.strip() and not line.lstrip().startswith("#"))
            fields = rows[at].split()
            fields[1] = "wrong_kind"
            rows[at] = " ".join(fields)
            index.write_text("\n".join(rows) + "\n")
            with self.assertRaises(SystemExit):
                convert.graft_mtp_dense(type("A", (), {"sections_from": str(t.t / "out.basalt"), "mtp_dense": str(dense),
                    "mtp_dense_index": str(index), "mtp_dense_sha256": hashlib.sha256(tuned).hexdigest(),
                    "out": str(t.t / "bad.basalt"), "force": False, "name": None})())
            index.write_bytes(base.read("mtp/dense.index"))
            with self.assertRaises(SystemExit):
                convert.graft_mtp_dense(type("A", (), {"sections_from": str(t.t / "out.basalt"), "mtp_dense": str(dense),
                    "mtp_dense_index": str(index), "mtp_dense_sha256": "0" * 64,
                    "out": str(t.t / "wrong-hash.basalt"), "force": False, "name": None})())
            dense.write_bytes(tuned[:-1])
            with self.assertRaises(SystemExit):
                convert.graft_mtp_dense(type("A", (), {"sections_from": str(t.t / "out.basalt"), "mtp_dense": str(dense),
                    "mtp_dense_index": str(index), "mtp_dense_sha256": hashlib.sha256(tuned).hexdigest(),
                    "out": str(t.t / "small.basalt"), "force": False, "name": None})())
            self.assertFalse((t.t / "bad.basalt.partial").exists())
            self.assertFalse((t.t / "wrong-hash.basalt.partial").exists())
            self.assertFalse((t.t / "small.basalt.partial").exists())
        finally:
            t.tearDown()


class Qwen4ExpDefaultNameTest(unittest.TestCase):
    """Qwen4Exp.default_name takes the pack name and its quant from the GGUF file name (both the plain and the
    --sections-from path); an unrecognised name carries no quant rather than a guessed one."""

    def setUp(self):
        self.arch = convert.A.for_architecture("qwen4exp")

    def name(self, gguf, sections_from=False):
        return self.arch.default_name(gguf, {}, sections_from)

    def test_shard_quant_names_both_paths(self):
        gguf = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
        self.assertEqual(self.name(gguf), "Qwen3.8-Flash-Next UD-Q4_K_XL")
        self.assertEqual(self.name(gguf, sections_from=True), "Qwen3.8-Flash-Next UD-Q4_K_XL")

    def test_iq3_shard_plain_name_matches_the_sections_from_name(self):
        gguf = "Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf"
        self.assertEqual(self.name(gguf), "Qwen3.8-Flash-Next UD-IQ3_XXS")
        self.assertEqual(self.name(gguf, sections_from=True), "Qwen3.8-Flash-Next UD-IQ3_XXS")

    def test_single_file_quant(self):
        self.assertEqual(self.name("Qwen3.8-Flash-Next-Q8_0.gguf"), "Qwen3.8-Flash-Next Q8_0")

    def test_sections_from_single_file_quant(self):
        self.assertEqual(self.name("Qwen3.8-Flash-Next-Q8_0.gguf", sections_from=True), "Qwen3.8-Flash-Next Q8_0")

    def test_dot_separated_tag(self):
        self.assertEqual(self.name("Qwen3.8-Flash-Next.Q4_K_M.gguf"), "Qwen3.8-Flash-Next Q4_K_M")

    def test_lowercase_name_keeps_the_tag_case(self):
        self.assertEqual(self.name("qwen3.8-flash-next-q4_k_m.gguf"), "Qwen3.8-Flash-Next q4_k_m")

    def test_uppercase_extension_and_shard(self):
        self.assertEqual(self.name("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.GGUF"), "Qwen3.8-Flash-Next UD-Q4_K_XL")

    def test_shard_suffix_of_any_digit_count(self):
        self.assertEqual(self.name("Qwen3.8-Flash-Next-UD-Q4_K_XL-1-of-4.gguf"), "Qwen3.8-Flash-Next UD-Q4_K_XL")

    def test_shard_suffix_uppercase_of(self):
        self.assertEqual(self.name("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-OF-00004.gguf"), "Qwen3.8-Flash-Next UD-Q4_K_XL")

    def test_unrelated_name_has_no_quant(self):
        self.assertEqual(self.name("model.gguf"), "Qwen3.8-Flash-Next")
        self.assertEqual(self.name("model.gguf", sections_from=True), "Qwen3.8-Flash-Next")

    def test_only_the_file_name_is_used(self):
        gguf = "/models/unsloth/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
        self.assertEqual(self.name(gguf), "Qwen3.8-Flash-Next UD-Q4_K_XL")


class GgufStemTest(unittest.TestCase):
    """arch.gguf_stem: the file name alone, a trailing `.gguf` (any case) and a shard suffix (any case) of any digit
    count stripped."""

    def test_stems(self):
        self.assertEqual(convert.A.gguf_stem("/models/unsloth/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.GGUF"),
                         "Qwen3.8-Flash-Next-UD-Q4_K_XL")
        self.assertEqual(convert.A.gguf_stem("Qwen3.8-Flash-Next-UD-Q4_K_XL-1-of-4.gguf"), "Qwen3.8-Flash-Next-UD-Q4_K_XL")
        self.assertEqual(convert.A.gguf_stem("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-OF-00004.gguf"),
                         "Qwen3.8-Flash-Next-UD-Q4_K_XL")
        self.assertEqual(convert.A.gguf_stem("model.gguf"), "model")
        self.assertEqual(convert.A.gguf_stem("model"), "model")


class DryRunCliGuardTest(unittest.TestCase):
    """--dry-run is rejected before mutating files on every non-GGUF mode, --verify, and inkling2 GGUF."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = self.t / "pack.basalt"
        w = ModelWriter(str(self.pack))
        w.add_bytes("gguf", b"dummy")
        w.add_bytes("meta", json.dumps({"format": "basalt", "version": 2, "arch": "qwen4exp"}).encode())
        w.close()
        self.undo = self.t / "undo"
        extra = self.t / "extra.bin"
        extra.write_bytes(b"attached-payload")
        new_meta = json.dumps({"format": "basalt", "version": 2, "arch": "qwen4exp", "dspark": {"bytes": 16}}).encode()
        append_section(str(self.pack), "dspark/gguf", str(extra), new_meta, str(self.undo))
        self.pack_bytes = self.pack.read_bytes()
        self.undo_snap = {p.name: p.read_bytes() for p in self.undo.iterdir()}

        self.out = self.t / "out.basalt"
        self.out.write_bytes(b"existing-output")
        self.ck = self.t / "ckpt"
        self.ck.mkdir()
        (self.ck / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
        self.side = self.t / "side.bin"
        self.side.write_bytes(b"side-file")
        self.inkling_gguf = self.t / "inkling2.gguf"
        gw = GGUFWriter()
        gw.add("general.architecture", "inkling2_loop")
        gw.write(self.inkling_gguf)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_main(self, argv: list[str]) -> tuple[int, str]:
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["convert.py", *argv]), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                convert.main()
        code = cm.exception.code if isinstance(cm.exception.code, int) else 1
        return code, err.getvalue()

    def _assert_untouched(self):
        self.assertEqual(self.pack.read_bytes(), self.pack_bytes)
        self.assertEqual(self.out.read_bytes(), b"existing-output")
        self.assertEqual({p.name: p.read_bytes() for p in self.undo.iterdir()}, self.undo_snap)
        self.assertEqual(list(self.t.glob("*.partial")), [])

    def test_rejected_modes_leave_pack_output_and_undo_untouched(self):
        p, o, c, u, s, ig = str(self.pack), str(self.out), str(self.ck), str(self.undo), str(self.side), str(self.inkling_gguf)
        cases = [
            ("splice-mtp", ["--splice", p, "--mtp", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-one-copy", ["--splice", p, "--one-copy", "--out", o, "--force", "--dry-run"]),
            ("splice-experts-mxfp8", ["--splice", p, "--experts-mxfp8", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-ple", ["--splice", p, "--ple-q", "iq4_nl", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-head-i8", ["--splice", p, "--head-i8", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-hc-fp8", ["--splice", p, "--hc-fp8", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("splice-drafter", ["--splice", p, "--drafter", c, "--out", o, "--force", "--dry-run"]),
            ("splice-dense-i8", ["--splice", p, "--dense-i8", "only", "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("into-dense-i8", ["--into", p, "--dense-i8", "both", "--checkpoint", c, "--undo-dir", u, "--dry-run"]),
            ("into-drafter", ["--into", p, "--drafter", c, "--undo-dir", u, "--dry-run"]),
            ("into-dmtp", ["--into", p, "--dmtp", c, "--undo-dir", u, "--dry-run"]),
            ("into-dfly", ["--into", p, "--dfly", s, "--undo-dir", u, "--dry-run"]),
            ("into-dspark", ["--into", p, "--dspark", s, "--undo-dir", u, "--dry-run"]),
            ("into-roll-back", ["--into", p, "--undo-dir", u, "--roll-back", "--dry-run"]),
            ("verify", ["--verify", p, "--gguf", ig, "--dry-run"]),
            ("requant-dense-q6k", ["--requant-dense-q6k", p, "--out", o, "--force", "--dry-run"]),
            ("exl3", ["--exl3", c, "--sections-from", p, "--out", o, "--force", "--dry-run"]),
            ("sections-from-checkpoint", ["--sections-from", p, "--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("checkpoint", ["--checkpoint", c, "--out", o, "--force", "--dry-run"]),
            ("inkling2-gguf", ["--gguf", ig, "--out", o, "--force", "--dry-run"]),
        ]
        for label, argv in cases:
            with self.subTest(case=label):
                code, stderr = self._run_main(argv)
                self.assertEqual(code, 2, stderr)
                self.assertTrue("--dry-run" in stderr or "takes" in stderr, stderr)
                self._assert_untouched()

    def test_rollback_and_inkling2_cli_subprocesses_do_not_truncate_or_overwrite(self):
        script = str(Path(convert.__file__))
        for argv in (
            ["--into", str(self.pack), "--undo-dir", str(self.undo), "--roll-back", "--dry-run"],
            ["--gguf", str(self.inkling_gguf), "--out", str(self.out), "--force", "--dry-run"],
        ):
            r = subprocess.run([sys.executable, script, *argv], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("--dry-run", r.stderr)
            self._assert_untouched()

    def test_inkling2_build_direct_rejects_dry_run(self):
        import inkling2_gguf as IG
        args = type("A", (), {"dry_run": True, "out": str(self.out), "force": True, "gguf": [str(self.inkling_gguf)]})()
        with self.assertRaisesRegex(SystemExit, "dry-run"):
            IG.build(args, convert.Job, convert.source_paths, convert.export_tokenizer, convert.fingerprint, convert.die)
        self._assert_untouched()

    def test_valid_gguf_dry_run_reaches_planners(self):
        qwen_gguf = self.t / "qwen.gguf"
        gw = GGUFWriter()
        gw.add("general.architecture", "qwen4exp")
        gw.write(qwen_gguf)
        hy4_gguf = self.t / "hy4.gguf"
        hw = GGUFWriter()
        hw.add("general.architecture", "hy_v4_flash")
        hw.write(hy4_gguf)
        out_new = self.t / "planned.basalt"

        with mock.patch.object(convert, "convert") as mock_convert, \
                mock.patch.object(sys, "argv", ["convert.py", "--gguf", str(qwen_gguf), "--no-vision", "--out", str(out_new), "--dry-run"]):
            convert.main()
        mock_convert.assert_called_once()
        self.assertTrue(mock_convert.call_args[0][0].dry_run)

        with mock.patch.object(convert, "convert_bf16") as mock_bf16, \
                mock.patch.object(sys, "argv", ["convert.py", "--gguf", str(hy4_gguf), "--nvfp4", "--hf-dir", str(self.ck), "--no-vision", "--out", str(out_new), "--dry-run"]):
            convert.main()
        mock_bf16.assert_called_once()
        self.assertTrue(mock_bf16.call_args[0][0].dry_run)
        self.assertFalse(out_new.exists())


class FusedSplitTest(unittest.TestCase):
    """Qwen4's merged projections become the tensors the engine reads, each a run of the fused tensor's rows."""

    def test_parts_are_row_slices(self):
        rng = np.random.default_rng(3)
        hc, inner = 4, 8
        # numpy (rows, cols) = GGUF [cols, rows]
        down_inject = rng.standard_normal((6 + hc, 16)).astype(np.float32)
        qkv_gate = rng.standard_normal((24 + inner, 16)).astype(np.float32)
        beta_alpha = rng.standard_normal((2 * 3, 16)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            gw = GGUFWriter()
            gw.add("general.architecture", "qwen4exp")
            gw.add("qwen4exp.hyper_connection.count", hc, "u32")
            gw.add("qwen4exp.ssm.inner_size", inner, "u32")
            for name, a in (("hc_attn_down_inject", down_inject), ("attn_qkv_gate", qkv_gate), ("ssm_beta_alpha", beta_alpha)):
                gw.add_raw(f"blk.0.{name}.weight", [a.shape[1], a.shape[0]], "F32", a.tobytes())
            src = S.SourceModel([gw.write(Path(tmp) / "f.gguf")])
            names = set(src.where)
            self.assertEqual(names, {"blk.0.hc_attn_down.weight", "blk.0.hc_attn_inject.weight", "blk.0.attn_qkv.weight",
                                     "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"})

            def get(n):
                g, t, p = src.where[n]
                return np.array(src.bytes(n)).view(np.float32).reshape(int(t.shape[1]), int(t.shape[0]))
            np.testing.assert_array_equal(get("blk.0.hc_attn_down.weight"), down_inject[:6])
            np.testing.assert_array_equal(get("blk.0.hc_attn_inject.weight"), down_inject[6:])
            np.testing.assert_array_equal(get("blk.0.attn_qkv.weight"), qkv_gate[:24])
            np.testing.assert_array_equal(get("blk.0.attn_gate.weight"), qkv_gate[24:])
            np.testing.assert_array_equal(get("blk.0.ssm_beta.weight"), beta_alpha[:3])
            np.testing.assert_array_equal(get("blk.0.ssm_alpha.weight"), beta_alpha[3:])
            src._maps.clear()
            del src
            import gc
            gc.collect()

    def test_qwen4_mtp_block_is_dropped_and_named(self):
        arch = convert.A.for_architecture("qwen4exp")
        self.assertEqual(arch.dropped_layers({"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}), [40])
        self.assertEqual(arch.dropped_layers({"qwen4exp.block_count": 48}), [])
        self.assertEqual(arch.default_name("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", {}), "Qwen4-35B-A3B UD-Q8_K_XL")
        self.assertEqual(arch.license({"general.license": "apache-2.0"})["name"], "Apache License 2.0")

    def test_float_spine_projections_become_q8_0(self):
        arch = convert.A.for_architecture("qwen4exp")
        self.assertTrue(arch.dense_q8("blk.3.attn_qkv.weight", "BF16", 2048))
        self.assertTrue(arch.dense_q8("blk.3.ffn_down_shexp.weight", "BF16", 512))
        self.assertFalse(arch.dense_q8("blk.3.attn_qkv.weight", "Q8_0", 2048))
        self.assertFalse(arch.dense_q8("blk.3.attn_qkv.weight", "BF16", 3))
        self.assertFalse(arch.dense_q8("blk.3.ffn_gate_inp.weight", "BF16", 2048))
        x = np.random.default_rng(0).standard_normal(64).astype(np.float32)
        q = np.frombuffer(convert.S.q8_0(x), np.uint8).reshape(2, 34)
        back = q[:, 2:].view(np.int8) * q[:, :2].copy().view(np.float16).astype(np.float32)
        self.assertLess(np.abs(back.reshape(-1) - x).max(), np.abs(x).max() / 127)

    def test_next_n_block_becomes_the_drafter(self):
        """MtpGguf maps the GGUF's next-n block to the drafter's names: eh_proj split by columns, the indexer's q and
        k rows joined, norms as they are, and one Q8_0 blob per expert in gate, up, down order."""
        import dataclasses
        rng = np.random.default_rng(1)
        N, FF, HC, LR, NE = 64, 32, 2, 32, 4

        @dataclasses.dataclass
        class T:
            type_name: str
            shape: list

        shapes = {"nextn.eh_proj.weight": [2 * N, N], "nextn.enorm.weight": [N], "nextn.hnorm.weight": [HC * N],
                  "nextn.hc_head_norm.weight": [HC * N], "nextn.hc_head_down.weight": [HC * N, LR],
                  "nextn.hc_head_up.weight": [LR, HC * N], "attn_q.weight": [N, 64], "attn_k.weight": [N, 32],
                  "attn_v.weight": [N, 32], "attn_output.weight": [64, N], "attn_q_norm.weight": [32],
                  "attn_k_norm.weight": [32], "indexer.q_proj.weight": [N, 64], "indexer.k_proj.weight": [N, 32],
                  "indexer.q_norm.weight": [32], "indexer.k_norm.weight": [32], "ffn_gate_inp.weight": [N, NE],
                  "ffn_gate_inp_shexp.weight": [N, 1], "ffn_gate_shexp.weight": [N, FF], "ffn_up_shexp.weight": [N, FF],
                  "ffn_down_shexp.weight": [FF, N], "ffn_gate_exps.weight": [N, FF, NE],
                  "ffn_up_exps.weight": [N, FF, NE], "ffn_down_exps.weight": [FF, N, NE],
                  **{f"hc_{g}_{s}.weight": sh for g in ("attn", "ffn") for s, sh in
                     (("norm", [HC * N]), ("down", [HC * N, LR]), ("up", [LR, HC * N]), ("inject", [HC * N, HC]))}}
        data, where = {}, {}
        for n, sh in shapes.items():
            f32 = len(sh) == 1 or n.startswith("ffn_gate_inp")
            v = rng.standard_normal(int(np.prod(sh))).astype(np.float32)
            v = (v.view(np.uint32) & 0xFFFF0000).view(np.float32)    # values exact in BF16
            data[f"blk.9.{n}"] = (v if f32 else (v.view(np.uint32) >> 16).astype("<u2")).view(np.uint8)
            where[f"blk.9.{n}"] = (f"blk.9.{n}", T("F32" if f32 else "BF16", sh), None)
        where["blk.8.attn_q.weight"] = where["blk.9.attn_q.weight"]

        class Model:
            pass
        model = Model()
        model.where, model.entry_bytes = where, lambda e: data[e[0]]
        m = S.MtpGguf(model, 9)
        saved = dict(where)
        where.clear()     # convert.py drops the block from the main tensors before the drafter is written
        dense = b"".join(m.dense_chunks())
        lines = {p[0]: p[1:] for p in (l.split() for l in m.dense_index().decode().splitlines())}
        blob = 3 * N * FF // 32 * 34
        self.assertEqual(lines["#experts"], ["gguf", "8", "8", str(blob)])
        self.assertEqual(lines["fc_hidden.weight"][:3], ["q8_0", str(N), str(N)])
        self.assertEqual(lines["self_attn.indexer.index_qk_proj.weight"][:3], ["q8_0", "96", str(N)])
        self.assertEqual(lines["attn_hyper_connection.block_inject_weight.weight"][:3], ["bf16", str(HC), str(HC * N)])
        self.assertEqual(lines["mlp.shared_expert_gate.weight"][:3], ["bf16", "1", str(N)])
        eh = data["blk.9.nextn.eh_proj.weight"].view("<u2").astype(np.uint32) << 16
        _, _, _, off, size = lines["fc_hidden.weight"]
        self.assertEqual(dense[int(off):int(off) + int(size)], S.q8_0(eh.view(np.float32).reshape(N, 2 * N)[:, N:].copy()))
        _, _, _, off, size = lines["pre_fc_norm_embedding.weight"]
        self.assertEqual(dense[int(off):int(off) + int(size)], data["blk.9.nextn.enorm.weight"].tobytes())
        experts = list(m.expert_chunks())
        self.assertEqual([len(e) for e in experts], [blob] * NE)
        up = (data["blk.9.ffn_up_exps.weight"].view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(NE, FF, N)
        self.assertEqual(experts[2][FF * N // 32 * 34:2 * FF * N // 32 * 34], S.q8_0(up[2].copy()))
        where.update(saved)
        del where["blk.9.attn_q.weight"]
        with self.assertRaises(S.ConvertError):
            S.MtpGguf(model, 9)


if __name__ == "__main__":
    unittest.main()
