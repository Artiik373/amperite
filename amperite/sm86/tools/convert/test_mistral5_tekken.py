"""The Tekken tables: ids, spelling and merge order on a small made-up vocabulary. Run: python test_mistral5_tekken.py"""
import base64
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mistral5_tekken as tk  # noqa: E402


def make(vocab, n_special=4, size=None):
    toks = [bytes([i]) for i in range(256)] + vocab
    return {"config": {"pattern": tk.EXPECTED_PATTERN, "default_num_special_tokens": n_special,
                       "default_vocab_size": size or n_special + len(toks)},
            "vocab": [{"rank": r, "token_bytes": base64.b64encode(b).decode(), "token_str": ""} for r, b in enumerate(toks)],
            "special_tokens": [{"rank": 0, "token_str": "<unk>", "is_control": True}, {"rank": 1, "token_str": "<s>", "is_control": True}]}


class TekkenTables(unittest.TestCase):
    def test_ids_and_types(self):
        v, m, t = tk.tables(make([b"ab", b"abc"]))
        vocab, types = json.loads(v), json.loads(t)
        self.assertEqual(vocab["<unk>"], 0)
        self.assertEqual(vocab["<SPECIAL_3>"], 3)
        self.assertEqual(vocab["a"], 4 + ord("a"))
        self.assertEqual(vocab["ab"], 4 + 256)
        self.assertEqual(types[:4], [3, 3, 3, 3])
        self.assertEqual(types[4], 1)
        self.assertEqual(len(types), len(vocab))

    def test_merges_by_joined_rank(self):
        _, m, _ = tk.tables(make([b"ab", b"abc", b"bc"]))
        lines = m.strip().split("\n")
        # ab (rank 256) before abc (257) before bc (258); abc splits as a+bc and ab+c, the lower left rank first
        self.assertEqual(lines, ["a b", "a bc", "ab c", "b c"])

    def test_space_spelling(self):
        v, _, _ = tk.tables(make([b" a"]))
        self.assertIn("\u0120a", json.loads(v))

    def test_pattern_mismatch_fails(self):
        t = make([])
        t["config"]["pattern"] = "x"
        with self.assertRaises(tk.TekkenError):
            tk.tables(t)

    def test_truncated_vocabulary_fills_to_size(self):
        t = make([b"ab"], size=4 + 257)
        v, _, _ = tk.tables(t)
        self.assertEqual(len(json.loads(v)), 4 + 257)


if __name__ == "__main__":
    unittest.main()
