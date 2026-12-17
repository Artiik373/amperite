"""Tekken (Mistral's tiktoken-style tokenizer) as the vocabulary, merge and type tables the engine's byte-level BPE loads.

The pack carries `tokenizer/tekken.json` byte for byte and, beside it, `tokenizer/vocab.json`, `merges.txt` and
`token_type.json` made here. Ids: the `default_num_special_tokens` special slots first (those the file does not name are
`<SPECIAL_k>`), then the vocabulary by rank. BPE merges the adjacent pair whose joined bytes have the lowest rank, so every
split of a vocabulary token into two vocabulary tokens is a merge, ordered by the joined token's rank.
"""
from __future__ import annotations

import base64
import json

# The pre-tokenizer the engine runs (pretok_tekken): o200k without the contraction suffix, numbers in groups of three from the end.
EXPECTED_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
NORMAL, CONTROL = 1, 3


class TekkenError(ValueError):
    pass


def _byte_alphabet() -> list[str]:
    """GPT-2's byte to printable unicode map, as the engine's vocabulary spelling reads it."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, extra = {}, 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + extra)
            extra += 1
    return [table[b] for b in range(256)]


def tables(tekken: dict) -> tuple[str, str, str]:
    """(vocab.json text, merges.txt text, token_type.json text) of a parsed tekken.json."""
    cfg = tekken["config"]
    if cfg.get("pattern") != EXPECTED_PATTERN:
        raise TekkenError(f"tekken pattern differs from the split the engine runs:\n  file:   {cfg.get('pattern')}\n"
                          f"  engine: {EXPECTED_PATTERN}")
    n_special, size = int(cfg["default_num_special_tokens"]), int(cfg["default_vocab_size"])
    alpha = _byte_alphabet()
    spell = lambda b: "".join(alpha[x] for x in b)  # noqa: E731
    texts: list[str | None] = [None] * size
    types = [NORMAL] * size
    for sp in tekken["special_tokens"]:
        r = int(sp["rank"])
        if not 0 <= r < n_special:
            raise TekkenError(f"special token rank {r} is outside 0..{n_special - 1}")
        texts[r], types[r] = sp["token_str"], CONTROL
    for i in range(n_special):
        if texts[i] is None:
            texts[i], types[i] = f"<SPECIAL_{i}>", CONTROL
    rank_of: dict[bytes, int] = {}
    for v in tekken["vocab"]:
        r = int(v["rank"])
        if n_special + r >= size:
            break
        b = base64.b64decode(v["token_bytes"])
        rank_of[b] = r
        texts[n_special + r] = spell(b)
    if any(t is None for t in texts):
        raise TekkenError(f"the vocabulary leaves {sum(t is None for t in texts)} ids unnamed")
    if len(set(texts)) != len(texts):
        raise TekkenError("two tokens spell the same")
    merges = []
    for b, r in rank_of.items():
        for i in range(1, len(b)):
            left, right = rank_of.get(b[:i]), rank_of.get(b[i:])
            if left is not None and right is not None:
                merges.append((r, left, i, b))
    merges.sort()
    lines = [spell(b[:i]) + " " + spell(b[i:]) for _, _, i, b in merges]
    vocab = json.dumps({t: i for i, t in enumerate(texts)}, ensure_ascii=False, separators=(",", ":"))
    return vocab, "\n".join(lines) + "\n", json.dumps(types, separators=(",", ":"))
