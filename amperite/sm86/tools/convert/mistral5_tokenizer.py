"""Tokenizer tables for the Mistral 5 GGUF pack (Tekken reconstruction)."""
from __future__ import annotations

import json

from mistral5_native_iq import PackError
from mistral5_tekken import CONTROL, NORMAL, _byte_alphabet


def reconstruct_tekken_merges(toks: list[str], n_special: int) -> list[str]:
    """Reconstruct rank-ordered GPT-2 BPE merges from a Tekken token table."""
    alpha = _byte_alphabet()
    inv = {ch: b for b, ch in enumerate(alpha)}
    rank_of: dict[bytes, int] = {}
    for idx in range(n_special, len(toks)):
        try:
            b = bytes(inv[ch] for ch in toks[idx])
        except KeyError as exc:
            raise PackError(f"token {idx} ({toks[idx]!r}) is outside the GPT-2 byte alphabet") from exc
        rank_of[b] = idx - n_special
    merges = []
    for b, r in rank_of.items():
        for i in range(1, len(b)):
            left = rank_of.get(b[:i])
            right = rank_of.get(b[i:])
            if left is not None and right is not None:
                merges.append((r, left, i, b))
    merges.sort()
    spell = lambda b: "".join(alpha[x] for x in b)  # noqa: E731
    return [spell(b[:i]) + " " + spell(b[i:]) for _, _, i, b in merges]


def tokenizer_files(g) -> tuple[str, str, str]:
    toks = g.meta("tokenizer.ggml.tokens")
    merges = g.meta("tokenizer.ggml.merges")
    types = g.meta("tokenizer.ggml.token_type")
    pre = g.meta("tokenizer.ggml.pre")
    if g.meta("tokenizer.ggml.model") != "gpt2" or pre not in ("tekken-num3", "tekken"):
        raise PackError(f"tokenizer {g.meta('tokenizer.ggml.model')}/{pre}, expected gpt2/tekken")
    if not toks or len(toks) != 262144 or len(set(toks)) != len(toks):
        raise PackError("the GGUF vocabulary is not 262144 distinct tokens")
    n_special = int(g.meta("tokenizer.ggml.tekken_special_count") or 1000)
    if types is None:
        types = [CONTROL] * n_special + [NORMAL] * (len(toks) - n_special)
    elif len(types) != len(toks):
        raise PackError("tokenizer.ggml.token_type length does not match tokens")
    if not merges:
        merges = reconstruct_tekken_merges(toks, n_special)
    vocab = json.dumps({t: i for i, t in enumerate(toks)}, ensure_ascii=False, separators=(",", ":"))
    return vocab, "\n".join(merges), json.dumps(list(types), separators=(",", ":"))
