"""
A local, deterministic text embedder with no model and no dependencies.

It hashes words and word pairs into a sparse signed vector. That captures
lexical overlap, not meaning: "car" and "automobile" do not match. It is good
enough for duplicate detection, echo guards and a second retrieval signal next
to BM25. Anything implementing `Embedder` can replace it, including a real
embedding model.
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Protocol

_WORD = re.compile(r"[a-z0-9']+")
_STOP = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been "
    "it its this that these those i you we they he she them us our your my not no so do "
    "does did have has had will would can could should may might there here what which "
    "who how why when than then also just very more most about into over only".split())

Vec = dict[int, float]


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in _STOP and len(w) > 1]


class Embedder(Protocol):
    def embed(self, text: str) -> Vec: ...


class HashingEmbedder:
    def __init__(self, dim: int = 4096):
        self.dim = dim

    def embed(self, text: str) -> Vec:
        toks = content_words(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        vec: Vec = {}
        for f in feats:
            h = zlib.crc32(f.encode())
            idx = h % self.dim
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vec[idx] = vec.get(idx, 0.0) + sign
        # sublinear term frequency, then unit length
        for k, v in vec.items():
            vec[k] = math.copysign(1.0 + math.log(abs(v)), v) if v else 0.0
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {k: v / norm for k, v in vec.items()} if norm else {}


def cosine(a: Vec, b: Vec) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = words(text)
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: str, b: str, n: int = 3) -> float:
    sa, sb = shingles(a, n), shingles(b, n)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
