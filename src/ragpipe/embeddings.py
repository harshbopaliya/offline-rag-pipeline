"""Embedding backends. All return L2-normalised float32 matrices so dot product == cosine."""

from __future__ import annotations

import itertools
import re
import zlib
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Dense semantic embeddings (default: all-MiniLM-L6-v2, 384-d, runs on CPU)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True
        )
        return vecs.astype(np.float32)


class HashingEmbedder:
    """Deterministic feature-hashing embedder (unigrams + bigrams).

    No model download — used in tests/CI and as a lexical baseline to compare against.
    """

    def __init__(self, dim: int = 1024):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        toks = tokenize(text)
        return toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = zlib.crc32(feat.encode())
                sign = 1.0 if (h >> 31) & 1 else -1.0
                m[row, h % self.dim] += sign
        return _normalise(m)


def build_embedder(kind: str, model_name: str) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "st":
        return SentenceTransformerEmbedder(model_name)
    raise ValueError(f"unknown embedder: {kind}")
