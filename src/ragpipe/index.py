"""In-memory vector index + BM25 + hybrid retrieval with Reciprocal Rank Fusion.

The dense index is a normalised numpy matrix; search is one matrix-vector product plus
argpartition (O(n) instead of a full sort). It persists to disk as .npy + JSONL so the
corpus is embedded once at ingest time, not on every start-up.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .embeddings import Embedder, tokenize

RRF_K = 60  # standard constant from Cormack et al. (2009)


@dataclass
class Retrieved:
    chunk: Chunk
    rank: int
    dense_score: float  # cosine similarity to the query, used for relevance gating
    bm25_score: float
    fused_score: float

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "section": self.chunk.section,
            "start": self.chunk.start,
            "end": self.chunk.end,
            "dense_score": round(self.dense_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "fused_score": round(self.fused_score, 6),
            "text": self.chunk.text,
        }


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder_name: str):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)
        self.embedder_name = embedder_name
        self._bm25 = BM25Okapi([tokenize(c.embed_text) for c in chunks]) if chunks else None

    def __len__(self) -> int:
        return len(self.chunks)

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> VectorIndex:
        vectors = embedder.embed([c.embed_text for c in chunks])
        return cls(chunks, vectors, embedder.name)

    # ---- persistence -------------------------------------------------------------
    def save(self, index_dir: Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "vectors.npy", self.vectors)
        with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict()) + "\n")
        meta = {"embedder": self.embedder_name, "dim": int(self.vectors.shape[1]), "n": len(self)}
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path, expected_embedder: str | None = None) -> VectorIndex:
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        if expected_embedder and meta["embedder"] != expected_embedder:
            raise ValueError(
                f"index was built with {meta['embedder']!r} but {expected_embedder!r} is "
                "configured; re-run ingest"
            )
        vectors = np.load(index_dir / "vectors.npy")
        with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        return cls(chunks, vectors, meta["embedder"])

    # ---- search ------------------------------------------------------------------
    @staticmethod
    def _top(scores: np.ndarray, n: int) -> np.ndarray:
        n = min(n, len(scores))
        if n == 0:
            return np.array([], dtype=int)
        idx = np.argpartition(-scores, n - 1)[:n]
        return idx[np.argsort(-scores[idx], kind="stable")]

    def search(
        self, query: str, query_vec: np.ndarray, k: int = 4, mode: str = "hybrid"
    ) -> list[Retrieved]:
        if not self.chunks:
            return []
        dense = self.vectors @ query_vec.astype(np.float32).ravel()
        bm25 = (
            np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)
            if self._bm25 is not None
            else np.zeros(len(self), dtype=np.float32)
        )

        if mode == "dense":
            order, fused = self._top(dense, k), dense
        elif mode == "bm25":
            order, fused = self._top(bm25, k), bm25
        elif mode == "hybrid":
            pool = max(k * 5, 20)
            fused = np.zeros(len(self), dtype=np.float64)
            for ranking in (self._top(dense, pool), self._top(bm25, pool)):
                for r, i in enumerate(ranking):
                    fused[i] += 1.0 / (RRF_K + r + 1)
            order = self._top(fused, k)
        else:
            raise ValueError(f"unknown retrieval mode: {mode}")

        return [
            Retrieved(
                chunk=self.chunks[i],
                rank=r + 1,
                dense_score=float(dense[i]),
                bm25_score=float(bm25[i]),
                fused_score=float(fused[i]),
            )
            for r, i in enumerate(order)
        ]
