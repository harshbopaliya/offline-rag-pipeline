from pathlib import Path

import pytest

from ragpipe.config import PROJECT_ROOT, Settings
from ragpipe.embeddings import HashingEmbedder
from ragpipe.llm import ExtractiveGenerator
from ragpipe.pipeline import RAGPipeline


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        corpus_dir=PROJECT_ROOT / "data" / "corpus",
        index_dir=tmp_path / "index",
        embedder="hashing",
        llm_backend="extractive",
        # Hashing vectors only see word overlap, so their cosines are lower than MiniLM's.
        # On this corpus answerable questions score >= 0.17 and the off-topic FIFA question 0.13.
        min_relevance=0.15,
    )


@pytest.fixture
def pipeline(settings: Settings) -> RAGPipeline:
    p = RAGPipeline(settings, embedder=HashingEmbedder(), generator=ExtractiveGenerator())
    p.ingest()
    return p
