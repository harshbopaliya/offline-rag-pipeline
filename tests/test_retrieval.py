import numpy as np

from ragpipe.embeddings import HashingEmbedder
from ragpipe.index import VectorIndex


def test_embeddings_are_normalised_and_deterministic():
    e = HashingEmbedder()
    a, b = e.embed(["hello world"]), e.embed(["hello world"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.array_equal(a, b)


def test_retrieves_gold_document(pipeline):
    for mode in ("dense", "bm25", "hybrid"):
        top = pipeline.retrieve("Kafka consumer group telemetry outage", k=3, mode=mode)
        assert top[0].chunk.doc_id == "04_oncall_runbook.md", mode
        assert [r.rank for r in top] == [1, 2, 3]


def test_index_roundtrip(pipeline, settings):
    loaded = VectorIndex.load(settings.index_dir, expected_embedder=pipeline.embedder.name)
    assert len(loaded) == len(pipeline.index)
    assert np.allclose(loaded.vectors, pipeline.index.vectors)


def test_index_rejects_mismatched_embedder(pipeline, settings):
    import pytest

    with pytest.raises(ValueError):
        VectorIndex.load(settings.index_dir, expected_embedder="some-other-model")


def test_retrieval_eval_meets_floor(pipeline, settings):
    from ragpipe.evaluation import evaluate_retrieval, load_eval_set

    items = load_eval_set(settings.eval_file)
    report = evaluate_retrieval(pipeline, items, mode="hybrid")
    assert report["n"] == 33
    assert report["recall@3"] >= 0.8
