"""End-to-end checks with the real models. Run with: pytest -m slow"""

import pytest

from ragpipe.config import Settings
from ragpipe.pipeline import RAGPipeline

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real_pipeline(tmp_path_factory):
    s = Settings(index_dir=tmp_path_factory.mktemp("idx"), embedder="st", llm_backend="local")
    p = RAGPipeline(s)
    p.ingest()
    return p


def test_dense_retrieval_quality(real_pipeline):
    from ragpipe.evaluation import evaluate_retrieval, load_eval_set

    report = evaluate_retrieval(real_pipeline, load_eval_set(real_pipeline.settings.eval_file))
    assert report["recall@3"] >= 0.9


def test_tiny_llm_answers_with_citation(real_pipeline):
    out = real_pipeline.answer("What is the flight time of the Kestrel K2 drone?")
    assert "47" in out.answer
    assert any(c["doc_id"] == "01_company_overview.md" for c in out.citations)


def test_out_of_domain_refused(real_pipeline):
    assert real_pipeline.answer("Who won the 2018 FIFA World Cup?").refused
