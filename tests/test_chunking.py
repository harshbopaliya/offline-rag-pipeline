import itertools

import pytest

from ragpipe.chunking import Document, chunk_document, load_documents
from ragpipe.config import PROJECT_ROOT

DOC = Document(
    doc_id="d.md",
    title="Doc",
    text="# Doc\n\n## Alpha\nThe K2 flies 47 minutes. Payload is 1.8 kg. It was released in 2024.\n\n"
    "## Beta\n" + " ".join(f"Sentence number {i} is here." for i in range(40)),
)


def test_offsets_point_at_source_text():
    for c in chunk_document(DOC, chunk_size=120, overlap=30):
        assert DOC.text[c.start : c.end] == c.text


def test_chunks_respect_size_and_sections():
    chunks = chunk_document(DOC, chunk_size=120, overlap=30)
    assert all(len(c.text) <= 120 for c in chunks)
    assert {c.section for c in chunks} == {"Alpha", "Beta"}
    # sections never bleed into each other
    assert all("Sentence number" not in c.text for c in chunks if c.section == "Alpha")


def test_decimal_points_do_not_split_sentences():
    alpha = [c for c in chunk_document(DOC, 450, 80) if c.section == "Alpha"]
    assert any("1.8 kg" in c.text for c in alpha)


def test_overlap_repeats_trailing_sentence():
    beta = [c for c in chunk_document(DOC, chunk_size=120, overlap=40) if c.section == "Beta"]
    assert len(beta) > 3
    for a, b in itertools.pairwise(beta):
        assert b.start < a.end, "consecutive chunks should overlap"


def test_full_corpus_covered_without_gaps():
    for doc in load_documents(PROJECT_ROOT / "data" / "corpus"):
        chunks = chunk_document(doc, 450, 80)
        body = "".join(c.text for c in chunks)
        for word in ["Lumora", "Kestrel", "PeopleDesk", "fleet-telemetry-v3", "BladeScan"]:
            if word in doc.text:
                assert word in body


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_document(DOC, size, overlap)
