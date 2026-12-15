"""Load markdown/text documents and split them into overlapping, heading-aware chunks.

Each chunk keeps its source document, section heading and character offsets so every
answer can be traced back to the exact span it came from (provenance).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".txt"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
# A sentence ends at . ! ? followed by whitespace, or at a blank line.
# Terminators followed by a non-space (e.g. "1.8 kg", "v4.2") do not end a sentence.
_SENTENCE = re.compile(r"(?:[^.!?\n]|[.!?](?=\S))+(?:[.!?]+|$)", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    start: int  # char offset in the source document (inclusive)
    end: int  # char offset in the source document (exclusive)

    @property
    def embed_text(self) -> str:
        """Text used for embedding/BM25: a contextual header plus the chunk body."""
        return f"{self.title} > {self.section}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def load_documents(corpus_dir: Path) -> list[Document]:
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    docs = []
    for path in sorted(corpus_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^#\s+(.*)$", text, re.MULTILINE)
        title = match.group(1).strip() if match else path.stem
        docs.append(Document(doc_id=path.name, title=title, text=text))
    return docs


def _sections(text: str) -> list[tuple[str, int, int]]:
    """Return (heading, body_start, body_end) for each section of a markdown doc."""
    headings = list(_HEADING.finditer(text))
    if not headings:
        return [("", 0, len(text))]
    sections = []
    if headings[0].start() > 0 and text[: headings[0].start()].strip():
        sections.append(("", 0, headings[0].start()))
    for i, h in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        sections.append((h.group(2).strip(), h.end(), end))
    return sections


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans = []
    for m in _SENTENCE.finditer(text, start, end):
        s, e = m.start(), m.end()
        # trim whitespace so spans point at real content
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
    return spans


def _split_long(span: tuple[int, int], size: int) -> list[tuple[int, int]]:
    s, e = span
    return [(i, min(i + size, e)) for i in range(s, e, size)]


def chunk_document(doc: Document, chunk_size: int = 450, overlap: int = 80) -> list[Chunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("require chunk_size > 0 and 0 <= overlap < chunk_size")

    chunks: list[Chunk] = []
    for heading, s_start, s_end in _sections(doc.text):
        spans: list[tuple[int, int]] = []
        for sp in _sentence_spans(doc.text, s_start, s_end):
            spans.extend(_split_long(sp, chunk_size) if sp[1] - sp[0] > chunk_size else [sp])
        if not spans:
            continue

        i = 0
        while i < len(spans):
            j = i
            # greedily pack sentences while the chunk stays within chunk_size
            while j + 1 < len(spans) and spans[j + 1][1] - spans[i][0] <= chunk_size:
                j += 1
            start, end = spans[i][0], spans[j][1]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks)}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=heading or doc.title,
                    text=doc.text[start:end],
                    start=start,
                    end=end,
                )
            )
            if j + 1 >= len(spans):
                break
            # step back so trailing sentences (<= overlap chars) are repeated in the next chunk
            nxt = j + 1
            while nxt - 1 > i and spans[j][1] - spans[nxt - 1][0] <= overlap:
                nxt -= 1
            # only overlap if the next chunk can still add the next unseen sentence
            if spans[j + 1][1] - spans[nxt][0] > chunk_size:
                nxt = j + 1
            i = nxt
    return chunks


def chunk_corpus(docs: list[Document], chunk_size: int = 450, overlap: int = 80) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, chunk_size, overlap)]
