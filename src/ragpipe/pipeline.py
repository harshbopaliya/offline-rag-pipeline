"""The RAG pipeline: guard -> retrieve -> gate -> assemble -> generate -> verify -> cite."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from .chunking import chunk_corpus, load_documents
from .config import Settings, get_settings
from .embeddings import Embedder, build_embedder
from .guardrails import (
    REFUSAL_TEXT,
    check_output,
    check_question,
    is_refusal,
    passes_relevance_gate,
)
from .index import Retrieved, VectorIndex
from .llm import ExtractiveGenerator, Generator, build_generator, generate
from .prompt import NAIVE_SYSTEM_PROMPT, AssembledPrompt, assemble_prompt


@dataclass
class RAGAnswer:
    question: str
    answer: str
    mode: str  # "rag" or "naive"
    backend: str
    refused: bool = False
    refusal_reason: str | None = None
    citations: list[dict] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    groundedness: float | None = None
    flags: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    timings_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
    ):
        self.settings = settings or get_settings()
        self._embedder = embedder
        self._generator = generator
        self._index: VectorIndex | None = None
        self._extractive = ExtractiveGenerator()

    # ---- lazy components ----------------------------------------------------------
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            s = self.settings
            self._embedder = build_embedder(s.embedder, s.embed_model)
        return self._embedder

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            s = self.settings
            self._generator = build_generator(s.llm_backend, s.llm_model, s.claude_model)
        return self._generator

    @property
    def index(self) -> VectorIndex:
        if self._index is None:
            meta = self.settings.index_dir / "meta.json"
            if meta.exists():
                try:
                    self._index = VectorIndex.load(self.settings.index_dir, self.embedder.name)
                except ValueError:  # embedder changed since last ingest -> rebuild
                    self.ingest()
            else:
                self.ingest()
        assert self._index is not None
        return self._index

    # ---- phase 2: ingest ----------------------------------------------------------
    def ingest(self) -> dict:
        t0 = time.perf_counter()
        s = self.settings
        docs = load_documents(s.corpus_dir)
        chunks = chunk_corpus(docs, s.chunk_size, s.chunk_overlap)
        t_chunk = _ms(t0)
        self._index = VectorIndex.build(chunks, self.embedder)
        self._index.save(s.index_dir)
        return {
            "documents": len(docs),
            "chunks": len(chunks),
            "embedder": self.embedder.name,
            "dim": int(self._index.vectors.shape[1]) if chunks else 0,
            "chunk_ms": t_chunk,
            "total_ms": _ms(t0),
        }

    # ---- phase 3: retrieve --------------------------------------------------------
    def retrieve(self, question: str, k: int | None = None, mode: str | None = None) -> list[Retrieved]:
        qvec = self.embedder.embed([question])[0]
        return self.index.search(
            question, qvec, k or self.settings.top_k, mode or self.settings.retrieval_mode
        )

    # ---- phase 1: naive baseline (no retrieval) -----------------------------------
    def answer_naive(self, question: str) -> RAGAnswer:
        t0 = time.perf_counter()
        gen = self.generator
        if isinstance(gen, ExtractiveGenerator):
            text = REFUSAL_TEXT  # nothing to extract from without retrieval
        else:
            text = generate(gen, NAIVE_SYSTEM_PROMPT, question, self.settings.max_new_tokens)
        return RAGAnswer(
            question=question,
            answer=text,
            mode="naive",
            backend=gen.name,
            timings_ms={"generate": _ms(t0), "total": _ms(t0)},
        )

    # ---- phase 3+4: full RAG with guardrails --------------------------------------
    def _prepare(
        self, question: str, k: int | None, timings: dict
    ) -> RAGAnswer | tuple[list[Retrieved], AssembledPrompt]:
        s = self.settings
        decision = check_question(question, s.max_question_chars)
        if not decision.allowed:
            return self._refuse(question, decision.reason or "blocked", [], timings)

        t = time.perf_counter()
        retrieved = self.retrieve(question, k)
        timings["retrieve"] = _ms(t)

        best = max((r.dense_score for r in retrieved), default=0.0)
        if not passes_relevance_gate(best, s.min_relevance):
            return self._refuse(question, "low_relevance", retrieved, timings)

        t = time.perf_counter()
        prompt = assemble_prompt(
            question, retrieved, s.context_token_budget, self.generator.count_tokens
        )
        timings["assemble"] = _ms(t)
        return retrieved, prompt

    def _refuse(
        self, question: str, reason: str, retrieved: list[Retrieved], timings: dict
    ) -> RAGAnswer:
        return RAGAnswer(
            question=question,
            answer=REFUSAL_TEXT,
            mode="rag",
            backend=self.generator.name,
            refused=True,
            refusal_reason=reason,
            retrieved=[r.to_dict() for r in retrieved],
            timings_ms=timings,
        )

    def _raw_answer(self, question: str, prompt: AssembledPrompt) -> str:
        gen = self.generator
        if isinstance(gen, ExtractiveGenerator):
            return gen.answer(question, prompt.sources)
        return generate(gen, prompt.system, prompt.user, self.settings.max_new_tokens)

    def _finalize(
        self,
        question: str,
        raw: str,
        retrieved: list[Retrieved],
        prompt: AssembledPrompt,
        timings: dict,
    ) -> RAGAnswer:
        flags: list[str] = []
        if prompt.truncated:
            flags.append("context_truncated")
        if any(src.sanitized for src in prompt.sources):
            flags.append("context_injection_stripped")

        answer = raw.strip() or REFUSAL_TEXT
        if is_refusal(answer):
            out = self._refuse(question, "model_abstained", retrieved, timings)
            out.flags, out.prompt_tokens = flags, prompt.prompt_tokens
            return out

        source_texts = [src.text for src in prompt.sources]
        check = check_output(answer, source_texts)
        if check.invalid_citations:
            flags.append("invalid_citations_removed")
        if check.groundedness < self.settings.min_groundedness:
            # the model drifted from its sources: fall back to a verbatim extractive answer
            flags.append("ungrounded_answer_replaced")
            answer = self._extractive.answer(question, prompt.sources)
            check = check_output(answer, source_texts)

        by_number = {src.number: src for src in prompt.sources}
        citations = []
        for n in check.cited_sources:
            src = by_number[n]
            c = src.retrieved.chunk
            citations.append(
                {
                    "source": n,
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "start": c.start,
                    "end": c.end,
                    "snippet": src.text[:240],
                }
            )

        return RAGAnswer(
            question=question,
            answer=answer,
            mode="rag",
            backend=self.generator.name,
            citations=citations,
            retrieved=[r.to_dict() for r in retrieved],
            groundedness=check.groundedness,
            flags=flags,
            prompt_tokens=prompt.prompt_tokens,
            timings_ms=timings,
        )

    def answer(self, question: str, k: int | None = None) -> RAGAnswer:
        t0 = time.perf_counter()
        timings: dict = {}
        prepared = self._prepare(question, k, timings)
        if isinstance(prepared, RAGAnswer):
            prepared.timings_ms["total"] = _ms(t0)
            return prepared
        retrieved, prompt = prepared

        t = time.perf_counter()
        raw = self._raw_answer(question, prompt)
        timings["generate"] = _ms(t)

        out = self._finalize(question, raw, retrieved, prompt, timings)
        out.timings_ms["total"] = _ms(t0)
        return out

    def stream_answer(self, question: str, k: int | None = None) -> Iterator[dict]:
        """Yield {"type": "sources"|"token"|"final", ...} events for SSE."""
        t0 = time.perf_counter()
        timings: dict = {}
        prepared = self._prepare(question, k, timings)
        if isinstance(prepared, RAGAnswer):
            prepared.timings_ms["total"] = _ms(t0)
            yield {"type": "final", "answer": prepared.to_dict()}
            return
        retrieved, prompt = prepared
        yield {
            "type": "sources",
            "sources": [
                {"source": s.number, "doc_id": s.retrieved.chunk.doc_id, "section": s.retrieved.chunk.section}
                for s in prompt.sources
            ],
        }

        t = time.perf_counter()
        gen = self.generator
        if isinstance(gen, ExtractiveGenerator):
            raw = gen.answer(question, prompt.sources)
            yield {"type": "token", "text": raw}
        else:
            parts = []
            for piece in gen.stream(prompt.system, prompt.user, self.settings.max_new_tokens):
                parts.append(piece)
                if "ttft" not in timings and piece:
                    timings["ttft"] = _ms(t)
                yield {"type": "token", "text": piece}
            raw = "".join(parts)
        timings["generate"] = _ms(t)

        out = self._finalize(question, raw, retrieved, prompt, timings)
        out.timings_ms["total"] = _ms(t0)
        yield {"type": "final", "answer": out.to_dict()}

    def stats(self) -> dict:
        idx = self.index
        return {
            "chunks": len(idx),
            "documents": len({c.doc_id for c in idx.chunks}),
            "embedder": idx.embedder_name,
            "generator": self.settings.llm_model
            if self.settings.llm_backend == "local"
            else self.settings.llm_backend,
            "retrieval_mode": self.settings.retrieval_mode,
            "top_k": self.settings.top_k,
        }
