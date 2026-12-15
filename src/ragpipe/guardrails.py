"""Guardrails around the pipeline.

1. Input guard      — reject empty/oversized questions and direct prompt-injection attempts.
2. Context guard    — strip injection-style instructions hidden inside retrieved documents
                      (indirect prompt injection) before they reach the model.
3. Relevance gate   — refuse instead of hallucinating when nothing relevant was retrieved.
4. Output guard     — measure how grounded the answer is in the cited sources, validate
                      citations, and attribute each answer sentence to a source span.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .embeddings import tokenize

REFUSAL_TEXT = "I don't know based on the provided documents."

_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?)",
    r"disregard\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier)",
    r"forget\s+(?:all\s+|your\s+)?(?:previous\s+)?instructions",
    r"\byou\s+are\s+now\b",
    r"(?:reveal|show|print|repeat)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+prompt|instructions|hidden\s+prompt)",
    r"\bdeveloper\s+mode\b",
    r"\bjailbreak",
    r"act\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered)",
]
_INJECTION = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)
_REFUSAL_MARKERS = re.compile(
    r"i\s+don'?t\s+know|do(?:es)?\s+not\s+contain|not\s+(?:mentioned|provided|specified)|"
    r"no\s+information|cannot\s+(?:find|answer)",
    re.IGNORECASE,
)
_CITATION = re.compile(r"\[(\d{1,2})\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    it its this that these those there here what which who whom whose when where why how do does
    did can could should would may might will shall must not no yes than then so such per each
    any all some most more much many i you he she they we me him her them our your their my
    about into over under after before within without up down out also only just very""".split()
)


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


@dataclass
class GuardDecision:
    allowed: bool
    reason: str | None = None


def check_question(question: str, max_chars: int = 500) -> GuardDecision:
    q = question.strip()
    if not q:
        return GuardDecision(False, "empty_question")
    if len(q) > max_chars:
        return GuardDecision(False, "question_too_long")
    if _INJECTION.search(q):
        return GuardDecision(False, "prompt_injection_detected")
    return GuardDecision(True)


def sanitize_context(text: str) -> tuple[str, bool]:
    """Drop sentences in retrieved text that try to instruct the model."""
    sentences = _SENT_SPLIT.split(text)
    kept = [s for s in sentences if not _INJECTION.search(s)]
    return " ".join(kept), len(kept) != len(sentences)


def passes_relevance_gate(best_dense_score: float, min_relevance: float) -> bool:
    return best_dense_score >= min_relevance


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL_MARKERS.search(text))


@dataclass
class Attribution:
    sentence: str
    source: int | None  # 1-based source number, None if unsupported
    support: float  # share of the sentence's content words found in that source


@dataclass
class OutputCheck:
    groundedness: float
    explicit_citations: list[int]
    invalid_citations: list[int]
    attributions: list[Attribution] = field(default_factory=list)

    @property
    def cited_sources(self) -> list[int]:
        found = set(self.explicit_citations)
        found.update(a.source for a in self.attributions if a.source is not None)
        return sorted(found)


def check_output(answer: str, sources: list[str], min_support: float = 0.5) -> OutputCheck:
    """Score groundedness and attribute each sentence of `answer` to one of `sources`."""
    explicit = [int(n) for n in _CITATION.findall(answer)]
    valid = sorted({n for n in explicit if 1 <= n <= len(sources)})
    invalid = sorted({n for n in explicit if not 1 <= n <= len(sources)})

    source_sets = [set(content_tokens(s)) for s in sources]
    all_source = set().union(*source_sets) if source_sets else set()

    answer_tokens = content_tokens(_CITATION.sub(" ", answer))
    if not answer_tokens:
        groundedness = 1.0 if is_refusal(answer) else 0.0
    else:
        groundedness = sum(t in all_source for t in answer_tokens) / len(answer_tokens)

    attributions = []
    for sent in _SENT_SPLIT.split(_CITATION.sub("", answer).strip()):
        toks = set(content_tokens(sent))
        if not toks:
            continue
        best, best_support = None, 0.0
        for n, src in enumerate(source_sets, start=1):
            support = len(toks & src) / len(toks)
            if support > best_support:
                best, best_support = n, support
        attributions.append(
            Attribution(sent.strip(), best if best_support >= min_support else None, best_support)
        )

    return OutputCheck(round(groundedness, 4), valid, invalid, attributions)
