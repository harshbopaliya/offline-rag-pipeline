"""Assemble a context-bounded prompt from retrieved chunks.

Sources are added in rank order until the token budget is spent, near-duplicate chunks
(overlapping spans of the same document) are skipped, and injection-style sentences are
stripped from the context first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .guardrails import REFUSAL_TEXT, sanitize_context
from .index import Retrieved

SYSTEM_PROMPT = (
    "You answer questions about a company using ONLY the numbered sources provided. "
    "Answer in one or two short sentences and cite the source number in brackets, like [1]. "
    f'If the sources do not contain the answer, reply exactly: "{REFUSAL_TEXT}"'
)

NAIVE_SYSTEM_PROMPT = "You are a helpful assistant. Answer the question in one or two short sentences."


@dataclass
class Source:
    number: int
    retrieved: Retrieved
    text: str  # sanitised (and possibly truncated) text actually shown to the model
    sanitized: bool


@dataclass
class AssembledPrompt:
    system: str
    user: str
    sources: list[Source]
    prompt_tokens: int
    truncated: bool


def _overlap_ratio(a: Retrieved, b: Retrieved) -> float:
    if a.chunk.doc_id != b.chunk.doc_id:
        return 0.0
    inter = min(a.chunk.end, b.chunk.end) - max(a.chunk.start, b.chunk.start)
    shorter = min(a.chunk.end - a.chunk.start, b.chunk.end - b.chunk.start) or 1
    return max(inter, 0) / shorter


def _format_source(n: int, r: Retrieved, text: str) -> str:
    return f"[{n}] ({r.chunk.title} > {r.chunk.section}) {text}"


def _render_user(question: str, blocks: list[str]) -> str:
    return "Sources:\n" + "\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


def assemble_prompt(
    question: str,
    retrieved: list[Retrieved],
    token_budget: int,
    count_tokens: Callable[[str], int],
    dedupe_threshold: float = 0.5,
) -> AssembledPrompt:
    overhead = count_tokens(SYSTEM_PROMPT) + count_tokens(_render_user(question, []))
    remaining = token_budget - overhead
    sources: list[Source] = []
    blocks: list[str] = []
    truncated = False

    for r in retrieved:
        if any(_overlap_ratio(r, s.retrieved) > dedupe_threshold for s in sources):
            continue
        text, flagged = sanitize_context(r.chunk.text)
        n = len(sources) + 1
        block = _format_source(n, r, text)
        cost = count_tokens(block) + 1
        if cost > remaining:
            truncated = True
            if sources:  # budget spent: stop adding lower-ranked sources
                break
            # the top source alone is too big: keep as many words as fit
            words = text.split()
            while words and count_tokens(_format_source(n, r, " ".join(words))) + 1 > remaining:
                words = words[: max(len(words) * 3 // 4, len(words) - 20)]
            if not words:
                break
            text = " ".join(words)
            block = _format_source(n, r, text)
            cost = count_tokens(block) + 1
        sources.append(Source(n, r, text, flagged))
        blocks.append(block)
        remaining -= cost

    user = _render_user(question, blocks)
    return AssembledPrompt(
        system=SYSTEM_PROMPT,
        user=user,
        sources=sources,
        prompt_tokens=count_tokens(SYSTEM_PROMPT) + count_tokens(user),
        truncated=truncated,
    )
