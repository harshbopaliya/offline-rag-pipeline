"""Evaluation harness.

Retrieval quality : Recall@k (gold document in top-k), MRR, per retrieval mode.
Answer quality    : accuracy (expected fact present), citation accuracy (gold doc cited),
                    abstention on unanswerable questions, false-refusal rate, latency.
Baseline vs RAG   : the same questions answered with and without retrieval (phase 1).
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from .pipeline import RAGAnswer, RAGPipeline


@dataclass
class EvalItem:
    id: str
    question: str
    gold_doc: str | None
    answer: str | None

    @property
    def answerable(self) -> bool:
        return self.gold_doc is not None


def load_eval_set(path: Path) -> list[EvalItem]:
    with open(path, encoding="utf-8") as f:
        return [EvalItem(**json.loads(line)) for line in f if line.strip()]


_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def _norm(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())  # 9,000 -> 9000
    text = re.sub(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", lambda m: _NUMBER_WORDS[m.group(1)], text)
    return re.sub(r"[\s,]+", " ", text).strip()


def contains_answer(prediction: str, expected: str) -> bool:
    """Expected fact appears as a whole phrase ("4" must not match inside "40")."""
    return re.search(rf"(?<!\w){re.escape(_norm(expected))}(?!\w)", _norm(prediction)) is not None


# ---- retrieval -----------------------------------------------------------------------
def evaluate_retrieval(
    pipeline: RAGPipeline, items: list[EvalItem], ks: tuple[int, ...] = (1, 3, 5), mode: str | None = None
) -> dict:
    answerable = [it for it in items if it.answerable]
    max_k = max(ks)
    hits = {k: 0 for k in ks}
    reciprocal_ranks = []
    misses = []
    for it in answerable:
        docs = [r.chunk.doc_id for r in pipeline.retrieve(it.question, k=max_k, mode=mode)]
        rank = docs.index(it.gold_doc) + 1 if it.gold_doc in docs else None
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        for k in ks:
            hits[k] += bool(rank and rank <= k)
        if rank != 1:
            misses.append({"id": it.id, "question": it.question, "gold": it.gold_doc, "got": docs[:3]})
    n = len(answerable) or 1
    return {
        "mode": mode or pipeline.settings.retrieval_mode,
        "n": len(answerable),
        **{f"recall@{k}": round(hits[k] / n, 4) for k in ks},
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "misses": misses,
    }


# ---- answers -------------------------------------------------------------------------
def score_answers(items: list[EvalItem], answers: list[RAGAnswer]) -> dict:
    ans_items = [(it, a) for it, a in zip(items, answers, strict=False) if it.answerable]
    unans = [(it, a) for it, a in zip(items, answers, strict=False) if not it.answerable]

    correct = sum(contains_answer(a.answer, it.answer or "") for it, a in ans_items)
    cited_gold = sum(any(c["doc_id"] == it.gold_doc for c in a.citations) for it, a in ans_items)
    false_refusals = sum(a.refused for _, a in ans_items)
    abstained = sum(a.refused for _, a in unans)
    latencies = [a.timings_ms.get("total", 0.0) for a in answers]
    grounded = [a.groundedness for a in answers if a.groundedness is not None]

    na, nu = len(ans_items) or 1, len(unans) or 1
    return {
        "answerable": len(ans_items),
        "unanswerable": len(unans),
        "answer_accuracy": round(correct / na, 4),
        "citation_accuracy": round(cited_gold / na, 4),
        "false_refusal_rate": round(false_refusals / na, 4),
        "abstention_rate": round(abstained / nu, 4),
        "mean_groundedness": round(statistics.fmean(grounded), 4) if grounded else None,
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else None,
        "latency_max_ms": round(max(latencies), 1) if latencies else None,
    }


def evaluate_answers(pipeline: RAGPipeline, items: list[EvalItem], naive: bool = False) -> dict:
    answers = [pipeline.answer_naive(it.question) if naive else pipeline.answer(it.question) for it in items]
    report = score_answers(items, answers)
    report["mode"] = "naive" if naive else "rag"
    report["examples"] = [
        {"id": it.id, "question": it.question, "expected": it.answer, "answer": a.answer, "refused": a.refused}
        for it, a in list(zip(items, answers, strict=False))[:5]
    ]
    return report


def run_full_eval(pipeline: RAGPipeline, items: list[EvalItem], include_answers: bool = True) -> dict:
    report: dict = {
        "retrieval": [evaluate_retrieval(pipeline, items, mode=m) for m in ("bm25", "dense", "hybrid")],
        "config": pipeline.stats(),
    }
    if include_answers:
        report["naive"] = evaluate_answers(pipeline, items, naive=True)
        report["rag"] = evaluate_answers(pipeline, items)
    return report


def to_markdown(report: dict) -> str:
    lines = ["# Evaluation report", "", "## Retrieval", "",
             "| mode | recall@1 | recall@3 | recall@5 | MRR |", "|---|---|---|---|---|"]
    for r in report["retrieval"]:
        lines.append(f"| {r['mode']} | {r['recall@1']:.2f} | {r['recall@3']:.2f} | {r['recall@5']:.2f} | {r['mrr']:.2f} |")
    if "rag" in report:
        lines += ["", "## Answers: naive baseline vs RAG", "",
                  "| metric | naive (no retrieval) | RAG |", "|---|---|---|"]
        for key in ("answer_accuracy", "citation_accuracy", "abstention_rate",
                    "false_refusal_rate", "mean_groundedness", "latency_p50_ms"):
            nv, rv = report["naive"].get(key), report["rag"].get(key)
            lines.append(f"| {key} | {nv if nv is not None else '-'} | {rv if rv is not None else '-'} |")
    lines += ["", f"Config: `{json.dumps(report['config'])}`", ""]
    return "\n".join(lines)
