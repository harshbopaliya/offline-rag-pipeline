# Evaluation report

## Retrieval

| mode | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|
| bm25 | 1.00 | 1.00 | 1.00 | 1.00 |
| dense | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid | 1.00 | 1.00 | 1.00 | 1.00 |

## Answers: naive baseline vs RAG

| metric | naive (no retrieval) | RAG |
|---|---|---|
| answer_accuracy | 0.0 | 0.8485 |
| citation_accuracy | 0.0 | 0.9697 |
| abstention_rate | 0.0 | 0.6667 |
| false_refusal_rate | 0.0 | 0.0 |
| mean_groundedness | - | 0.9324 |
| latency_p50_ms | 3634.1 | 3406.2 |

Config: `{"chunks": 36, "documents": 10, "embedder": "sentence-transformers/all-MiniLM-L6-v2", "generator": "HuggingFaceTB/SmolLM2-360M-Instruct", "retrieval_mode": "hybrid", "top_k": 4}`
