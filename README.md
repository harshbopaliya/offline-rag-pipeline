# Offline RAG Pipeline for a Tiny LLM

A fully offline, CPU-only **Retrieval-Augmented Generation** pipeline: chunk → embed → index →
retrieve → assemble a context-bounded prompt → generate with a tiny local LLM → verify and cite.
It ships with guardrails and an evaluation harness that measures retrieval and answer quality,
and compares RAG against a no-retrieval baseline.

Built to the brief of the *Retrieval-Augmented Pipeline for a Tiny LLM* project
(phase 1 naive baseline → phase 2 ingest → phase 3 retrieve & generate & measure → phase 4 guardrails).

```mermaid
flowchart LR
    Q[question] --> IG{input guard}
    IG -- injection / empty --> R[refuse]
    IG --> E[embed query]
    E --> H[hybrid search<br/>dense cosine + BM25<br/>Reciprocal Rank Fusion]
    H --> G{relevance gate<br/>top cosine ≥ τ}
    G -- below τ --> R
    G --> A[assemble prompt<br/>token budget · dedupe ·<br/>strip injected text]
    A --> L[tiny LLM<br/>SmolLM2-360M, CPU]
    L --> O{output guard<br/>groundedness · citations}
    O -- ungrounded --> X[extractive fallback]
    O --> C[answer + citations<br/>doc · section · char span]
    X --> C
    subgraph ingest [ingest, once]
      D[markdown docs] --> K[heading-aware chunks<br/>with overlap + offsets] --> V[MiniLM embeddings] --> I[(in-memory index<br/>.npy + JSONL)]
    end
    I -.-> H
```

## What it does

| Stage | Implementation | Why it matters |
|---|---|---|
| **Chunking** | Splits on markdown headings, then packs whole sentences up to 450 chars with an 80-char overlap. Every chunk keeps `doc_id`, section and **character offsets**. | Sections never mix topics; offsets give exact provenance. |
| **Embedding** | `all-MiniLM-L6-v2` (384-d) via sentence-transformers, L2-normalised. Each chunk is embedded with a contextual header (`title > section`). | Header text lets "What's the sick leave policy?" match a chunk whose body never says "policy". |
| **Index** | Normalised numpy matrix; top-k via `argpartition` (O(n)); persisted as `.npy` + JSONL with the embedder name, so a model change forces a re-index. | No vector DB to run, and it's fast enough for corpora up to ~10⁵ chunks. |
| **Retrieval** | Dense, BM25 or **hybrid** (Reciprocal Rank Fusion, k=60). | BM25 catches exact identifiers (`fleet-telemetry-v3`, `X-Lumora-Key`) that embeddings blur. |
| **Prompt assembly** | Adds sources in rank order until the **token budget** is spent (counted with the LLM's own tokenizer), skips overlapping chunks, and truncates an oversized top source. | Tiny models have small context windows; going over the budget silently degrades answers. |
| **Generation** | `SmolLM2-360M-Instruct` on CPU: loaded once, greedy decoding, token streaming over SSE. Pluggable: `claude` (Anthropic API) or `extractive` (no LLM). | Same pipeline runs offline, hosted, or in CI without any model. |
| **Guardrails** | Input guard (prompt-injection patterns, length) · context guard (strips instructions hidden in documents) · **relevance gate** (refuse when the top cosine is below τ) · output guard (groundedness score, invalid-citation removal, per-sentence attribution, extractive fallback when ungrounded). | The model says "I don't know" instead of making up an answer. |
| **Evaluation** | Recall@1/3/5 and MRR per retrieval mode; answer accuracy, citation accuracy, abstention on unanswerable questions, false-refusal rate, groundedness, latency, all **naive vs RAG**. | Turns "seems to work" into numbers you can regress against in CI. |

## Results

Measured on CPU with `ragpipe eval`: 36 questions (33 answerable, 3 unanswerable),
MiniLM-L6 embeddings, SmolLM2-360M-Instruct, hybrid retrieval, top-k = 4.

| Metric | Naive (no retrieval) | **RAG** |
|---|---|---|
| Answer accuracy (expected fact in answer) | 0.00 | **0.85** |
| Citation accuracy (gold doc cited) | 0.00 | **0.97** |
| Groundedness (answer words found in cited sources) | – | **0.93** |
| False refusals on answerable questions | 0.00 | **0.00** |
| Abstention on unanswerable questions | 0.00 | 0.67 |
| p50 latency (CPU) | 3.6 s | 3.4 s |

Without retrieval the model makes things up with confidence. It says the Kestrel K2 flies for
"10 minutes" (it's 47) and that the company was founded by a "Dr. Elara Vex". With RAG it answers
*"The flight time of the Kestrel K2 drone is 47 minutes"* and cites `01_company_overview.md › Products`.

Retrieval reaches Recall@1 = 1.00 in BM25, dense and hybrid modes. **Be honest about that:** the
corpus is 10 topically distinct documents, so retrieval is easy. Answer quality is limited by the
360M generator, not by retrieval. The relevance gate (top cosine ≥ 0.30) refuses clearly off-topic
questions (FIFA: 0.07, a recipe: 0.10, while answerable questions score ≥ 0.41). It can't refuse
*"What is the stock price of Lumora Labs?"*: that question is on-topic (0.52) but has no answer in
the corpus, so refusing it depends on the model abstaining. Making the eval harder (near-duplicate
docs, multi-hop questions) is the obvious next step.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,dev]"

ragpipe ingest                                    # chunk + embed + index the bundled corpus
ragpipe ask "What is the flight time of the Kestrel K2?"
ragpipe ask "What is the flight time of the Kestrel K2?" --naive   # phase-1 baseline, no retrieval
ragpipe search "telemetry outage" --mode bm25
ragpipe eval                                       # writes reports/eval_report.{md,json}
ragpipe serve                                      # http://127.0.0.1:8000 (UI) and /docs (OpenAPI)
```

The first run downloads the two models (~80 MB embeddings, ~720 MB LLM) into the Hugging Face cache.
After that, everything runs offline.

**Docker** (models and index baked into the image, runs with no network):

```bash
docker build -t offline-rag .
docker run -p 8000:8000 offline-rag
```

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/health` | – | liveness |
| `GET` | `/stats` | – | chunk/doc counts, models, retrieval mode |
| `POST` | `/ingest` | – | rebuilds the index |
| `POST` | `/search` | `{query, k, mode?}` | ranked chunks with dense, BM25 and fused scores |
| `POST` | `/ask` | `{question, k?, mode: "rag" \| "naive"}` | answer, citations (doc, section, char span), groundedness, flags, timings |
| `POST` | `/ask/stream` | `{question, k?}` | Server-Sent Events: `sources` → `token`… → `final` |
| `GET` | `/` | – | browser UI for asking questions |

```json
{
  "answer": "The Kestrel K2 has a flight time of 47 minutes [1].",
  "citations": [{"source": 1, "doc_id": "01_company_overview.md", "section": "Products", "start": 393, "end": 571}],
  "groundedness": 1.0,
  "refused": false,
  "flags": [],
  "timings_ms": {"retrieve": 9.8, "assemble": 1.1, "generate": 2140.5, "total": 2152.0}
}
```

## Configuration

All settings are environment variables with the `RAG_` prefix (see `.env.example`):
`RAG_EMBEDDER` (`st` | `hashing`), `RAG_LLM_BACKEND` (`local` | `claude` | `extractive`),
`RAG_RETRIEVAL_MODE` (`dense` | `bm25` | `hybrid`), `RAG_TOP_K`, `RAG_MIN_RELEVANCE`,
`RAG_CONTEXT_TOKEN_BUDGET`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_LLM_MODEL`,
`RAG_EMBED_MODEL`, `RAG_CLAUDE_MODEL`, `RAG_MAX_NEW_TOKENS`.

Defaults: hybrid retrieval, top-k 4, relevance gate 0.30, a 700-token context budget, 450-character
chunks with an 80-character overlap. Settings can also come from a `.env` file in the project root.
The `claude` backend needs `ANTHROPIC_API_KEY` and the optional extra: `pip install -e ".[claude]"`.

## Tests

```bash
pytest            # fast suite: hashing embedder + extractive backend, no downloads (runs in CI)
pytest -m slow    # end-to-end with the real MiniLM embeddings and SmolLM2
```

CI runs lint and tests on Python 3.11/3.12, then a retrieval eval as a quality gate, and uploads the report.

## Project layout

```
src/ragpipe/
  chunking.py     heading-aware sentence chunker with offsets
  embeddings.py   sentence-transformers + hashing embedders
  index.py        in-memory vector index, BM25, RRF hybrid search, persistence
  prompt.py       token-budgeted context assembly
  llm.py          local tiny LLM / Claude / extractive generators
  guardrails.py   input, context, relevance and output guards
  pipeline.py     orchestration + streaming
  evaluation.py   retrieval and answer metrics, naive-vs-RAG report
  api.py, cli.py  FastAPI service and command line
  config.py       settings, read from RAG_* environment variables or .env
  static/         the browser UI served at /
data/corpus/      bundled knowledge base (fictional company, so the LLM can't know it)
data/eval/        33 answerable + 3 unanswerable questions with gold documents
data/index/       index written by `ragpipe ingest` (vectors.npy, chunks.jsonl, meta.json)
reports/          eval output from `ragpipe eval`
```

## Design notes and trade-offs

- **Why a fictional corpus?** Facts the model can't have seen during pre-training make the phase-1
  baseline fail visibly, so any improvement comes from retrieval, not memorisation.
- **Why gate on dense cosine but rank by RRF?** RRF scores are rank-based and not comparable across
  queries. The raw cosine of the best chunk is a stable "is anything here relevant?" signal.
- **Why post-hoc attribution?** A 360M model cites unreliably. Attribution compares each answer
  sentence with each source, so provenance doesn't depend on the model following formatting instructions.
- **Next steps:** cross-encoder re-ranking, query rewriting for multi-hop questions, an ANN index (HNSW)
  past ~10⁵ chunks, and an LLM-as-judge faithfulness metric.

## Limitations

- The corpus is 10 topically distinct documents, so the retrieval numbers above are a best case.
- Answer quality is limited by the 360M generator. Groundedness and citation checks catch many bad
  answers, but they are not a full faithfulness measure.
- The relevance gate catches off-topic questions. An on-topic question with no answer in the corpus
  (the Lumora Labs stock price question above) is refused only if the model abstains.
- The index is held in memory and rebuilt with `ragpipe ingest`. It is not a vector database.
- The evaluation set is small (36 questions), so the percentages should be read as indicative.

## License

MIT, as declared in `pyproject.toml`. The repository does not include a separate LICENSE file.
