"""Command line: `ragpipe ingest | ask | search | eval | serve`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import get_settings
from .pipeline import RAGPipeline


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragpipe", description="Offline RAG pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="chunk, embed and index the corpus")

    p_ask = sub.add_parser("ask", help="answer a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--naive", action="store_true", help="no retrieval (phase-1 baseline)")
    p_ask.add_argument("--json", action="store_true", help="print the full answer object")

    p_search = sub.add_parser("search", help="show retrieved chunks")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument("--mode", choices=["dense", "bm25", "hybrid"])

    p_eval = sub.add_parser("eval", help="run the evaluation harness")
    p_eval.add_argument("--retrieval-only", action="store_true")
    p_eval.add_argument("--out", type=Path, default=Path("reports"))

    p_serve = sub.add_parser("serve", help="run the HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("ragpipe.api:app", host=args.host, port=args.port)
        return 0

    pipeline = RAGPipeline()

    if args.cmd == "ingest":
        _print_json(pipeline.ingest())
    elif args.cmd == "search":
        for r in pipeline.retrieve(args.query, args.k, args.mode):
            print(f"#{r.rank} dense={r.dense_score:.3f} bm25={r.bm25_score:.2f}  {r.chunk.chunk_id}")
            print(f"    {r.chunk.text[:160]!r}")
    elif args.cmd == "ask":
        out = pipeline.answer_naive(args.question) if args.naive else pipeline.answer(args.question)
        if args.json:
            _print_json(out.to_dict())
        else:
            print(out.answer)
            for c in out.citations:
                print(f"  [{c['source']}] {c['doc_id']} > {c['section']} (chars {c['start']}-{c['end']})")
            if out.refused:
                print(f"  (refused: {out.refusal_reason})")
            if out.flags:
                print(f"  flags: {', '.join(out.flags)}")
    elif args.cmd == "eval":
        from .evaluation import load_eval_set, run_full_eval, to_markdown

        items = load_eval_set(get_settings().eval_file)
        report = run_full_eval(pipeline, items, include_answers=not args.retrieval_only)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        md = to_markdown(report)
        (args.out / "eval_report.md").write_text(md, encoding="utf-8")
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
