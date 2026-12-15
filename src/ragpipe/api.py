"""FastAPI service: ingest, search, ask (JSON or Server-Sent Events) and a tiny demo UI."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .pipeline import RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int | None = Field(None, ge=1, le=20)
    mode: Literal["rag", "naive"] = "rag"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=20)
    mode: Literal["dense", "bm25", "hybrid"] | None = None


def create_app(pipeline: RAGPipeline | None = None, warm: bool = True) -> FastAPI:
    state: dict = {"pipeline": pipeline}

    def get_pipeline() -> RAGPipeline:
        if state["pipeline"] is None:
            state["pipeline"] = RAGPipeline()
        return state["pipeline"]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if warm:  # load embedder, index and model once at start-up, not on first request
            p = get_pipeline()
            await run_in_threadpool(lambda: (p.index, p.generator))
        yield

    app = FastAPI(
        title="Offline RAG Pipeline",
        version="0.1.0",
        description="Chunk → embed → index → retrieve → assemble → generate with provenance.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> dict:
        return get_pipeline().stats()

    @app.post("/ingest")
    async def ingest() -> dict:
        return await run_in_threadpool(get_pipeline().ingest)

    @app.post("/search")
    async def search(req: SearchRequest) -> dict:
        p = get_pipeline()
        results = await run_in_threadpool(p.retrieve, req.query, req.k, req.mode)
        return {"query": req.query, "results": [r.to_dict() for r in results]}

    @app.post("/ask")
    async def ask(req: AskRequest) -> dict:
        p = get_pipeline()
        if req.mode == "naive":
            out = await run_in_threadpool(p.answer_naive, req.question)
        else:
            out = await run_in_threadpool(p.answer, req.question, req.k)
        return out.to_dict()

    @app.post("/ask/stream")
    async def ask_stream(req: AskRequest) -> StreamingResponse:
        if req.mode != "rag":
            raise HTTPException(400, "streaming is only available for mode=rag")
        p = get_pipeline()

        async def events():
            async for event in iterate_in_threadpool(p.stream_answer(req.question, req.k)):
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/", response_class=HTMLResponse)
    def ui() -> str:
        return files("ragpipe").joinpath("static/index.html").read_text(encoding="utf-8")

    return app


app = create_app()
