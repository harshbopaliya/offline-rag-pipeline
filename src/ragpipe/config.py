"""Runtime configuration, overridable with RAG_* environment variables or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Paths
    corpus_dir: Path = PROJECT_ROOT / "data" / "corpus"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    eval_file: Path = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"

    # Chunking (characters). Sections are split on markdown headings first.
    chunk_size: int = 450
    chunk_overlap: int = 80

    # Embeddings: "st" = sentence-transformers (real), "hashing" = dependency-free (tests/CI)
    embedder: Literal["st", "hashing"] = "st"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Retrieval
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    top_k: int = 4
    # Refuse when the best dense cosine score is below this (out-of-domain question).
    # Calibrated on MiniLM: answerable eval questions score >= 0.41, off-topic ones <= 0.10.
    min_relevance: float = 0.30

    # Prompt assembly
    context_token_budget: int = 700

    # Generation: "local" = bundled tiny HF model, "claude" = Anthropic API, "extractive" = no LLM
    llm_backend: Literal["local", "claude", "extractive"] = "local"
    llm_model: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    claude_model: str = "claude-opus-5-5"
    max_new_tokens: int = 128

    # Guardrails
    max_question_chars: int = 500
    min_groundedness: float = 0.6


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
