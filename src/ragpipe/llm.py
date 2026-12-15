"""Generator backends behind one small interface.

- LocalGenerator      — bundled tiny instruct model (SmolLM2-360M) on CPU via transformers.
                        Loaded once, greedy decoding, token streaming. Fully offline.
- ClaudeGenerator     — optional hosted backend through the Anthropic API.
- ExtractiveGenerator — no LLM: returns the best-supported source sentence. Deterministic,
                        used in tests/CI and as the fallback when an answer is ungrounded.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Protocol

from .guardrails import content_tokens
from .prompt import Source


class Generator(Protocol):
    name: str

    def count_tokens(self, text: str) -> int: ...

    def stream(self, system: str, user: str, max_new_tokens: int) -> Iterator[str]: ...


def generate(gen: Generator, system: str, user: str, max_new_tokens: int) -> str:
    return "".join(gen.stream(system, user, max_new_tokens)).strip()


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LocalGenerator:
    def __init__(self, model_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name
        self._torch = torch
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.model.eval()
        self._lock = threading.Lock()  # one generation at a time on a CPU box

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def stream(self, system: str, user: str, max_new_tokens: int) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        def run() -> None:
            with self._lock, self._torch.inference_mode():
                self.model.generate(**kwargs)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        yield from streamer
        thread.join()


class ClaudeGenerator:
    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic

        self.name = model
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    def count_tokens(self, text: str) -> int:
        return _approx_tokens(text)  # budget estimate only; avoids an API call per chunk

    def stream(self, system: str, user: str, max_new_tokens: int) -> Iterator[str]:
        with self._client.messages.stream(
            model=self.name,
            max_tokens=max(1024, max_new_tokens),
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},  # short grounded QA: low effort is enough
        ) as stream:
            yield from stream.text_stream


class ExtractiveGenerator:
    """Pick the source sentence that best covers the question's content words."""

    name = "extractive"

    def __init__(self) -> None:
        self.sources: list[Source] = []

    def count_tokens(self, text: str) -> int:
        return _approx_tokens(text)

    def best_sentence(self, question: str, sources: list[Source]) -> tuple[str, int] | None:
        import re

        q = set(content_tokens(question))
        best: tuple[float, str, int] | None = None
        for src in sources:
            for sent in re.split(r"(?<=[.!?])\s+", src.text):
                toks = set(content_tokens(sent))
                if not toks:
                    continue
                score = len(q & toks) / (len(q) or 1) + 0.01 * (1.0 / src.number)
                if best is None or score > best[0]:
                    best = (score, sent.strip(), src.number)
        return (best[1], best[2]) if best and best[0] > 0.01 else None

    def answer(self, question: str, sources: list[Source]) -> str:
        from .guardrails import REFUSAL_TEXT

        hit = self.best_sentence(question, sources)
        return f"{hit[0]} [{hit[1]}]" if hit else REFUSAL_TEXT

    def stream(self, system: str, user: str, max_new_tokens: int) -> Iterator[str]:
        # The pipeline calls .answer() directly; streaming the prompt back is meaningless.
        raise NotImplementedError("ExtractiveGenerator is driven via answer()")


def build_generator(backend: str, local_model: str, claude_model: str) -> Generator:
    if backend == "local":
        return LocalGenerator(local_model)
    if backend == "claude":
        return ClaudeGenerator(claude_model)
    if backend == "extractive":
        return ExtractiveGenerator()
    raise ValueError(f"unknown llm backend: {backend}")
