FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# CPU-only torch keeps the image ~1.5 GB smaller than the CUDA build
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[models]"

COPY data ./data

# Bake the embedding model and the tiny LLM into the image, then build the index,
# so the container runs fully offline.
RUN python -c "from ragpipe.pipeline import RAGPipeline; p = RAGPipeline(); print(p.ingest()); p.generator"

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RUN useradd --create-home app && chown -R app /app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "ragpipe.api:app", "--host", "0.0.0.0", "--port", "8000"]
