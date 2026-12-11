FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=/app/models \
    HF_HOME=/app/models/hf_cache \
    HUGGINGFACE_HUB_CACHE=/app/models/hf_cache/hub \
    TRANSFORMERS_CACHE=/app/models/hf_cache/transformers \
    TORCH_HOME=/app/models/torch_cache \
    XDG_CACHE_HOME=/app/models/cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    espeak-ng \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY config /app/config
COPY backend /app/backend
COPY frontend /app/frontend
COPY scripts /app/scripts
COPY benchmarks /app/benchmarks

RUN mkdir -p /app/models/hf_cache /app/models/torch_cache /app/models/cache /app/benchmarks/results

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
