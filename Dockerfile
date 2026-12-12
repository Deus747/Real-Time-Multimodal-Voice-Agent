# Real-Time Multimodal Voice Agent - GPU container (CUDA 13.0 + cuDNN 9 for onnxruntime-gpu 1.32)
FROM nvidia/cuda:13.0.3-cudnn-runtime-ubuntu24.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    MODELS_DIR=/app/models \
    HF_HOME=/app/models/hf_cache \
    HUGGINGFACE_HUB_CACHE=/app/models/hf_cache/hub \
    TRANSFORMERS_CACHE=/app/models/hf_cache/transformers \
    TORCH_HOME=/app/models/torch_cache \
    XDG_CACHE_HOME=/app/models/cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsndfile1 \
    espeak-ng \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv && \
    pip install --no-cache-dir --upgrade pip

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY config /app/config
COPY backend /app/backend
COPY frontend /app/frontend
COPY scripts /app/scripts
COPY benchmarks /app/benchmarks

RUN mkdir -p /app/models/hf_cache /app/models/torch_cache /app/models/cache /app/benchmarks/results

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
