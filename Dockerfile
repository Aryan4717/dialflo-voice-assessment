FROM python:3.12-slim-bookworm

# System dependencies: ffmpeg for audio decoding/resampling, libsndfile1 for audio I/O.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=300 PORT=8000 HF_HOME=/app/.cache/huggingface TORCH_HOME=/app/.cache/torch WHISPER_CACHE_DIR=/app/.cache/whisper HF_HUB_DISABLE_TELEMETRY=1 LANGUAGE_MODEL_SOURCE=small LANGUAGE_COMPUTE_TYPE=int8 INFERENCE_TIMEOUT_SECONDS=60

WORKDIR /app

# Create non-root runtime user and pre-create writable model cache directories
# so mounted Docker volumes inherit non-root ownership.
RUN groupadd --gid 10001 appuser && useradd --uid 10001 --gid 10001 --home-dir /app --shell /usr/sbin/nologin appuser && mkdir -p /app/.cache/huggingface /app/.cache/torch /app/.cache/whisper && chown -R 10001:10001 /app

# Install CPU-only PyTorch wheels and large scientific wheels in separate cached layers.
RUN pip install --no-cache-dir --retries 10 --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0
RUN pip install --no-cache-dir --retries 10 numpy==2.1.3 scipy==1.18.1
COPY requirements.txt ./
RUN pip install --no-cache-dir --retries 10 -r requirements.txt

# Copy only the FastAPI backend package.
COPY --chown=10001:10001 app ./app

USER 10001:10001

# Set --build-arg PRELOAD_MODELS=true to bake pretrained weights into the image
# for air-gapped or zero-cold-start deployments (default: false -> cached at runtime).
ARG PRELOAD_MODELS=false
RUN if [ "$PRELOAD_MODELS" = "true" ]; then python -c "from app.inference import Predictor; assert Predictor().load(), 'Model preload failed'"; fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/healthz', timeout=3)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
