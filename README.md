# Caller Attribute Inference

A FastAPI service that infers caller attributes (such as spoken language and gender) directly from raw voice audio—without prior caller metadata—returning a structured prediction, confidence score, and audio quality flag for real-time voice AI workflows.

> **Project Status:** Audio ingestion/quality assessment, MIT-licensed Whisper language identification, MIT-licensed ECAPA perceived vocal gender classification, WebSocket progressive streaming (`WS /ws/analyze`), React + Vite dashboard (`frontend/`), evaluation harness (`evaluation/`), and two-service Docker Compose deployment (`api` + `frontend`) are **implemented and verified**. `age_bracket` remains unimplemented (`"unknown"`, `0.0`).

---

## Implementation Status

| Component | Status | Notes |
| :--- | :--- | :--- |
| Python 3.12 & pinned dependency stack | **Implemented** | `requirements.txt` (FastAPI, Uvicorn, Pydantic, NumPy, SciPy, PyTorch 2.8, TorchAudio 2.8, faster-whisper 1.2.1, Safetensors 0.8, pytest, HTTPX) |
| Audio decoding & quality assessment (`app/audio.py`, `app/quality.py`) | **Implemented** | In-memory FFmpeg container decoding (`WAV`, `MP3`, `M4A`, `OGG`, `WebM/Opus`), SciPy polyphase resampling to 16 kHz mono, signal quality scoring |
| Primary feature: Language identification (`app/language.py`) | **Implemented** | faster-whisper `small` (MIT), canonical ISO-639 mapping, confidence/margin gating |
| Secondary feature: Gender classification (`app/gender.py`) | **Implemented** | `JaesungHuh/voice-gender-classifier` (`ECAPA_gender`, MIT), perceived vocal gender categories (`male`/`female`/`unknown`) |
| Age bracket classification | **Out of Scope / Unimplemented** | Always returns `{"prediction": "unknown", "confidence": 0.0}` |
| FastAPI endpoints (`app/main.py`, `app/models.py`) | **Implemented** | `GET /healthz`, `GET /readyz`, `POST /analyze`, `WS /ws/analyze`, strict Pydantic v2 contracts |
| Minimal frontend UI (`frontend/`) | **Implemented** | React 19 + TypeScript + Vite dashboard (drag-and-drop upload + microphone `MediaRecorder`) |
| Docker & Docker Compose (`Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`) | **Implemented** | Two-service Compose stack (`api` non-root `10001:10001` + `frontend` Nginx proxy), `model_cache` volume, ephemeral `/tmp` |
| Evaluation harness & report generator (`evaluation/`) | **Implemented** | `evaluation/scripts/run_evaluation.py` (Common Voice & VoxCeleb loaders + classification/calibration metrics; requires local dataset download) |

---

## Features

### Primary Feature: Language Identification (`app/language.py` — **Implemented**)
- **Model & License:** [OpenAI Whisper](https://github.com/openai/whisper) language detection via [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (`small` by default, **MIT**) running on CPU with `int8` on the first 30 seconds of 16 kHz mono waveforms decoded by FFmpeg. Override the size with `LANGUAGE_MODEL_SOURCE=tiny|base|small|medium`.
- **Confidence & Ambiguity Handling:** Uses Whisper's language probability in `[0.0, 1.0]`, normalizes legacy tags (`iw -> he`, `jw -> jv`), and gates uncertain/ambiguous predictions (`LANGUAGE_MIN_CONFIDENCE=0.45`, `LANGUAGE_MIN_MARGIN=0.05`) to `"unknown"` (`0.0`).

### Secondary Feature: Gender Classification (`app/gender.py` — **Implemented**)
- **Model & License:** [`JaesungHuh/voice-gender-classifier`](https://huggingface.co/JaesungHuh/voice-gender-classifier) (`ECAPA_gender` derived from `TaoRuijie/ECAPA-TDNN`, **MIT License**), ~61.9 MB public `model.safetensors` loaded once via `huggingface_hub.PyTorchModelHubMixin` + `safetensors==0.8.0` on CPU (`~38–48 ms` per clip) without paid APIs or `transformers`.
- **Input & Score Semantics:** Reuses the shared 16 kHz mono `float32` `AudioData` waveform (`[1, time]`) without re-decoding or resampling and converts 2 raw logits (`{0: "male", 1: "female"}`) via `softmax(logits, dim=-1)`. This value is an **uncalibrated softmax score**—not a calibrated probability or guarantee that the predicted category is correct.
- **Thresholds & Abstention:** Runs independently of language inference (`Predictor` isolates failures so one model failing never blocks the other), abstaining with `"unknown"` (`0.0`) below `GENDER_MIN_CONFIDENCE` (`0.60` on `good` audio), below `GENDER_DEGRADED_MIN_CONFIDENCE` (`0.75` on `degraded` audio), on `insufficient` audio, or on invalid/non-finite outputs.
- **Limitations & Dataset Bias:** Estimates **perceived vocal gender categories** from acoustic features trained on VoxCeleb2 (YouTube celebrity interviews skewed toward adult/English speech and binary labels). Vocal pitch and timbre vary across age, language, health, and microphone acoustics; predictions never represent a speaker's actual gender identity.

### Audio Ingestion & Quality Assessment (`app/audio.py`, `app/quality.py` — **Implemented**)
- Decodes uploaded audio (`WAV`, `MP3`, `M4A`, `OGG`, `WebM/Opus`, etc.) into a 16 kHz mono `float32` waveform via FFmpeg in-memory pipes (with ephemeral `0o600` temp-file fallback only when non-seekable container formats require it), scores signal quality (`good | degraded | insufficient`) using duration, speech activity, RMS/silence, clipping, SNR, and spectral flatness heuristics, and gracefully returns `"unknown"` (`0.0`) on invalid or insufficient uploads rather than crashing with HTTP 500.

---

## Technology Stack

| Tool | Role in This Project | Official Documentation |
| :--- | :--- | :--- |
| **Python 3.12** | Runtime aligned across local `.venv` and `Dockerfile` (`python:3.12-slim`) | [docs.python.org/3.12](https://docs.python.org/3.12/) |
| **FastAPI** (`0.115.5`) | Async HTTP/multipart API framework and OpenAPI schema generation | [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) |
| **Uvicorn** (`0.32.1`) | ASGI server running the FastAPI application | [www.uvicorn.org](https://www.uvicorn.org/) |
| **Pydantic** (`2.10.3`) | Request/response schema validation (`Attribute`, `AnalyzeResponse`) | [docs.pydantic.dev/latest](https://docs.pydantic.dev/latest/) |
| **FFmpeg** (system binary) | Decoding and resampling compressed/browser audio formats to 16 kHz mono PCM | [ffmpeg.org/documentation.html](https://ffmpeg.org/documentation.html) |
| **faster-whisper** (`1.2.1`) | CTranslate2 Whisper language detection on CPU (`int8`) | [github.com/SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) |
| **PyTorch & TorchAudio** (`2.8.0`) | Tensor runtime required by the MIT ECAPA gender classifier | [pytorch.org/docs/stable](https://pytorch.org/docs/stable/index.html) |
| **NumPy** (`2.1.3`) | In-memory waveform array manipulation | [numpy.org/doc/stable](https://numpy.org/doc/stable/) |
| **pytest** (`8.3.4`) | Automated test runner | [docs.pytest.org/en/stable](https://docs.pytest.org/en/stable/) |
| **HTTPX** (`0.28.1`) | HTTP client required by FastAPI's `TestClient` | [www.python-httpx.org](https://www.python-httpx.org/) |
| **Docker & Docker Compose** | Reproducible containerized deployment with public model caching | [docs.docker.com/compose](https://docs.docker.com/compose/) |

> **Dependency Compatibility Note:** `torch==2.8.0` and `torchaudio==2.8.0` remain pinned for the gender classifier to avoid `torchaudio >= 2.9` `torchcodec` binary coupling. Language identification uses `faster-whisper==1.2.1` and does not require SpeechBrain.

---

## Project Structure

```text
voice-attribute-assessment/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI entry point, lifespan preload, /healthz, /readyz, /analyze, /ws/analyze
│   ├── models.py        # Strict Pydantic v2 response contracts
│   ├── audio.py         # FFmpeg decoding, ephemeral M4A fallback, SciPy resampling, waveform normalization
│   ├── quality.py       # Lightweight NumPy signal quality scoring (good | degraded | insufficient)
│   ├── language.py      # Whisper language identification & unknown gating
│   ├── gender.py        # MIT-licensed ECAPA perceived vocal gender classification & unknown gating
│   ├── inference.py     # Predictor coordinating shared-waveform independent inference
│   └── streaming.py     # WebSocket chunk buffering, reordering, and non-overlapping progressive inference
├── frontend/            # React 19 + TypeScript + Vite dashboard + nginx.conf, Dockerfile & vercel.json
├── evaluation/          # Dataset loaders, metrics/calibration calculators, report formatter, metadata docs
├── tests/               # Backend pytest suite (154 tests across 11 modules)
├── samples/
│   └── README.md        # Instructions for sourcing local test audio (not shipped)
├── requirements.txt     # Pinned Python dependencies
├── Dockerfile           # python:3.12-slim-bookworm + ffmpeg + libsndfile1 + non-root appuser
├── docker-compose.yml   # Two-service Compose stack (api + frontend) with model_cache volume
├── vercel.json          # Optional Vercel build settings when the project root is the repo root
├── .dockerignore
├── .env.example         # Portable runtime & threshold environment variables (no credentials)
├── SETUP.md             # Assessment Gemini CLI gateway setup
└── README.md
```

---

## Local Setup

### 1. Python Environment Setup

Python **3.12** is required (aligned with `Dockerfile`). Older system Python versions such as Python 3.9 are **not compatible** with the pinned NumPy, PyTorch, TorchAudio, and Pydantic versions.

```bash
# Verify Python 3.12 is available (macOS Homebrew example: brew install python@3.12)
python3.12 --version

# Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. FFmpeg Installation & Verification

**FFmpeg** is a required system dependency (not installed via `pip`). On Debian/Ubuntu Linux, `libsndfile1` is also installed in the Docker image for audio I/O compatibility.

```bash
# macOS
brew install ffmpeg

# Debian / Ubuntu
sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1

# Verify FFmpeg is on PATH
ffmpeg -version
```

### 3. Dependency Installation

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip check
```

### 4. Environment Variables & Pretrained Model Weight Setup

No API keys, credentials, or machine-specific paths are required by the application. Public model weights will be downloaded from Hugging Face on startup/first load once `app/inference.py` is implemented.

Optional cache environment variables are documented in `.env.example`:

```dotenv
HF_HOME=.cache/huggingface
TORCH_HOME=.cache/torch
WHISPER_CACHE_DIR=.cache/whisper
HF_HUB_DISABLE_TELEMETRY=1
LANGUAGE_MODEL_SOURCE=small
LANGUAGE_COMPUTE_TYPE=int8
INFERENCE_TIMEOUT_SECONDS=60
```

If desired for local runs, copy `.env.example` to `.env` (`.env` is gitignored) or export those variables in your shell so downloaded weights are cached cleanly inside the workspace or a mounted volume.

---

## Running the Application

### Backend Startup

```bash
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Once running:
- Health check: `http://localhost:8000/healthz`
- Interactive OpenAPI docs: `http://localhost:8000/docs`

### Frontend Startup (`frontend/`)

```bash
cd frontend
cp .env.example .env   # sets VITE_API_BASE_URL=http://127.0.0.1:8000
npm install
npm run dev            # starts Vite dashboard on :5173
```

Frontend tests and production build:

```bash
cd frontend
npm run test:run
npm run build
```

---

## API Endpoints

### `GET /healthz` (**Implemented**)

Returns service liveness status:

```json
{ "ok": true }
```

### `POST /analyze` (**Implemented**)

Accepts a multipart file upload (`audio`, max 25 MB) and returns the `AnalyzeResponse` contract:

```json
{
  "contact_id": "550e8400-e29b-41d4-a716-446655440000",
  "gender":      { "prediction": "female", "confidence": 0.9851 },
  "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
  "language":    { "prediction": "en", "confidence": 1.0 },
  "processing_ms": 338,
  "audio_quality": "good"
}
```

Example request:

```bash
curl -X POST http://localhost:3000/analyze \
  -F "audio=@samples/sample.wav"
```

---

## Automated Tests

Tests use `pytest` (backend) and `vitest` (frontend).

```bash
# Run the full backend test suite (154 tests; runs offline when models are cached)
HF_HUB_OFFLINE=1 .venv/bin/pytest -q

# Run frontend unit tests & production build
cd frontend && npm run test:run && npm run build
```

---

## Known Limitations

- **Age bracket unimplemented:** `age_bracket` intentionally remains `{"prediction": "unknown", "confidence": 0.0}`.
- **Uncalibrated confidence scores:** Language scores are Whisper language probabilities and gender scores are softmax posteriors; neither is a statistically calibrated probability or a correctness guarantee.
- **Perceived vocal gender & dataset bias:** `JaesungHuh/voice-gender-classifier` estimates perceived vocal gender (`male`/`female`/`unknown`) from VoxCeleb2 celebrity interviews (adult, English-skewed speech) and never determines gender identity.
- **Short progressive chunks:** During streaming (`WS /ws/analyze`), very short early chunks (~1.0 s) can produce transient language misclassifications before stabilizing as more speech accumulates (e.g., 5.0 s).
- **Public evaluation corpora not bundled in git:** `evaluation/public_dataset/` is gitignored. A local Common Voice 22.0 test extract can live there for offline runs, but the audio is never committed. VoxCeleb remains optional and gated.

---

## Docker & Docker Compose

The application runs as two lightweight services over an isolated bridge network (`voice_net`) with zero unnecessary databases or queues:
- **`api`** (`Dockerfile`, `python:3.12-slim-bookworm`, non-root `10001:10001`, port `8000`): Runs FastAPI + FFmpeg + Whisper language detection + ECAPA Gender, persists only downloaded pretrained weights in `model_cache:/app/.cache`, and uses ephemeral `tmpfs` `/tmp` so uploaded caller audio is never stored on disk.
- **`frontend`** (`frontend/Dockerfile`, `node:22-alpine` -> `nginx:1.27-alpine`, port `3000`): Serves the built React/Vite dashboard and reverse-proxies `/analyze`, `/healthz`, `/readyz`, and `/ws/` to `http://api:8000` (waits on `api` via `depends_on: condition: service_healthy`).

```bash
# Build and start both backend and frontend services
docker compose up --build

# Or start in detached mode
docker compose up --build -d

# Inspect service health and logs
docker compose ps
docker compose logs -f api frontend

# Stop services cleanly (retains cached model weights in model_cache volume)
docker compose down

# Stop and also remove the cached model weights volume
docker compose down -v
```

Once running:
- Dashboard UI: `http://localhost:3000`
- Proxied API health & readiness: `http://localhost:3000/healthz` and `http://localhost:3000/readyz`
- Direct API docs: `http://localhost:8000/docs`

Optional build-time model preloading (for air-gapped / zero-cold-start images):
```bash
docker compose build --build-arg PRELOAD_MODELS=true api
```

---

## Production deploy: Vercel frontend + Railway backend

Use this split when the dashboard is hosted on Vercel and the FastAPI model service is hosted on Railway. Deploy Railway first, then point Vercel at the public API URL.

```text
Browser -> Vercel dashboard -> Railway POST /analyze
```

### 1. Railway backend

1. Create a Railway project from this GitHub repo.
2. Railway will detect the root `Dockerfile`. The container already listens on `0.0.0.0` and honors Railway's `PORT`.
3. Set service variables:

```dotenv
CORS_ORIGINS=https://your-app.vercel.app
HF_HOME=/app/.cache/huggingface
TORCH_HOME=/app/.cache/torch
WHISPER_CACHE_DIR=/app/.cache/whisper
HF_HUB_DISABLE_TELEMETRY=1
LANGUAGE_MODEL_SOURCE=small
LANGUAGE_COMPUTE_TYPE=int8
LANGUAGE_MIN_CONFIDENCE=0.45
LANGUAGE_MIN_MARGIN=0.05
INFERENCE_TIMEOUT_SECONDS=60
GENDER_MIN_CONFIDENCE=0.60
GENDER_DEGRADED_MIN_CONFIDENCE=0.75
RAILWAY_RUN_UID=0
RAILWAY_HEALTHCHECK_TIMEOUT_SEC=600
```

Replace the Vercel origin after the frontend is live. Add preview URLs too if needed, comma-separated.

4. Allocate at least 4 GB RAM. Whisper `small` plus the gender model need that headroom on CPU. First boot downloads Whisper `small` into the `/app/.cache` volume. `/readyz` stays 503 until that load finishes.
5. Attach a volume mounted at `/app/.cache` so downloaded weights survive restarts. `RAILWAY_RUN_UID=0` is required because the image runs as non-root and Railway volumes mount as root.
6. Generate a public domain, then set the health check path to `/readyz`. `/healthz` only proves the process is up; `/readyz` stays 503 until the models are loaded.
7. Confirm:

```bash
curl https://your-api.up.railway.app/healthz
curl https://your-api.up.railway.app/readyz
```

### 2. Vercel frontend

1. Import the same GitHub repo.
2. Preferred: set **Root Directory** to `frontend`. `frontend/vercel.json` already sets the Vite framework and SPA rewrite.
3. If you leave the project root as the repo root, the root `vercel.json` builds `frontend/` and publishes `frontend/dist`.
4. Set this environment variable before the first build:

```dotenv
VITE_API_BASE_URL=https://your-api.up.railway.app
```

No trailing slash. Vite bakes this value in at build time, so changing it later requires a redeploy.

5. After Vercel gives you `https://your-app.vercel.app`, put that exact origin into Railway `CORS_ORIGINS` and redeploy the API if needed.

### 3. Verify

Open the Vercel URL, upload a clip, and analyze. The browser should call `POST https://your-api.up.railway.app/analyze`.

- CORS error: `CORS_ORIGINS` does not match the Vercel origin.
- Frontend calls `/analyze` on the Vercel domain: `VITE_API_BASE_URL` was missing during the Vercel build.
- `/readyz` stays 503: models are still downloading or failed to load. Check Railway logs and Hugging Face egress.

The dashboard currently uses `POST /analyze` only. Local Docker Nginx is not used on Vercel.

---

### Real-Time WebSocket Streaming (`WS /ws/analyze` — **Implemented**)

Clients can stream audio chunks continuously over `WS /ws/analyze` without breaking `POST /analyze`. Each connection maintains an isolated in-memory `StreamingSession` (`app/streaming.py`) and offloads preprocessing and inference to FastAPI's threadpool.

**Limits (configurable via env vars):** `WS_MAX_CHUNK_BYTES=1048576` (1 MiB per chunk), `WS_MAX_SESSION_BYTES=26214400` (25 MiB total), `WS_MAX_BUFFER_BYTES=26214400` (buffer cap), `WS_WINDOW_SECONDS=6.0`, `WS_MIN_ANALYZE_SECONDS=0.5`, `WS_INFER_STEP_SECONDS=1.0`.

#### Client -> Server Messages
1. **Optional configuration (`start`):**
   ```json
   { "type": "start", "contact_id": "<optional-uuid>", "format": "pcm_s16le|pcm_f32le|encoded", "sample_rate": 16000, "channels": 1 }
   ```
2. **Audio chunks (either binary frame OR JSON `audio_chunk`):**
   - **Binary WebSocket frame:** raw `pcm_s16le`, `pcm_f32le`, or container-encoded (`WAV`/`WebM`/`OGG`) bytes (`<= WS_MAX_CHUNK_BYTES`).
   - **JSON text frame (`seq` is 0-based for ordering):**
     ```json
     { "type": "audio_chunk", "data": "<base64-audio-bytes>", "seq": 0, "format": "pcm_s16le", "sample_rate": 16000, "channels": 1 }
     ```
3. **Control (`end` / `reset`):**
   - `{ "type": "end" }` — runs final inference on buffered audio and returns a `"final"` event.
   - `{ "type": "reset" }` — clears the connection's in-memory audio buffer.

#### Server -> Client Events
- **`connected`:** `{ "event": "connected", "contact_id": "...", "max_chunk_bytes": 1048576, "max_session_bytes": 26214400, "sample_rate": 16000 }`
- **`status`:** `{ "event": "status", "status": "configured|buffering|analyzing|inference_in_progress|reset", "contact_id": "...", "chunks_received": 1, "buffered_bytes": 6400, "buffered_duration_sec": 0.2 }`
  - `analyzing`: emitted immediately before progressive inference starts.
  - `inference_in_progress`: emitted if a new chunk arrives while an inference job is already running for this client (prevents overlapping jobs).
- **`partial` / `final`:** Same attribute contract as `AnalyzeResponse` (`contact_id`, `gender`, `age_bracket`, `language`, `processing_ms`, `audio_quality`) plus `event` (`"partial"` or `"final"`), `is_final` (`false` for intermediate, `true` for end-of-stream), `chunks_received`, and `buffered_duration_sec`. Buffers are cleared automatically after `"final"` completes or on disconnect.
- **`error`:** `{ "event": "error", "code": "invalid_json|invalid_message|unsupported_message_type|empty_chunk|chunk_too_large|session_limit_exceeded|buffer_limit_exceeded|duplicate_or_stale_chunk|invalid_pcm_chunk|decode_error|inference_error|processing_timeout", "message": "...", "contact_id": "..." }`

### Evaluation Harness & Dataset Requirements (`evaluation/` — **Implemented**)
- **Single-Command Runner:**
  ```bash
  # Full local Common Voice test extract
  .venv/bin/python evaluation/scripts/run_evaluation.py

  # Reported 400-clip balanced subset used in the README evaluation report
  EVAL_COMMON_VOICE_DIR=evaluation/public_dataset/common_voice_eval \
    .venv/bin/python evaluation/scripts/run_evaluation.py
  ```
- **What it measures:** Evaluates language identification (faster-whisper `small`) and perceived vocal gender (`JaesungHuh/voice-gender-classifier`) independently on locally extracted public datasets—reporting accuracy, macro/weighted precision/recall/F1, per-class breakdown, confusion matrix, unknown rate, coverage, selective accuracy, ECE, Brier scores ([scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html)), latency percentiles, and skipped counts without fabricating metrics or auto-downloading corpora.
- **Reports & Privacy:** Writes separate JSON reports and a side-by-side summary into `evaluation/reports/` (gitignored). See `evaluation/metadata/README.md` for Mozilla Common Voice (CC0 1.0) and VoxCeleb (non-commercial research-only) download and extraction instructions. The measured Common Voice run is summarized at the end of this README.

---

## Privacy Approach

Caller audio is treated as PII:
- **In-memory processing only:** `app/main.py` reads uploaded bytes into memory (`await audio.read()`) solely for the lifetime of the request and never writes caller audio to permanent storage, databases, or logs.
- **No persistent artifacts:** As FFmpeg decoding (`app/audio.py`) and streaming are implemented, decoding will run via in-memory pipes (`stdin`/`stdout`)—or, if any format requires a temporary buffer, strictly ephemeral cleanup within the request lifecycle—so no audio survives after the response is returned.

---

## Audio Quality Assessment (`app/quality.py`)

`app/quality.py` evaluates standardized 16 kHz mono waveforms with lightweight NumPy signal processing (no extra ML model or Librosa required) and classifies audio as `good`, `degraded`, or `insufficient` before inference. Recordings marked `insufficient` bypass `Predictor.predict` in `app/main.py`.

All thresholds in `QualityThresholds` can be overridden via `QUALITY_*` environment variables:

- **Duration (`QUALITY_MIN_DURATION_SEC=0.5`, `QUALITY_GOOD_DURATION_SEC=1.5`):** Speaker/language embeddings need >= 0.5 s of context and stabilize around >= 1.5 s.
- **Speech Activity (`QUALITY_MIN_SPEECH_DURATION_SEC=0.4`, `QUALITY_GOOD_SPEECH_DURATION_SEC=1.0`, `QUALITY_MIN_SPEECH_RATIO=0.20`, `QUALITY_GOOD_SPEECH_RATIO=0.35`, `QUALITY_SPEECH_FRAME_MIN_RMS=0.0008`, `QUALITY_VAD_NOISE_MULTIPLIER=1.8`):** Frame-level (20 ms) energy VAD prevents long silent clips with a brief noise spike from passing.
- **Amplitude / Silence (`QUALITY_SILENCE_RMS=1e-4`, `QUALITY_SILENCE_PEAK=5e-4`, `QUALITY_LOW_VOLUME_RMS=0.005`):** Rejects digital silence/muted mics (~ -80 dBFS) as `insufficient` and flags quiet/distant recordings (< -46 dBFS) as `degraded`.
- **Clipping (`QUALITY_CLIPPING_AMPLITUDE=0.99`, `QUALITY_DEGRADED_CLIPPING_RATIO=0.01`, `QUALITY_MAX_CLIPPING_RATIO=0.15`):** Over 1% clipped samples degrades harmonic/formant cues; over 15% renders the signal `insufficient`.
- **Background Noise & Speech Band (`QUALITY_MIN_SNR_DB=8.0`, `QUALITY_INSUFFICIENT_SNR_DB=2.5`, `QUALITY_DEGRADED_FLATNESS=0.45`, `QUALITY_INSUFFICIENT_FLATNESS=0.50`, `QUALITY_MIN_SPEECH_BAND_RATIO=0.35`, `QUALITY_INSUFFICIENT_SPEECH_BAND_RATIO=0.15`):** Separates voiced speech (80–4000 Hz, low spectral flatness) from low-SNR environments, broadband white noise, and out-of-band hum.

## Language Confidence Score & Unknown Handling (`app/language.py`)

faster-whisper `detect_language()` returns a probability distribution over Whisper language tokens for the first 30 seconds of 16 kHz audio. `app/language.py` validates finiteness/range and uses the top probability as the confidence score in `[0.0, 1.0]`.

- **What it represents:** An **uncalibrated Whisper language probability**—not a statistically calibrated guarantee of accuracy.
- **Threshold selection (`LANGUAGE_MIN_CONFIDENCE=0.45`, `LANGUAGE_MIN_MARGIN=0.05`):** Clean single-language utterances typically score well above `0.45`. Below `0.45` (or when the top-1 minus top-2 margin is `< 0.05`), probability mass is dispersed across candidates. Raising `LANGUAGE_MIN_CONFIDENCE` increases precision at the cost of more `"unknown"` responses; `0.45` filters uncertain predictions while preserving clear matches.
- **Why `"unknown"` occurs (distinct from noisy audio):**
  - `audio_quality == "insufficient"`: silent, too-short, heavily clipped, or corrupted recordings never run through inference (`language="unknown"`, `confidence=0.0`).
  - `below_confidence_threshold` / `ambiguous_prediction` / `unsupported_language`: even on `"good"` audio, low confidence or narrow top-2 margins can reflect **ambiguous speech** (code-switching, closely related languages) or an unsupported language/dialect—these return `language="unknown"`, `confidence=0.0` rather than forcing a noisy guess.
  - `invalid_model_output`: `NaN`, `+/-Inf`, malformed labels, or out-of-range probabilities are rejected to `language="unknown"`, `confidence=0.0`.
- **Configuration:** Override via `LanguageConfig.from_env()` env vars (`LANGUAGE_MODEL_SOURCE`, `LANGUAGE_COMPUTE_TYPE`, `WHISPER_CACHE_DIR`, `LANGUAGE_MIN_CONFIDENCE`, `LANGUAGE_MIN_MARGIN`, `LANGUAGE_SUPPORTED_CODES`). Canonical ISO-639 codes are enforced (e.g. legacy `iw` -> `he`, Whisper `jw` -> `jv`).

## Troubleshooting

- **`numpy==2.1.3` / `torch` fails to install or `python3 --version` shows Python 3.9:**
  System Python 3.9 is incompatible with the pinned stack. Explicitly create the virtual environment with Python 3.12 (`python3.12 -m venv .venv`).
- **`RuntimeError: The starlette.testclient module requires the httpx package to be installed`:**
  Make sure dependencies were installed from the updated `requirements.txt` inside `.venv` (`httpx==0.28.1` is included).
- **`ffmpeg: command not found` or audio decode failures:**
  Install FFmpeg via your OS package manager (`brew install ffmpeg` on macOS, `sudo apt-get install -y ffmpeg` on Debian/Ubuntu) and confirm `ffmpeg -version` succeeds.
- **`OSError: sndfile library not found` on Linux:**
  Install `libsndfile1` (`sudo apt-get install -y libsndfile1`), which is already included in `Dockerfile`.
- **Torch / faster-whisper / Hugging Face import errors:**
  Ensure you are using the exact pinned versions in `requirements.txt` (`torch==2.8.0`, `torchaudio==2.8.0`, `faster-whisper==1.2.1`).
- **Hugging Face download or permission errors in Docker:**
  Confirm outbound HTTPS access to `huggingface.co` for public model weights and that `HF_HOME` / `WHISPER_CACHE_DIR` point to a writable directory (`/app/.cache` in Docker).
- **`Language inference timed out` on first request or long clips:**
  Whisper is slower than the previous ECAPA language model. Keep `INFERENCE_TIMEOUT_SECONDS=60` and at least 4 GB RAM.



## End-to-End System Architecture

```mermaid
flowchart TB
    subgraph Client["Caller / Browser"]
        UI["React 19 + Vite Dashboard<br/>(Upload Dropzone & MediaRecorder Mic)"]
        WSC["WebSocket / HTTP Client"]
    end

    subgraph Compose["Docker Compose Network (voice_net)"]
        subgraph Frontend["frontend Container (nginx:1.27-alpine · :3000)"]
            SPA["Static SPA Bundle (/usr/share/nginx/html)"]
            Proxy["Nginx Reverse Proxy<br/>/analyze · /healthz · /readyz · /ws/<br/>(26m limit, no disk buffering)"]
        end

        subgraph Backend["api Container (python:3.12-slim · non-root 10001 · :8000)"]
            API["FastAPI + Uvicorn (app/main.py)<br/>GET /healthz · GET /readyz<br/>POST /analyze · WS /ws/analyze<br/>Threadpool + Async Timeouts"]
            Stream["StreamingSession (app/streaming.py)<br/>Chunk Reordering · Memory Caps<br/>6s Sliding Window · InferenceSnapshot"]

            subgraph Pre["Shared Ephemeral Audio Pipeline (In-Memory)"]
                Decode["app/audio.py<br/>FFmpeg Pipe (+ 0o600 tmpfs fallback)<br/>SciPy Polyphase -> 16 kHz Mono float32"]
                Qual["app/quality.py<br/>RMS · VAD · Clipping · SNR · Flatness<br/>-> good | degraded | insufficient"]
            end

            subgraph Infer["Independent Inference Coordinator (app/inference.py)"]
                Gate{"quality ==<br/>insufficient?"}
                Lang["app/language.py<br/>faster-whisper small (MIT)<br/>language probability · min_conf=0.45 · margin=0.05"]
                Gen["app/gender.py<br/>JaesungHuh/voice-gender-classifier (MIT)<br/>logits -> softmax · min_conf=0.60 / 0.75"]
                Age["age_bracket<br/>(Out of Scope -> unknown, 0.0)"]
            end

            Resp["Pydantic v2 Schema Guard (app/models.py)<br/>AnalyzeResponse / WS partial & final events<br/>contact_id · gender · age_bracket · language · processing_ms · audio_quality"]
        end

        Cache[("model_cache Volume<br/>/app/.cache (HF, Torch, and Whisper weights)<br/>No caller audio persisted")]
    end

    subgraph Eval["Offline Evaluation Harness (evaluation/scripts/)"]
        Loader["dataset_loader.py<br/>Common Voice (CC0) & VoxCeleb (test split)"]
        Metrics["metrics.py & report.py<br/>Accuracy · Macro F1 · Coverage · ECE · Brier"]
        Reports[("evaluation/reports/<br/>JSON & Terminal Summaries")]
    end

    UI --> SPA
    UI --> WSC
    WSC -->|"HTTP / Multipart / WS"| Proxy
    Proxy -->|"http://api:8000"| API

    API -->|"POST /analyze"| Decode
    API -->|"WS /ws/analyze"| Stream
    Stream --> Decode
    Decode --> Qual
    Qual --> Gate

    Gate -->|"Yes (Skip Models)"| Resp
    Gate -->|"No (Shared AudioData)"| Lang
    Gate -->|"No (Shared AudioData)"| Gen
    Gate -->|"No"| Age

    Lang -->|"ISO-639 or unknown"| Resp
    Gen -->|"male | female | unknown"| Resp
    Age --> Resp

    Cache -.->|"Preloaded once at startup"| Lang
    Cache -.->|"Preloaded once at startup"| Gen
    Resp -->|"JSON / WS Event"| Proxy --> WSC

    Loader --> Decode
    Loader --> Metrics
    Lang -.-> Metrics
    Gen -.-> Metrics
    Metrics --> Reports
```

---

## Dashboard

Voxline is the reviewer-facing console for this service: a quiet black-and-white workspace where a clip is staged, the orb holds the capture moment, and spoken language, perceived vocal gender, quality, and confidence appear as soon as the backend returns.

### Desktop look

The wide layout keeps the full assessment loop in one view. The left rail holds Voxline and the two working pages. The center stage is built around the voice orb, upload or record controls, and the Analyze action. The right panel waits for Attribute Inference, so the reviewer always sees capture and outcome together.

![Voxline desktop console with the voice orb, upload stage, and empty attribute panel](.impeccable/review/desktop.png)

### Mobile look

On a narrow screen the same console folds into a single column. The menu opens the navigation, the orb stays the visual center, and upload remains one tap away, so a reviewer can still capture and inspect a recording from a phone-sized viewport.

![Voxline mobile console with the voice orb and upload controls](.impeccable/review/mobile.png)

### Analysis result

After a successful run, the stage confirms that analysis is complete and the attribute panel fills with the live backend response. In this capture the clip is classified as Hindi at 70.0% and Male at 98.8%, with Good audio quality, processing time, and a contact ID, plus a clear path to analyze another recording.

![Voxline analysis result showing Hindi, Male, Good quality, and confidence scores](.impeccable/review/result.png)

---

## Evaluation dataset

The offline harness was run on **Mozilla Common Voice Scripted Speech Corpus 22.0**, speaker-disjoint `test` split, license **CC0 1.0**. The local extract holds the full test clips for five languages. The published scores below come from a balanced 400-clip subset so language and gender can be compared on the same recordings.

| Item | Local evaluation set |
| :--- | :--- |
| Dataset | Mozilla Common Voice 22.0 |
| Split | `test` (speaker-disjoint) |
| Languages | English, Hindi, Spanish, German, French |
| Full local test clips | English 16,401 · Hindi 3,343 · Spanish 15,893 · German 16,197 · French 16,186 |
| Reported subset | 80 clips per language, 400 total |
| Gender balance in subset | 40 male and 40 female volunteer labels per language |
| Speakers in subset | 330 |
| Location | `evaluation/public_dataset/common_voice/` and `evaluation/public_dataset/common_voice_eval/` |
| Git | Audio stays local and gitignored; it is not committed or re-hosted |

VoxCeleb was not included. That corpus is gated, non-commercial, and unnecessary for this Common Voice run.

## Evaluation report

Measured on 20 December 2026 with the repository harness. Language identification and perceived vocal gender were scored separately. Unknown predictions are never counted as correct. Language confidence values are uncalibrated Whisper language probabilities; gender confidence values are uncalibrated softmax scores.

Reproduce the reported subset run:

```bash
EVAL_COMMON_VOICE_DIR=evaluation/public_dataset/common_voice_eval \
  .venv/bin/python evaluation/scripts/run_evaluation.py
```

### Summary

| Dataset | Task | Samples | Accuracy | Selective accuracy | Macro F1 | Coverage | Unknown rate | ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Common Voice 22.0 | Language | 400 | 82.50% | 94.83% | 0.8936 | 87.00% | 13.00% | 0.071 |
| Common Voice 22.0 | Gender | 400 | 92.25% | 95.10% | 0.9364 | 97.00% | 3.00% | 0.027 |

Three clips were marked `insufficient` by the audio-quality gate and returned as unknown.

### Language identification

faster-whisper `small` identified 330 of 400 clips correctly and abstained on 52 clips. High-confidence scores were the most reliable: clips in the 0.80–1.00 band reached 98.87% accuracy.

| Language | Support | Precision | Recall | F1 | Correct |
| :--- | ---: | ---: | ---: | ---: | ---: |
| German | 80 | 0.9848 | 0.8125 | 0.8904 | 65 |
| English | 80 | 0.9054 | 0.8375 | 0.8701 | 67 |
| Spanish | 80 | 1.0000 | 0.9250 | 0.9610 | 74 |
| French | 80 | 1.0000 | 0.7875 | 0.8811 | 63 |
| Hindi | 80 | 1.0000 | 0.7625 | 0.8652 | 61 |

Mean latency was 635.3 ms per clip (p50 631.0 ms, p95 688.0 ms).

### Perceived vocal gender

The ECAPA gender classifier matched the volunteer Common Voice labels on 369 of 400 clips. These labels describe perceived vocal category in the corpus metadata; they are not a statement of gender identity.

| True \ Predicted | Female | Male | Unknown |
| :--- | ---: | ---: | ---: |
| Female | 189 | 7 | 4 |
| Male | 12 | 180 | 8 |

Mean latency was 88.4 ms per clip (p50 87.0 ms, p95 105.0 ms). Clips scored at 0.80 or higher reached 96.03% accuracy.



---

*Assessment Gemini CLI gateway setup instructions remain in [SETUP.md](SETUP.md).*

---