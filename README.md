# Caller Attribute Inference

A FastAPI service that infers caller attributes (such as spoken language and gender) directly from raw voice audio—without prior caller metadata—returning a structured prediction, confidence score, and audio quality flag for real-time voice AI workflows.

> **Project Status:** Environment, dependencies, Docker configuration, and the FastAPI API skeleton are **implemented**. Audio decoding, audio quality scoring, ML inference, frontend UI, WebSocket streaming, and the evaluation harness are **planned / not yet implemented** (currently stubbed).

---

## Implementation Status

| Component | Status | Notes |
| :--- | :--- | :--- |
| Python 3.12 & pinned dependency stack | **Implemented** | `requirements.txt` (FastAPI, Uvicorn, Pydantic, PyTorch 2.8, TorchAudio 2.8, SpeechBrain 1.1.2, pytest, HTTPX) |
| FastAPI skeleton & `GET /healthz` | **Implemented** | `app/main.py`, `app/models.py` |
| `POST /analyze` route & response schema | **Partially Implemented** | Request/response contract & timing are wired; calls stubbed `app/audio.py` and `app/inference.py` |
| Docker & Docker Compose config | **Implemented** | `Dockerfile`, `docker-compose.yml`, `.env.example` (CPU-only PyTorch wheels, `ffmpeg`, `libsndfile1`, `model_cache` volume) |
| Audio decoding & quality assessment (`app/audio.py`) | **Planned (Stub)** | `load_audio` currently raises `NotImplementedError`; `assess_quality` returns `"insufficient"` |
| Primary feature: Language identification (`app/inference.py`) | **Planned (Stub)** | `Predictor.predict` currently returns `"unknown"` (`0.0` confidence) |
| Secondary feature (bonus): Gender classification | **Planned (Not Implemented)** | Will extend `Predictor.predict` once primary language ID is complete |
| Minimal frontend UI (record / upload) | **Implemented** | React + Vite dashboard in `frontend/` (drag-and-drop upload + microphone `MediaRecorder`) |
| WebSocket streaming endpoint (`WS /ws/analyze`) | **Implemented** | `app/streaming.py` + `@app.websocket("/ws/analyze")` for progressive chunked inference |
| Evaluation harness & report generator | **Implemented** | `evaluation/scripts/run_evaluation.py` (separate Common Voice & VoxCeleb metrics + ECE/Brier calibration; requires local dataset download) |

---

## Features

### Primary Feature: Language Identification (**Planned**)
- **Goal:** Identify the spoken language of a caller from short audio clips (targeting `< 500 ms` end-to-end latency on a 5-second audio chunk) and populate `language: { "prediction": "<code>", "confidence": <float> }` in `POST /analyze`.
- **Planned Approach:** Pretrained [SpeechBrain VoxLingua107 ECAPA-TDNN](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) (`speechbrain/lang-id-voxlingua107-ecapa`) operating on 16 kHz mono waveforms decoded by FFmpeg.
- **Current State:** `Predictor` in `app/inference.py` is a stub returning `prediction="unknown"` and `confidence=0.0`.

### Secondary Feature: Gender Classification (`app/gender.py` — **Component Implemented**)
- **Model & License:** [`JaesungHuh/voice-gender-classifier`](https://huggingface.co/JaesungHuh/voice-gender-classifier) (`ECAPA_gender` derived from `TaoRuijie/ECAPA-TDNN`, **MIT License**), ~61.9 MB public `model.safetensors` loaded once via `huggingface_hub.PyTorchModelHubMixin` + `safetensors==0.8.0` on CPU (`~38–48 ms` per clip) without paid APIs or `transformers`.
- **Input & Score Semantics:** Consumes the shared 16 kHz mono `float32` `AudioData` waveform (`[1, time]`) and outputs 2 raw unnormalized logits (`{0: "male", 1: "female"}`) converted via `softmax(logits, dim=-1)`. This value is an **uncalibrated softmax score**—not a calibrated probability or guarantee that the predicted category is correct.
- **Thresholds & Abstention:** Abstains with `"unknown"` (`0.0`) when below `GENDER_MIN_CONFIDENCE` (`0.60` default on `good` audio), below `GENDER_DEGRADED_MIN_CONFIDENCE` (`0.75` default on `degraded` audio), on `insufficient` audio, or on invalid/non-finite outputs or unexpected category labels.
- **Limitations & Dataset Bias:** Estimates **perceived vocal gender categories** from acoustic features trained on VoxCeleb2 (YouTube celebrity interviews skewed toward adult/English speech and binary labels). Vocal pitch and timbre vary across age, language, health, and microphone acoustics; predictions never represent a speaker's actual gender identity. (Wiring `GenderClassifier` into `POST /analyze` `Predictor` is handled separately.)

### Audio Ingestion & Quality Assessment (**Planned**)
- **Goal:** Decode uploaded audio (`WAV`, `MP3`, `WebM/Opus`, etc.) into a 16 kHz mono `float32` waveform via FFmpeg, assess signal quality (`good | degraded | insufficient`) using duration, energy/RMS, SNR, and clipping heuristics, and fail gracefully on invalid uploads instead of returning HTTP 500.
- **Current State:** `load_audio` and `assess_quality` in `app/audio.py` are stubs.

---

## Technology Stack

| Tool | Role in This Project | Official Documentation |
| :--- | :--- | :--- |
| **Python 3.12** | Runtime aligned across local `.venv` and `Dockerfile` (`python:3.12-slim`) | [docs.python.org/3.12](https://docs.python.org/3.12/) |
| **FastAPI** (`0.115.5`) | Async HTTP/multipart API framework and OpenAPI schema generation | [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) |
| **Uvicorn** (`0.32.1`) | ASGI server running the FastAPI application | [www.uvicorn.org](https://www.uvicorn.org/) |
| **Pydantic** (`2.10.3`) | Request/response schema validation (`Attribute`, `AnalyzeResponse`) | [docs.pydantic.dev/latest](https://docs.pydantic.dev/latest/) |
| **FFmpeg** (system binary) | Decoding and resampling compressed/browser audio formats to 16 kHz mono PCM | [ffmpeg.org/documentation.html](https://ffmpeg.org/documentation.html) |
| **SpeechBrain** (`1.1.2`) | Pretrained spoken language identification (`EncoderClassifier`) | [speechbrain.readthedocs.io](https://speechbrain.readthedocs.io/) |
| **PyTorch & TorchAudio** (`2.8.0`) | Tensor runtime and audio model execution backend required by SpeechBrain | [pytorch.org/docs/stable](https://pytorch.org/docs/stable/index.html) |
| **NumPy** (`2.1.3`) | In-memory waveform array manipulation | [numpy.org/doc/stable](https://numpy.org/doc/stable/) |
| **pytest** (`8.3.4`) | Automated test runner | [docs.pytest.org/en/stable](https://docs.pytest.org/en/stable/) |
| **HTTPX** (`0.28.1`) | HTTP client required by FastAPI's `TestClient` | [www.python-httpx.org](https://www.python-httpx.org/) |
| **Docker & Docker Compose** | Reproducible containerized deployment with public model caching | [docs.docker.com/compose](https://docs.docker.com/compose/) |

> **Dependency Compatibility Note:** `torch==2.8.0`, `torchaudio==2.8.0`, and `speechbrain==1.1.2` are pinned together to avoid `torchaudio >= 2.9` `torchcodec` binary coupling and older SpeechBrain (`<= 1.0.3`) `torchaudio.list_audio_backends()` / `huggingface_hub` (`use_auth_token`) breakages.

---

## Project Structure

```text
voice-attribute-assessment/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI entry point, GET /healthz, POST /analyze skeleton
│   ├── models.py        # Pydantic response contracts (Attribute, AnalyzeResponse)
│   ├── audio.py         # Audio decoding & quality assessment (stubs)
│   └── inference.py     # Predictor class (stub)
├── tests/
│   ├── __init__.py
│   └── test_analyze.py  # Starter pytest tests (healthz + /analyze contract)
├── samples/
│   └── README.md        # Instructions for sourcing local test audio (not shipped)
├── requirements.txt     # Pinned Python dependencies
├── Dockerfile           # python:3.12-slim + ffmpeg + libsndfile1 + CPU PyTorch
├── docker-compose.yml   # API service + model_cache volume
├── .env.example         # Optional portable cache environment variables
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

**FFmpeg** is a required system dependency (not installed via `pip`). On Debian/Ubuntu Linux, `libsndfile1` is also required by `soundfile` (a SpeechBrain dependency).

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
SPEECHBRAIN_CACHE_DIR=.cache/speechbrain
HF_HUB_DISABLE_TELEMETRY=1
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

### `POST /analyze` (**Route Wired; Audio Decoding & Inference Stubbed**)

Accepts a multipart file upload (`audio`) and returns the `AnalyzeResponse` contract:

```json
{
  "contact_id": "550e8400-e29b-41d4-a716-446655440000",
  "gender":      { "prediction": "unknown", "confidence": 0.0 },
  "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
  "language":    { "prediction": "unknown", "confidence": 0.0 },
  "processing_ms": 0,
  "audio_quality": "insufficient"
}
```

> **Current Behavior:** Calling `POST /analyze` right now invokes `load_audio()` in `app/audio.py`, which raises `NotImplementedError` until audio decoding and graceful error handling are implemented.

Example request (once `app/audio.py` is implemented):

```bash
curl -X POST http://localhost:8000/analyze \
  -F "audio=@samples/sample.wav"
```

---

## Automated Tests

Tests use `pytest` and FastAPI's `TestClient` (backed by `httpx`).

```bash
# Run the full test suite
.venv/bin/pytest

# Run only the currently passing health check test
.venv/bin/pytest tests/test_analyze.py -k test_healthz
```

**Current Test Status:**
- `test_healthz`: **Passes** (`GET /healthz` returns `{"ok": true}`).
- `test_analyze_returns_contract`: **Fails currently** because `samples/sample.wav` is not shipped in the repo (see `samples/README.md`) and `load_audio()` in `app/audio.py` is still a `NotImplementedError` stub.

---

## Docker & Docker Compose

The application runs as two lightweight services over an isolated bridge network (`voice_net`) with zero unnecessary databases or queues:
- **`api`** (`Dockerfile`, `python:3.12-slim-bookworm`, non-root `10001:10001`, port `8000`): Runs FastAPI + FFmpeg + SpeechBrain + ECAPA Gender, persists only downloaded pretrained weights in `model_cache:/app/.cache`, and uses ephemeral `tmpfs` `/tmp` so uploaded caller audio is never stored on disk.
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
  .venv/bin/python evaluation/scripts/run_evaluation.py
  ```
- **What it measures:** Evaluates language identification (`SpeechBrain VoxLingua107`) and perceived vocal gender (`JaesungHuh/voice-gender-classifier`) independently on locally extracted public datasets—reporting accuracy, macro/weighted precision/recall/F1, per-class breakdown, confusion matrix, unknown rate, coverage, selective accuracy, ECE, Brier scores ([scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html)), latency percentiles, and skipped counts without fabricating metrics or auto-downloading corpora.
- **Reports & Privacy:** Writes separate JSON reports and a side-by-side summary into `evaluation/reports/` (gitignored). See `evaluation/metadata/README.md` for Mozilla Common Voice (CC0 1.0) and VoxCeleb (non-commercial research-only) download and extraction instructions.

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

`speechbrain/lang-id-voxlingua107-ecapa` uses `speechbrain.lobes.models.Xvector.Classifier`, whose final layer is `Softmax(apply_log=True)`. Thus `classify_batch()` emits log-softmax scores (`<= 0.0`). `app/language.py` validates finiteness/range and converts the top score via `exp(score)` into `[0.0, 1.0]`.

- **What it represents:** An **uncalibrated softmax posterior score** produced by the model across the 107 VoxLingua107 classes—not a statistically calibrated guarantee of accuracy.
- **Threshold selection (`LANGUAGE_MIN_CONFIDENCE=0.45`, `LANGUAGE_MIN_MARGIN=0.05`):** Across 107 classes (uniform baseline `1/107 ≈ 0.0093`), clean single-language utterances typically score `0.65–0.99`. Below `0.45` (or when the top-1 minus top-2 margin is `< 0.05`), probability mass is dispersed across candidates. Raising `LANGUAGE_MIN_CONFIDENCE` increases precision at the cost of more `"unknown"` responses; `0.45` filters uncertain predictions while preserving clear matches.
- **Why `"unknown"` occurs (distinct from noisy audio):**
  - `audio_quality == "insufficient"`: silent, too-short, heavily clipped, or corrupted recordings never run through inference (`language="unknown"`, `confidence=0.0`).
  - `below_confidence_threshold` / `ambiguous_prediction` / `unsupported_language`: even on `"good"` audio, low confidence or narrow top-2 margins can reflect **ambiguous speech** (code-switching, closely related languages) or an **unsupported language/dialect** outside VoxLingua107—these return `language="unknown"`, `confidence=0.0` rather than forcing a noisy guess.
  - `invalid_model_output`: `NaN`, `+/-Inf`, malformed labels, or out-of-range positive log scores are rejected to `language="unknown"`, `confidence=0.0`.
- **Configuration:** Override via `LanguageConfig.from_env()` env vars (`LANGUAGE_MIN_CONFIDENCE`, `LANGUAGE_MIN_MARGIN`, `LANGUAGE_SUPPORTED_CODES`). Canonical ISO-639 codes are enforced (e.g. legacy `iw` -> `he`, `jw` -> `jv`).

## Troubleshooting

- **`numpy==2.1.3` / `torch` fails to install or `python3 --version` shows Python 3.9:**
  System Python 3.9 is incompatible with the pinned stack. Explicitly create the virtual environment with Python 3.12 (`python3.12 -m venv .venv`).
- **`RuntimeError: The starlette.testclient module requires the httpx package to be installed`:**
  Make sure dependencies were installed from the updated `requirements.txt` inside `.venv` (`httpx==0.28.1` is included).
- **`ffmpeg: command not found` or audio decode failures:**
  Install FFmpeg via your OS package manager (`brew install ffmpeg` on macOS, `sudo apt-get install -y ffmpeg` on Debian/Ubuntu) and confirm `ffmpeg -version` succeeds.
- **`OSError: sndfile library not found` on Linux:**
  Install `libsndfile1` (`sudo apt-get install -y libsndfile1`), which is already included in `Dockerfile`.
- **`FileNotFoundError: [Errno 2] No such file or directory: 'samples/sample.wav'` or `NotImplementedError` on `POST /analyze`:**
  Expected at the current stage—`samples/sample.wav` must be generated locally per `samples/README.md`, and `app/audio.py` / `app/inference.py` are not implemented yet.
- **SpeechBrain / TorchAudio / Hugging Face import errors (`list_audio_backends` or `use_auth_token`):**
  Ensure you are using the exact pinned versions in `requirements.txt` (`torch==2.8.0`, `torchaudio==2.8.0`, `speechbrain==1.1.2`).
- **Hugging Face download or permission errors in Docker:**
  Confirm outbound HTTPS access to `huggingface.co` for public model weights and that `HF_HOME` / `SPEECHBRAIN_CACHE_DIR` point to a writable directory (`/app/.cache` in Docker).

---

*Assessment Gemini CLI gateway setup instructions remain in [SETUP.md](SETUP.md).*
