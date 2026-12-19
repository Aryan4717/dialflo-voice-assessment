# Caller Attribute Inference — Dialflo Engineering Assessment

Thanks for taking the time. This is a **hands-on, AI-assisted build**.

---

## Background

To personalize a voice AI call, our agents need to infer **caller attributes from audio alone**, with no prior data about the contact. Your task is a backend service that takes caller audio and returns an estimated attribute, with a confidence score.

## Your task

**Pick ONE** of these to implement well:

1. **Gender** — `male | female | unknown`
2. **Age bracket** — `18-30 | 31-45 | 46-60 | 60+ | unknown`
3. **Language / accent** — best-effort language or accent of the speaker

Build a service around the attribute you chose:

- **Task 1 — Audio ingestion.** Accept audio over HTTP (`multipart` upload is fine). Handle real-world conditions: noisy environments, compressed codecs.
- **Task 2 — Inference.** Estimate your chosen attribute from the audio. Any approach: a pretrained model, acoustic feature extraction, or a hybrid pipeline. Reason about your choice.
- **Task 3 — API.** Expose a clean `POST /analyze` returning the contract below, with a confidence score and an `audio_quality` flag. Low-latency enough for real-time calls.
- **Task 4 — A simple UI.** A small page where someone can **record or upload audio and see the prediction + confidence**. Wire it front-to-back. Keep it minimal — function over polish.
- **Task 5 — Reliability & ops.** Fail gracefully, add basic logging/timing, and containerize (`docker compose up` should work with only public model weights).

### API contract

`POST /analyze` — multipart audio upload. Return the attribute you implemented; leave the others as `"unknown"`.

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.87 },
  "age_bracket": { "prediction": "18-30|31-45|46-60|60+|unknown", "confidence": 0.63 },
  "language":    { "prediction": "en|hi|...|unknown", "confidence": 0.5 },
  "processing_ms": 142,
  "audio_quality": "good|degraded|insufficient"
}
```

## Constraints & considerations

**Time:** up to **6 hours**\
· **AI:** [Gemini CLI](https://github.com/google-gemini/gemini-cli) routed through a key we give you (see [SETUP.md](https://github.com/digicrowapp/voice-attribute-assessment/blob/main/SETUP.md)).\
Use it however you'd actually work.

- **Real-world audio** — calls have background, road, and environmental noise. Degrade gracefully and surface `audio_quality` rather than silently returning garbage.
- **Latency** — aim for end-to-end inference under **500ms** on a 5-second chunk.
- **Privacy** — treat audio as PII; don't persist it beyond the request. Note how you ensure that.
- **Portability** — runs via `docker compose up` with no external deps beyond public model weights.

## Bonus

- **Real-time streaming** — a WebSocket endpoint emitting progressive predictions as chunks arrive.
- **A second attribute** — add one of the other two.
- **Eval harness** — a script that runs your model against a public dataset (e.g. Mozilla Common Voice) and prints accuracy + confidence calibration.

## Submitting your work

Reply to your invitation email with the repo link and we'll get back to you.

## What's here

```
app/
  main.py        FastAPI skeleton — POST /analyze returning the contract (stubbed)
  inference.py   predict() — IMPLEMENT your chosen attribute here
  audio.py       audio loading/decoding helpers (stubs)
tests/
  test_analyze.py  a stub test to extend
samples/
  README.md      how to grab a sample audio clip (we don't ship audio)
Dockerfile, docker-compose.yml, requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload       # on :8000
# then POST an audio file to /analyze, and build your UI against it
```

## Suggested tools

`pyannote.audio` · `SpeechBrain` · `openSMILE` · `librosa` · `Whisper` · `FastAPI` · `ffmpeg` · Mozilla Common Voice · VoxCeleb — but use anything you like.

## Audio Quality Assessment (`app/quality.py`)

`app/quality.py` evaluates standardized 16 kHz mono waveforms with lightweight NumPy signal processing (no extra ML model or Librosa required) and classifies audio as `good`, `degraded`, or `insufficient` before inference. Recordings marked `insufficient` bypass `Predictor.predict` in `app/main.py`.

All thresholds in `QualityThresholds` can be overridden via `QUALITY_*` environment variables:

- **Duration (`QUALITY_MIN_DURATION_SEC=0.5`, `QUALITY_GOOD_DURATION_SEC=1.5`):** Speaker/language embeddings need >= 0.5 s of context and stabilize around >= 1.5 s.
- **Speech Activity (`QUALITY_MIN_SPEECH_DURATION_SEC=0.4`, `QUALITY_GOOD_SPEECH_DURATION_SEC=1.0`, `QUALITY_MIN_SPEECH_RATIO=0.20`, `QUALITY_GOOD_SPEECH_RATIO=0.35`, `QUALITY_SPEECH_FRAME_MIN_RMS=0.0008`, `QUALITY_VAD_NOISE_MULTIPLIER=1.8`):** Frame-level (20 ms) energy VAD prevents long silent clips with a brief noise spike from passing.
- **Amplitude / Silence (`QUALITY_SILENCE_RMS=1e-4`, `QUALITY_SILENCE_PEAK=5e-4`, `QUALITY_LOW_VOLUME_RMS=0.005`):** Rejects digital silence/muted mics (~ -80 dBFS) as `insufficient` and flags quiet/distant recordings (< -46 dBFS) as `degraded`.
- **Clipping (`QUALITY_CLIPPING_AMPLITUDE=0.99`, `QUALITY_DEGRADED_CLIPPING_RATIO=0.01`, `QUALITY_MAX_CLIPPING_RATIO=0.15`):** Over 1% clipped samples degrades harmonic/formant cues; over 15% renders the signal `insufficient`.
- **Background Noise & Speech Band (`QUALITY_MIN_SNR_DB=8.0`, `QUALITY_INSUFFICIENT_SNR_DB=2.5`, `QUALITY_DEGRADED_FLATNESS=0.45`, `QUALITY_INSUFFICIENT_FLATNESS=0.50`, `QUALITY_MIN_SPEECH_BAND_RATIO=0.35`, `QUALITY_INSUFFICIENT_SPEECH_BAND_RATIO=0.15`):** Separates voiced speech (80–4000 Hz, low spectral flatness) from low-SNR environments, broadband white noise, and out-of-band hum.

## A note

**Use the provided key** (see `SETUP.md`) for your AI usage.

Good luck, and have fun with it.
