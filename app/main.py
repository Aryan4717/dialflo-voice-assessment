"""POST /analyze — take caller audio, return estimated attributes.

The skeleton wires the request/response and timing; audio decoding and quality
assessment live in app/audio.py and model inference lives in app/inference.py.

Privacy: uploaded bytes live only in memory for the duration of the request
and are never persisted beyond request handling.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import time
from typing import Annotated
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.audio import AudioTooLargeError, AudioValidationError, MAX_AUDIO_BYTES, ingest_audio
from app.inference import Predictor
from app.models import AnalyzeResponse, Attribute

logger = logging.getLogger(__name__)

predictor = Predictor()


@asynccontextmanager
async def lifespan(_: FastAPI):
    predictor.load()
    yield


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)


async def _read_upload_bounded(audio: UploadFile, max_bytes: int = MAX_AUDIO_BYTES) -> bytes:
    """Read an uploaded file in chunks without exceeding `max_bytes`."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024  # 1 MiB
    while True:
        chunk = await audio.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise AudioTooLargeError(f"Uploaded audio exceeds maximum size of {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    audio: Annotated[UploadFile, File(description="Audio recording to analyze")],
) -> AnalyzeResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())

    try:
        raw = await _read_upload_bounded(audio, max_bytes=MAX_AUDIO_BYTES)
        audio_data = ingest_audio(raw, max_bytes=MAX_AUDIO_BYTES)
    except AudioTooLargeError as exc:
        logger.warning("Rejected oversized upload contact_id=%s: %s", contact_id, exc)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except AudioValidationError as exc:
        logger.warning("Invalid audio upload contact_id=%s: %s", contact_id, exc)
        return AnalyzeResponse(
            contact_id=contact_id,
            gender=Attribute(),
            age_bracket=Attribute(),
            language=Attribute(),
            processing_ms=int((time.perf_counter() - t0) * 1000),
            audio_quality="insufficient",
        )
    finally:
        await audio.close()

    if audio_data.quality == "insufficient":
        attrs = {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(),
        }
    else:
        attrs = predictor.predict_audio(audio_data)

    processing_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "Analyzed upload contact_id=%s quality=%s duration_s=%.2f processing_ms=%d",
        contact_id,
        audio_data.quality,
        audio_data.duration_sec,
        processing_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=audio_data.quality,
    )
