"""POST /analyze — take caller audio, return estimated attributes.

The endpoint handles multipart upload parsing, contact ID resolution, bounded
in-memory reading, timing, and graceful error handling while keeping audio
preprocessing (app/audio.py) and ML inference (app/inference.py) separated and
offloaded from the asyncio event loop.

Privacy: uploaded bytes live only in memory for the duration of the request
and are never persisted beyond request handling.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import time
from typing import Annotated
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.audio import AudioTooLargeError, AudioValidationError, MAX_AUDIO_BYTES, ingest_audio
from app.inference import Predictor
from app.models import AnalyzeResponse, Attribute

logger = logging.getLogger(__name__)

predictor = Predictor()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(predictor.load)
    yield


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)


def _resolve_contact_id(contact_id: str | None) -> str:
    """Return a validated UUID string if provided, otherwise generate a new UUID4."""
    if contact_id is None or not contact_id.strip():
        return str(uuid.uuid4())
    try:
        return str(uuid.UUID(contact_id.strip()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="contact_id must be a valid UUID") from exc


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
    contact_id: Annotated[str | None, Form(description="Optional caller UUID")] = None,
) -> AnalyzeResponse:
    t0 = time.perf_counter()
    resolved_contact_id = _resolve_contact_id(contact_id)

    try:
        raw = await _read_upload_bounded(audio, max_bytes=MAX_AUDIO_BYTES)
        audio_data = await run_in_threadpool(ingest_audio, raw, max_bytes=MAX_AUDIO_BYTES)
    except AudioTooLargeError as exc:
        logger.warning("Rejected oversized upload contact_id=%s: %s", resolved_contact_id, exc)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except AudioValidationError as exc:
        logger.warning("Invalid audio upload contact_id=%s: %s", resolved_contact_id, exc)
        return AnalyzeResponse(
            contact_id=resolved_contact_id,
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
        attrs = await run_in_threadpool(predictor.predict_audio, audio_data)

    processing_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "Analyzed upload contact_id=%s quality=%s duration_s=%.2f lang=%s conf=%.4f processing_ms=%d",
        resolved_contact_id,
        audio_data.quality,
        audio_data.duration_sec,
        attrs["language"].prediction,
        attrs["language"].confidence,
        processing_ms,
    )

    return AnalyzeResponse(
        contact_id=resolved_contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=audio_data.quality,
    )
