"""POST /analyze — take caller audio, return estimated attributes.

The endpoint handles multipart upload parsing, contact ID resolution, bounded
in-memory reading, timing, response-schema validation, and sanitized error handling
while keeping audio preprocessing (app/audio.py) and ML inference (app/inference.py)
separated and offloaded from the asyncio event loop.

Privacy: uploaded bytes live only in memory for the duration of the request
and are never persisted beyond request handling.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import time
from typing import Annotated
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from app.audio import AudioTooLargeError, AudioValidationError, MAX_AUDIO_BYTES, ingest_audio
from app.inference import Predictor
from app.models import (
    AgeBracketAttribute,
    AnalyzeResponse,
    GenderAttribute,
    HealthResponse,
    LanguageAttribute,
)

logger = logging.getLogger(__name__)

predictor = Predictor()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(predictor.load)
    yield


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Prevent internal Python objects or stack traces from leaking in HTTP 500 responses."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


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


def _build_safe_response(
    *,
    contact_id: str,
    attrs: dict | None,
    processing_ms: int,
    audio_quality: str,
) -> AnalyzeResponse:
    """Validate and sanitize inference output into an `AnalyzeResponse` contract."""
    safe_ms = max(0, int(processing_ms))
    if audio_quality == "insufficient" or not isinstance(attrs, dict):
        return AnalyzeResponse(
            contact_id=contact_id,
            gender=GenderAttribute(),
            age_bracket=AgeBracketAttribute(),
            language=LanguageAttribute(),
            processing_ms=safe_ms,
            audio_quality=audio_quality if audio_quality in ("good", "degraded", "insufficient") else "insufficient",
        )

    def _to_validatable(val: object) -> object:
        return val.model_dump() if isinstance(val, BaseModel) else val

    try:
        return AnalyzeResponse.model_validate(
            {
                "contact_id": contact_id,
                "gender": _to_validatable(attrs.get("gender", GenderAttribute())),
                "age_bracket": _to_validatable(attrs.get("age_bracket", AgeBracketAttribute())),
                "language": _to_validatable(attrs.get("language", LanguageAttribute())),
                "processing_ms": safe_ms,
                "audio_quality": audio_quality,
            }
        )
    except ValidationError:
        logger.exception("Invalid inference output sanitized for contact_id=%s", contact_id)
        return AnalyzeResponse(
            contact_id=contact_id,
            gender=GenderAttribute(),
            age_bracket=AgeBracketAttribute(),
            language=LanguageAttribute(),
            processing_ms=safe_ms,
            audio_quality=audio_quality if audio_quality in ("good", "degraded") else "insufficient",
        )


@app.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    return HealthResponse(ok=True)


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
        logger.warning("Rejected oversized upload contact_id=%s", resolved_contact_id)
        raise HTTPException(status_code=413, detail="Uploaded audio exceeds maximum allowed size") from exc
    except AudioValidationError as exc:
        logger.warning("Invalid audio upload contact_id=%s: %s", resolved_contact_id, exc)
        return AnalyzeResponse(
            contact_id=resolved_contact_id,
            gender=GenderAttribute(),
            age_bracket=AgeBracketAttribute(),
            language=LanguageAttribute(),
            processing_ms=int((time.perf_counter() - t0) * 1000),
            audio_quality="insufficient",
        )
    finally:
        await audio.close()

    if audio_data.quality == "insufficient":
        attrs = None
    else:
        try:
            attrs = await run_in_threadpool(predictor.predict_audio, audio_data)
        except Exception:
            logger.exception("Inference failure contact_id=%s", resolved_contact_id)
            attrs = None

    processing_ms = int((time.perf_counter() - t0) * 1000)
    response = _build_safe_response(
        contact_id=resolved_contact_id,
        attrs=attrs,
        processing_ms=processing_ms,
        audio_quality=audio_data.quality,
    )
    logger.info(
        "Analyzed upload contact_id=%s quality=%s duration_s=%.2f lang=%s conf=%.4f processing_ms=%d",
        resolved_contact_id,
        response.audio_quality,
        audio_data.duration_sec,
        response.language.prediction,
        response.language.confidence,
        response.processing_ms,
    )
    return response
