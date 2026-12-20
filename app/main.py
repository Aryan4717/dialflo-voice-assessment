"""POST /analyze — take caller audio, return estimated attributes.

The endpoint handles multipart upload parsing, contact ID resolution, bounded
in-memory reading, stage timing (validation, decoding, preprocessing, inference,
total), timeout protection, response-schema validation, and sanitized error handling
while keeping audio processing (app/audio.py) and ML inference (app/inference.py)
separated and offloaded from the asyncio event loop.

Privacy: uploaded bytes live only in memory for the duration of the request
and are never persisted or written to logs.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import time
from typing import Annotated
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.audio import (
    AudioTimeoutError,
    AudioTooLargeError,
    AudioValidationError,
    CorruptedAudioError,
    EmptyAudioError,
    MAX_AUDIO_BYTES,
    UnsupportedAudioError,
    ingest_audio,
    validate_audio_bytes,
)
from app.inference import Predictor
from app.models import (
    AgeBracketAttribute,
    AnalyzeResponse,
    GenderAttribute,
    HealthResponse,
    LanguageAttribute,
    ReadinessResponse,
)
from app.streaming import (
    InferenceSnapshot,
    StreamProtocolError,
    StreamingSession,
    WsAudioChunkMessage,
    WsControlMessage,
    WsStartMessage,
    decode_base64_chunk,
    parse_ws_control_payload,
)

INGEST_TIMEOUT_SECONDS = float(os.getenv("INGEST_TIMEOUT_SECONDS", "20.0"))
INFERENCE_TIMEOUT_SECONDS = float(os.getenv("INFERENCE_TIMEOUT_SECONDS", "60.0"))


def configure_logging() -> None:
    """Configure root logging safely without duplicating handlers under Uvicorn/pytest."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=os.getenv("LOG_LEVEL", "INFO").upper(),
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )


configure_logging()
logger = logging.getLogger(__name__)

predictor = Predictor()


@asynccontextmanager
async def lifespan(_: FastAPI):
    loaded = await run_in_threadpool(predictor.load)
    if not loaded:
        logger.error("Startup model initialization failed; service alive in degraded readiness")
    yield


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)

_cors_origins_raw = os.getenv("CORS_ORIGINS", "*").strip()
_cors_origins = [origin.strip() for origin in _cors_origins_raw.split(",") if origin.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    logger.warning(
        "HTTP error status=%d path=%s reason=%s",
        exc.status_code,
        request.url.path,
        exc.detail if isinstance(exc.detail, str) else "http_error",
    )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return sanitized validation details without echoing raw upload bytes or file paths."""
    sanitized_errors = [
        {"loc": err.get("loc"), "msg": err.get("msg"), "type": err.get("type")}
        for err in exc.errors()
    ]
    logger.warning("Request validation failed path=%s errors=%d", request.url.path, len(sanitized_errors))
    return JSONResponse(status_code=422, content={"detail": sanitized_errors})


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


def _classify_audio_error(exc: AudioValidationError) -> str:
    if isinstance(exc, EmptyAudioError):
        return "empty_audio"
    if isinstance(exc, UnsupportedAudioError):
        return "unsupported_audio_format"
    if isinstance(exc, AudioTimeoutError):
        return "decode_timeout"
    if isinstance(exc, CorruptedAudioError):
        return "corrupted_audio"
    if isinstance(exc, AudioTooLargeError):
        return "upload_too_large"
    return "invalid_audio"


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
        logger.exception("Invalid inference output sanitized contact_id=%s reason=invalid_model_output", contact_id)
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


@app.get("/readyz", response_model=ReadinessResponse)
async def readyz() -> JSONResponse | ReadinessResponse:
    is_ready = predictor.is_ready
    payload = ReadinessResponse(
        ready=is_ready,
        models=predictor.model_statuses(),
    )
    if not is_ready:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    audio: Annotated[UploadFile, File(description="Audio recording to analyze")],
    contact_id: Annotated[str | None, Form(description="Optional caller UUID")] = None,
) -> AnalyzeResponse:
    t_total = time.perf_counter()
    resolved_contact_id = _resolve_contact_id(contact_id)
    logger.info(
        "Request received contact_id=%s content_type=%s",
        resolved_contact_id,
        audio.content_type or "unknown",
    )

    try:
        t_val = time.perf_counter()
        raw = await _read_upload_bounded(audio, max_bytes=MAX_AUDIO_BYTES)
        validate_audio_bytes(raw, max_bytes=MAX_AUDIO_BYTES)
        validation_ms = int((time.perf_counter() - t_val) * 1000)
        logger.info(
            "Audio validation completed contact_id=%s bytes=%d validation_ms=%d",
            resolved_contact_id,
            len(raw),
            validation_ms,
        )

        audio_data = await asyncio.wait_for(
            run_in_threadpool(ingest_audio, raw, max_bytes=MAX_AUDIO_BYTES),
            timeout=INGEST_TIMEOUT_SECONDS,
        )
    except AudioTooLargeError as exc:
        logger.warning(
            "Audio validation failed contact_id=%s reason=upload_too_large processing_ms=%d",
            resolved_contact_id,
            int((time.perf_counter() - t_total) * 1000),
        )
        raise HTTPException(status_code=413, detail="Uploaded audio exceeds maximum allowed size") from exc
    except AudioTimeoutError as exc:
        logger.error(
            "Audio decoding timed out contact_id=%s reason=decode_timeout processing_ms=%d",
            resolved_contact_id,
            int((time.perf_counter() - t_total) * 1000),
        )
        raise HTTPException(status_code=504, detail="Audio processing timed out") from exc
    except TimeoutError as exc:
        logger.error(
            "Audio preprocessing timed out contact_id=%s reason=ingest_timeout processing_ms=%d",
            resolved_contact_id,
            int((time.perf_counter() - t_total) * 1000),
        )
        raise HTTPException(status_code=504, detail="Audio processing timed out") from exc
    except AudioValidationError as exc:
        reason = _classify_audio_error(exc)
        total_ms = int((time.perf_counter() - t_total) * 1000)
        logger.warning(
            "Audio validation/decoding rejected contact_id=%s reason=%s processing_ms=%d",
            resolved_contact_id,
            reason,
            total_ms,
        )
        return AnalyzeResponse(
            contact_id=resolved_contact_id,
            gender=GenderAttribute(),
            age_bracket=AgeBracketAttribute(),
            language=LanguageAttribute(),
            processing_ms=total_ms,
            audio_quality="insufficient",
        )
    finally:
        await audio.close()

    quality_reasons = ",".join(audio_data.quality_report.reasons) if audio_data.quality_report and audio_data.quality_report.reasons else "none"
    logger.info(
        "Audio preprocessing completed contact_id=%s quality=%s duration_s=%.2f decode_ms=%d preprocess_ms=%d reasons=%s",
        resolved_contact_id,
        audio_data.quality,
        audio_data.duration_sec,
        audio_data.decode_ms,
        audio_data.preprocess_ms,
        quality_reasons,
    )

    attrs: dict | None = None
    inference_ms = 0
    if audio_data.quality == "insufficient":
        logger.info(
            "Language inference skipped contact_id=%s reason=insufficient_audio_quality inference_ms=0",
            resolved_contact_id,
        )
    else:
        t_inf = time.perf_counter()
        try:
            attrs = await asyncio.wait_for(
                run_in_threadpool(predictor.predict_audio, audio_data),
                timeout=INFERENCE_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            inference_ms = int((time.perf_counter() - t_inf) * 1000)
            logger.error(
                "Language inference timed out contact_id=%s reason=inference_timeout inference_ms=%d",
                resolved_contact_id,
                inference_ms,
            )
            raise HTTPException(status_code=504, detail="Language inference timed out")
        except Exception:
            inference_ms = int((time.perf_counter() - t_inf) * 1000)
            logger.exception(
                "Language inference failed contact_id=%s reason=inference_exception inference_ms=%d",
                resolved_contact_id,
                inference_ms,
            )
            attrs = None
        else:
            inference_ms = int((time.perf_counter() - t_inf) * 1000)

    processing_ms = int((time.perf_counter() - t_total) * 1000)
    response = _build_safe_response(
        contact_id=resolved_contact_id,
        attrs=attrs,
        processing_ms=processing_ms,
        audio_quality=audio_data.quality,
    )
    if audio_data.quality != "insufficient":
        logger.info(
            "Inference completed contact_id=%s lang=%s lang_conf=%.4f gender=%s gender_conf=%.4f inference_ms=%d",
            resolved_contact_id,
            response.language.prediction,
            response.language.confidence,
            response.gender.prediction,
            response.gender.confidence,
            inference_ms,
        )
    logger.info(
        "Request completed contact_id=%s quality=%s decode_ms=%d preprocess_ms=%d inference_ms=%d processing_ms=%d",
        resolved_contact_id,
        response.audio_quality,
        audio_data.decode_ms,
        audio_data.preprocess_ms,
        inference_ms,
        response.processing_ms,
    )
    return response


@app.websocket("/ws/analyze")
async def websocket_analyze(websocket: WebSocket) -> None:
    """Stream continuous audio chunks over WebSocket with non-overlapping progressive inference."""
    await websocket.accept()
    session = StreamingSession()
    send_lock = asyncio.Lock()
    inference_task: asyncio.Task[None] | None = None
    logger.info("WebSocket connected contact_id=%s", session.contact_id)

    async def _send_json_safe(payload: dict) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    async def _cancel_active_inference() -> None:
        nonlocal inference_task
        if inference_task is not None and not inference_task.done():
            inference_task.cancel()
            try:
                await inference_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        inference_task = None

    async def _run_progressive_job(snapshot: InferenceSnapshot) -> None:
        try:
            partial_event = await asyncio.wait_for(
                run_in_threadpool(session.analyze_snapshot, snapshot, predictor, final=False),
                timeout=INGEST_TIMEOUT_SECONDS + INFERENCE_TIMEOUT_SECONDS,
            )
            await _send_json_safe(partial_event)
        except asyncio.CancelledError:
            raise
        except StreamProtocolError as exc:
            logger.warning(
                "WebSocket progressive error contact_id=%s code=%s",
                session.contact_id,
                exc.code,
            )
            await _send_json_safe(
                {
                    "event": "error",
                    "code": exc.code,
                    "message": exc.message,
                    "contact_id": session.contact_id,
                }
            )
        except TimeoutError:
            logger.error("WebSocket progressive timeout contact_id=%s", session.contact_id)
            await _send_json_safe(
                {
                    "event": "error",
                    "code": "processing_timeout",
                    "message": "Streaming audio processing timed out",
                    "contact_id": session.contact_id,
                }
            )
        except Exception:
            logger.exception("WebSocket progressive inference failed contact_id=%s", session.contact_id)
            await _send_json_safe(
                {
                    "event": "error",
                    "code": "inference_error",
                    "message": "Language inference failed",
                    "contact_id": session.contact_id,
                }
            )

    async def _handle_post_chunk() -> None:
        nonlocal inference_task
        if not session.should_run_progressive_inference():
            await _send_json_safe(
                {
                    "event": "status",
                    "status": "buffering",
                    "contact_id": session.contact_id,
                    "chunks_received": session.chunks_received,
                    "buffered_bytes": session.buffered_bytes,
                    "buffered_duration_sec": round(session.buffered_duration_sec, 3),
                }
            )
            return

        if inference_task is not None and not inference_task.done():
            # Prevent duplicate or overlapping inference jobs for the same client
            await _send_json_safe(
                {
                    "event": "status",
                    "status": "inference_in_progress",
                    "contact_id": session.contact_id,
                    "chunks_received": session.chunks_received,
                    "buffered_bytes": session.buffered_bytes,
                    "buffered_duration_sec": round(session.buffered_duration_sec, 3),
                }
            )
            return

        snapshot = session.snapshot_for_inference(final=False)
        await _send_json_safe(
            {
                "event": "status",
                "status": "analyzing",
                "contact_id": session.contact_id,
                "chunks_received": snapshot.chunks_received,
                "buffered_bytes": session.buffered_bytes,
                "buffered_duration_sec": round(session.buffered_duration_sec, 3),
            }
        )
        inference_task = asyncio.create_task(_run_progressive_job(snapshot))

    await _send_json_safe(
        {
            "event": "connected",
            "contact_id": session.contact_id,
            "max_chunk_bytes": session.max_chunk_bytes,
            "max_session_bytes": session.max_session_bytes,
            "sample_rate": session.sample_rate,
        }
    )

    try:
        while True:
            message = await websocket.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            try:
                if message.get("text") is not None:
                    try:
                        payload = json.loads(message["text"])
                    except json.JSONDecodeError as exc:
                        raise StreamProtocolError("invalid_json", "Text frame must contain valid JSON") from exc

                    parsed = parse_ws_control_payload(payload)

                    if isinstance(parsed, WsStartMessage):
                        await _cancel_active_inference()
                        session.configure(parsed)
                        await _send_json_safe(
                            {
                                "event": "status",
                                "status": "configured",
                                "contact_id": session.contact_id,
                                "format": session.audio_format,
                                "sample_rate": session.sample_rate,
                                "channels": session.channels,
                            }
                        )
                    elif isinstance(parsed, WsControlMessage):
                        if parsed.type == "reset":
                            await _cancel_active_inference()
                            session.reset_buffers()
                            await _send_json_safe(
                                {
                                    "event": "status",
                                    "status": "reset",
                                    "contact_id": session.contact_id,
                                    "chunks_received": 0,
                                    "buffered_bytes": 0,
                                    "buffered_duration_sec": 0.0,
                                }
                            )
                        else:  # "end"
                            if inference_task is not None and not inference_task.done():
                                try:
                                    await inference_task
                                except Exception:
                                    pass
                            inference_task = None

                            final_snapshot = session.snapshot_for_inference(final=True)
                            final_event = await asyncio.wait_for(
                                run_in_threadpool(
                                    session.analyze_snapshot,
                                    final_snapshot,
                                    predictor,
                                    final=True,
                                ),
                                timeout=INGEST_TIMEOUT_SECONDS + INFERENCE_TIMEOUT_SECONDS,
                            )
                            await _send_json_safe(final_event)
                            session.reset_buffers()
                    elif isinstance(parsed, WsAudioChunkMessage):
                        raw = decode_base64_chunk(parsed.data, max_chunk_bytes=session.max_chunk_bytes)
                        session.append_chunk(
                            raw,
                            seq=parsed.seq,
                            chunk_format=parsed.format,
                            sample_rate=parsed.sample_rate,
                            channels=parsed.channels,
                        )
                        await _handle_post_chunk()

                elif message.get("bytes") is not None:
                    raw = message["bytes"]
                    session.append_chunk(raw)
                    await _handle_post_chunk()
                else:
                    raise StreamProtocolError("invalid_message_type", "Unsupported WebSocket frame type")

            except StreamProtocolError as exc:
                logger.warning(
                    "WebSocket protocol error contact_id=%s code=%s",
                    session.contact_id,
                    exc.code,
                )
                await _send_json_safe(
                    {
                        "event": "error",
                        "code": exc.code,
                        "message": exc.message,
                        "contact_id": session.contact_id,
                    }
                )
            except TimeoutError:
                logger.error("WebSocket inference timeout contact_id=%s", session.contact_id)
                await _send_json_safe(
                    {
                        "event": "error",
                        "code": "processing_timeout",
                        "message": "Streaming audio processing timed out",
                        "contact_id": session.contact_id,
                    }
                )
            except Exception:
                logger.exception("WebSocket processing error contact_id=%s", session.contact_id)
                await _send_json_safe(
                    {
                        "event": "error",
                        "code": "internal_error",
                        "message": "Unable to process audio chunk",
                        "contact_id": session.contact_id,
                    }
                )
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected contact_id=%s", session.contact_id)
    finally:
        await _cancel_active_inference()
        session.clear()
        logger.info("WebSocket session cleaned up contact_id=%s", session.contact_id)
