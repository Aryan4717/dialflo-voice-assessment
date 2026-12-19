"""Per-connection WebSocket audio streaming session and protocol schemas.

Each WebSocket client gets an isolated `StreamingSession` instance with bounded
in-memory buffering (never written to disk or shared across connections).
Audio decoding, normalization, and quality checks reuse `app/audio.py` directly.
"""
from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
import logging
import os
import time
from typing import Literal
import uuid

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.audio import (
    AudioData,
    AudioValidationError,
    MAX_AUDIO_BYTES,
    TARGET_SR,
    UnsupportedAudioError,
    ingest_audio,
    preprocess_waveform,
)
from app.inference import Predictor
from app.models import (
    AgeBracketAttribute,
    AnalyzeResponse,
    GenderAttribute,
    LanguageAttribute,
)

logger = logging.getLogger(__name__)

WS_MAX_CHUNK_BYTES = int(os.getenv("WS_MAX_CHUNK_BYTES", str(1024 * 1024)))  # 1 MiB per chunk
WS_MAX_SESSION_BYTES = int(os.getenv("WS_MAX_SESSION_BYTES", str(MAX_AUDIO_BYTES)))  # 25 MiB default
WS_MAX_BUFFER_BYTES = int(os.getenv("WS_MAX_BUFFER_BYTES", str(WS_MAX_SESSION_BYTES)))
WS_MAX_PENDING_CHUNKS = int(os.getenv("WS_MAX_PENDING_CHUNKS", "16"))
WS_WINDOW_SECONDS = float(os.getenv("WS_WINDOW_SECONDS", "6.0"))
WS_MIN_ANALYZE_SECONDS = float(os.getenv("WS_MIN_ANALYZE_SECONDS", "0.5"))
WS_INFER_STEP_SECONDS = float(os.getenv("WS_INFER_STEP_SECONDS", "1.0"))

StreamAudioFormat = Literal["pcm_s16le", "pcm_f32le", "encoded"]

_CONTAINER_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"RIFF",
    b"OggS",
    b"fLaC",
    b"ID3",
    b"\x1a\x45\xdf\xa3",  # WebM / Matroska
)


class StreamProtocolError(ValueError):
    """Raised when an incoming WebSocket message or chunk violates protocol limits."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class WsStartMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["start"]
    contact_id: str | None = None
    format: StreamAudioFormat = "pcm_s16le"
    sample_rate: int = Field(default=TARGET_SR, ge=8000, le=96000)
    channels: int = Field(default=1, ge=1, le=8)

    @field_validator("contact_id")
    @classmethod
    def _validate_uuid(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return str(uuid.UUID(value.strip()))


class WsAudioChunkMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["audio_chunk"]
    data: str = Field(min_length=1)
    seq: int | None = Field(default=None, ge=0)
    format: StreamAudioFormat | None = None
    sample_rate: int | None = Field(default=None, ge=8000, le=96000)
    channels: int | None = Field(default=None, ge=1, le=8)


class WsControlMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["end", "reset"]


def parse_ws_control_payload(payload: object) -> WsStartMessage | WsAudioChunkMessage | WsControlMessage:
    """Validate an incoming JSON control or audio_chunk message."""
    if not isinstance(payload, dict):
        raise StreamProtocolError("invalid_message", "Message payload must be a JSON object")

    msg_type = payload.get("type")
    if not isinstance(msg_type, str):
        raise StreamProtocolError("invalid_message", "Message must include a string 'type' field")

    try:
        if msg_type == "start":
            return WsStartMessage.model_validate(payload)
        if msg_type == "audio_chunk":
            return WsAudioChunkMessage.model_validate(payload)
        if msg_type in ("end", "reset"):
            return WsControlMessage.model_validate(payload)
    except ValidationError as exc:
        raise StreamProtocolError("invalid_message", f"Invalid '{msg_type}' message payload") from exc

    raise StreamProtocolError("unsupported_message_type", f"Unsupported message type: '{msg_type}'")


def decode_base64_chunk(encoded: str, max_chunk_bytes: int = WS_MAX_CHUNK_BYTES) -> bytes:
    """Decode base64 audio payload while enforcing chunk byte limits."""
    max_b64_len = ((max_chunk_bytes + 2) // 3) * 4 + 16
    if len(encoded) > max_b64_len:
        raise StreamProtocolError(
            "chunk_too_large",
            f"Audio chunk exceeds maximum size of {max_chunk_bytes} bytes",
        )
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise StreamProtocolError("invalid_chunk_encoding", "Chunk 'data' must be valid base64") from exc

    if not raw:
        raise StreamProtocolError("empty_chunk", "Audio chunk must not be empty")
    if len(raw) > max_chunk_bytes:
        raise StreamProtocolError(
            "chunk_too_large",
            f"Audio chunk exceeds maximum size of {max_chunk_bytes} bytes",
        )
    return raw


def _looks_like_container_header(raw: bytes) -> bool:
    if any(raw.startswith(prefix) for prefix in _CONTAINER_MAGIC_PREFIXES):
        return True
    if len(raw) >= 8 and raw[4:8] == b"ftyp":
        return True
    return False


_PendingChunk = tuple[bytes, StreamAudioFormat | None, int | None, int | None]


@dataclass(frozen=True, slots=True)
class InferenceSnapshot:
    """Immutable buffer snapshot passed safely to threadpool inference."""

    audio_format: StreamAudioFormat
    sample_rate: int
    chunks_received: int
    pcm_samples: np.ndarray | None = None
    encoded_bytes: bytes | None = None


class StreamingSession:
    """Isolated per-connection in-memory audio buffer and inference coordinator."""

    def __init__(
        self,
        *,
        contact_id: str | None = None,
        max_chunk_bytes: int | None = None,
        max_session_bytes: int | None = None,
        max_buffer_bytes: int | None = None,
        window_seconds: float | None = None,
        min_analyze_seconds: float | None = None,
        infer_step_seconds: float | None = None,
    ) -> None:
        self.contact_id = contact_id or str(uuid.uuid4())
        self.max_chunk_bytes = WS_MAX_CHUNK_BYTES if max_chunk_bytes is None else max_chunk_bytes
        self.max_session_bytes = WS_MAX_SESSION_BYTES if max_session_bytes is None else max_session_bytes
        default_buf = min(self.max_session_bytes, WS_MAX_BUFFER_BYTES)
        self.max_buffer_bytes = default_buf if max_buffer_bytes is None else max_buffer_bytes
        self.window_seconds = WS_WINDOW_SECONDS if window_seconds is None else window_seconds
        self.min_analyze_seconds = (
            WS_MIN_ANALYZE_SECONDS if min_analyze_seconds is None else min_analyze_seconds
        )
        self.infer_step_seconds = WS_INFER_STEP_SECONDS if infer_step_seconds is None else infer_step_seconds

        self.audio_format: StreamAudioFormat = "pcm_s16le"
        self.sample_rate: int = TARGET_SR
        self.channels: int = 1
        self._format_locked = False

        self.chunks_received: int = 0
        self.total_bytes_received: int = 0
        self._pcm_buffer = np.empty((0,), dtype=np.float32)
        self._encoded_chunks: list[bytes] = []
        self._encoded_bytes: int = 0
        self._pending_seq_chunks: dict[int, _PendingChunk] = {}
        self._pending_bytes: int = 0
        self._next_seq: int | None = None
        self._total_pcm_seconds: float = 0.0
        self._last_inferred_seconds: float = 0.0

    def configure(self, msg: WsStartMessage) -> None:
        if msg.contact_id:
            self.contact_id = msg.contact_id
        self.audio_format = msg.format
        self.sample_rate = msg.sample_rate
        self.channels = msg.channels
        self._format_locked = True
        self.reset_buffers()

    def reset_buffers(self) -> None:
        self._pcm_buffer = np.empty((0,), dtype=np.float32)
        self._encoded_chunks.clear()
        self._encoded_bytes = 0
        self._pending_seq_chunks.clear()
        self._pending_bytes = 0
        self._next_seq = None
        self.chunks_received = 0
        self.total_bytes_received = 0
        self._total_pcm_seconds = 0.0
        self._last_inferred_seconds = 0.0

    def clear(self) -> None:
        """Release all in-memory audio buffers immediately on disconnect."""
        self.reset_buffers()

    @property
    def buffered_bytes(self) -> int:
        if self.audio_format == "encoded":
            return self._encoded_bytes + self._pending_bytes
        return int(self._pcm_buffer.nbytes) + self._pending_bytes

    @property
    def buffered_duration_sec(self) -> float:
        if self.audio_format == "encoded":
            return 0.0
        return float(self._pcm_buffer.size) / float(self.sample_rate)

    def append_chunk(
        self,
        raw: bytes,
        *,
        seq: int | None = None,
        chunk_format: StreamAudioFormat | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> None:
        """Validate, sequence-order, and buffer an incoming audio chunk in memory."""
        if not raw:
            raise StreamProtocolError("empty_chunk", "Audio chunk must not be empty")
        if len(raw) > self.max_chunk_bytes:
            raise StreamProtocolError(
                "chunk_too_large",
                f"Audio chunk exceeds maximum size of {self.max_chunk_bytes} bytes",
            )
        if self.total_bytes_received + self._pending_bytes + len(raw) > self.max_session_bytes:
            raise StreamProtocolError(
                "session_limit_exceeded",
                f"Total buffered audio exceeds session limit of {self.max_session_bytes} bytes",
            )
        if self._encoded_bytes + self._pending_bytes + len(raw) > self.max_buffer_bytes and (
            chunk_format == "encoded" or self.audio_format == "encoded" or self._looks_encoded_next(raw)
        ):
            raise StreamProtocolError(
                "buffer_limit_exceeded",
                f"Buffered audio exceeds buffer limit of {self.max_buffer_bytes} bytes",
            )

        if seq is not None:
            if self._next_seq is None:
                self._next_seq = 0
            if seq < self._next_seq or seq in self._pending_seq_chunks:
                raise StreamProtocolError(
                    "duplicate_or_stale_chunk",
                    f"Duplicate or out-of-order chunk sequence {seq} (expected >= {self._next_seq})",
                )

            if seq > self._next_seq:
                if len(self._pending_seq_chunks) >= WS_MAX_PENDING_CHUNKS:
                    raise StreamProtocolError(
                        "reorder_buffer_full",
                        "Too many out-of-order chunks pending",
                    )
                if self.buffered_bytes + len(raw) > self.max_buffer_bytes:
                    raise StreamProtocolError(
                        "buffer_limit_exceeded",
                        f"Buffered audio exceeds buffer limit of {self.max_buffer_bytes} bytes",
                    )
                self._pending_seq_chunks[seq] = (raw, chunk_format, sample_rate, channels)
                self._pending_bytes += len(raw)
                return

            # In-order chunk: commit it, then drain any contiguous pending chunks
            self._commit_chunk(raw, chunk_format=chunk_format, sample_rate=sample_rate, channels=channels)
            self._next_seq = seq + 1
            while self._next_seq in self._pending_seq_chunks:
                p_raw, p_fmt, p_sr, p_ch = self._pending_seq_chunks.pop(self._next_seq)
                self._pending_bytes -= len(p_raw)
                self._commit_chunk(p_raw, chunk_format=p_fmt, sample_rate=p_sr, channels=p_ch)
                self._next_seq += 1
            return

        self._commit_chunk(raw, chunk_format=chunk_format, sample_rate=sample_rate, channels=channels)

    def _looks_encoded_next(self, raw: bytes) -> bool:
        return not self._format_locked and self.chunks_received == 0 and _looks_like_container_header(raw)

    def _commit_chunk(
        self,
        raw: bytes,
        *,
        chunk_format: StreamAudioFormat | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> None:
        if chunk_format is not None:
            self.audio_format = chunk_format
            self._format_locked = True
        elif self._looks_encoded_next(raw):
            self.audio_format = "encoded"
            self._format_locked = True

        if sample_rate is not None:
            self.sample_rate = sample_rate
        if channels is not None:
            self.channels = channels

        if self.audio_format == "encoded":
            if self._encoded_bytes + len(raw) > self.max_buffer_bytes:
                raise StreamProtocolError(
                    "buffer_limit_exceeded",
                    f"Buffered audio exceeds buffer limit of {self.max_buffer_bytes} bytes",
                )
            self._encoded_chunks.append(raw)
            self._encoded_bytes += len(raw)
        else:
            samples = self._decode_pcm_chunk(raw)
            max_samples = max(1, min(int(self.window_seconds * self.sample_rate), self.max_buffer_bytes // 4))
            combined = np.concatenate([self._pcm_buffer, samples])
            if combined.size > max_samples:
                combined = combined[-max_samples:]
            self._pcm_buffer = np.ascontiguousarray(combined, dtype=np.float32)
            self._total_pcm_seconds += float(samples.size) / float(self.sample_rate)

        self.chunks_received += 1
        self.total_bytes_received += len(raw)

    def flush_pending(self) -> None:
        """Flush any remaining out-of-order chunks in ascending sequence order on stream end."""
        if not self._pending_seq_chunks:
            return
        for seq_num in sorted(self._pending_seq_chunks):
            p_raw, p_fmt, p_sr, p_ch = self._pending_seq_chunks.pop(seq_num)
            self._pending_bytes -= len(p_raw)
            self._commit_chunk(p_raw, chunk_format=p_fmt, sample_rate=p_sr, channels=p_ch)
            self._next_seq = seq_num + 1

    def _decode_pcm_chunk(self, raw: bytes) -> np.ndarray:
        if self.audio_format == "pcm_s16le":
            frame_bytes = 2 * self.channels
            if len(raw) % frame_bytes != 0:
                raise StreamProtocolError(
                    "invalid_pcm_chunk",
                    f"PCM int16 chunk byte length must be a multiple of {frame_bytes}",
                )
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif self.audio_format == "pcm_f32le":
            frame_bytes = 4 * self.channels
            if len(raw) % frame_bytes != 0:
                raise StreamProtocolError(
                    "invalid_pcm_chunk",
                    f"PCM float32 chunk byte length must be a multiple of {frame_bytes}",
                )
            arr = np.frombuffer(raw, dtype=np.float32).copy()
            if not np.isfinite(arr).all():
                raise StreamProtocolError("invalid_pcm_chunk", "PCM chunk contains non-finite values")
        else:
            raise StreamProtocolError("invalid_pcm_chunk", f"Unsupported PCM format: {self.audio_format}")

        if self.channels > 1:
            arr = arr.reshape(-1, self.channels).mean(axis=1, dtype=np.float32)
        return arr

    def should_run_progressive_inference(self) -> bool:
        if self.audio_format == "encoded":
            return self._encoded_bytes >= 8192 and (
                self.chunks_received == 1 or self.chunks_received % 2 == 0
            )
        if self.buffered_duration_sec < self.min_analyze_seconds:
            return False
        return (self._total_pcm_seconds - self._last_inferred_seconds) >= self.infer_step_seconds

    def snapshot_for_inference(self, *, final: bool = False) -> InferenceSnapshot:
        """Capture an immutable buffer snapshot so threadpool inference never races with chunk writes."""
        if final:
            self.flush_pending()
        if self.audio_format == "encoded":
            return InferenceSnapshot(
                audio_format="encoded",
                sample_rate=self.sample_rate,
                chunks_received=self.chunks_received,
                encoded_bytes=b"".join(self._encoded_chunks),
            )
        self._last_inferred_seconds = self._total_pcm_seconds
        return InferenceSnapshot(
            audio_format=self.audio_format,
            sample_rate=self.sample_rate,
            chunks_received=self.chunks_received,
            pcm_samples=self._pcm_buffer.copy(),
        )

    def analyze_snapshot(
        self,
        snapshot: InferenceSnapshot,
        predictor: Predictor,
        *,
        final: bool = False,
    ) -> dict:
        """Run shared preprocessing + attribute inference on an immutable snapshot."""
        t0 = time.perf_counter()
        event_name = "final" if final else "partial"

        audio_data: AudioData
        if snapshot.audio_format == "encoded":
            combined_bytes = snapshot.encoded_bytes or b""
            if not combined_bytes:
                return self._insufficient_event(
                    event=event_name,
                    is_final=final,
                    chunks_received=snapshot.chunks_received,
                    processing_ms=0,
                    duration_sec=0.0,
                )
            try:
                audio_data = ingest_audio(combined_bytes, max_bytes=self.max_session_bytes)
            except UnsupportedAudioError as exc:
                raise StreamProtocolError("unsupported_audio", str(exc)) from exc
            except AudioValidationError:
                processing_ms = int((time.perf_counter() - t0) * 1000)
                if final:
                    return self._insufficient_event(
                        event="final",
                        is_final=True,
                        chunks_received=snapshot.chunks_received,
                        processing_ms=processing_ms,
                        duration_sec=0.0,
                    )
                return {
                    "event": "status",
                    "status": "buffering",
                    "contact_id": self.contact_id,
                    "chunks_received": snapshot.chunks_received,
                    "buffered_bytes": len(combined_bytes),
                    "buffered_duration_sec": 0.0,
                    "incomplete_segment": True,
                }
        else:
            pcm = snapshot.pcm_samples
            if pcm is None or pcm.size == 0:
                return self._insufficient_event(
                    event=event_name,
                    is_final=final,
                    chunks_received=snapshot.chunks_received,
                    processing_ms=0,
                    duration_sec=0.0,
                )
            audio_data = preprocess_waveform(pcm, orig_sr=snapshot.sample_rate, target_sr=TARGET_SR)

        if audio_data.quality == "insufficient":
            return self._insufficient_event(
                event=event_name,
                is_final=final,
                chunks_received=snapshot.chunks_received,
                processing_ms=int((time.perf_counter() - t0) * 1000),
                duration_sec=audio_data.duration_sec,
            )

        try:
            attrs = predictor.predict_audio(audio_data)
        except Exception as exc:
            logger.exception("Streaming inference failed contact_id=%s", self.contact_id)
            raise StreamProtocolError("inference_error", "Language inference failed") from exc

        processing_ms = int((time.perf_counter() - t0) * 1000)

        def _to_validatable(val: object) -> object:
            return val.model_dump() if isinstance(val, BaseModel) else val

        try:
            validated = AnalyzeResponse.model_validate(
                {
                    "contact_id": self.contact_id,
                    "gender": _to_validatable(attrs.get("gender", GenderAttribute())),
                    "age_bracket": _to_validatable(attrs.get("age_bracket", AgeBracketAttribute())),
                    "language": _to_validatable(attrs.get("language", LanguageAttribute())),
                    "processing_ms": processing_ms,
                    "audio_quality": audio_data.quality,
                }
            )
        except ValidationError:
            logger.exception("Sanitized invalid streaming inference output contact_id=%s", self.contact_id)
            validated = AnalyzeResponse(
                contact_id=self.contact_id,
                processing_ms=processing_ms,
                audio_quality=audio_data.quality if audio_data.quality in ("good", "degraded") else "insufficient",
            )

        payload = validated.model_dump()
        payload["event"] = event_name
        payload["is_final"] = final
        payload["chunks_received"] = snapshot.chunks_received
        payload["buffered_duration_sec"] = round(audio_data.duration_sec, 3)
        return payload

    def analyze_buffered(self, predictor: Predictor, *, final: bool = False) -> dict:
        """Convenience wrapper snapshotting current buffers and analyzing them."""
        snapshot = self.snapshot_for_inference(final=final)
        return self.analyze_snapshot(snapshot, predictor, final=final)

    def _insufficient_event(
        self,
        *,
        event: str,
        is_final: bool,
        chunks_received: int,
        processing_ms: int,
        duration_sec: float,
    ) -> dict:
        validated = AnalyzeResponse(
            contact_id=self.contact_id,
            gender=GenderAttribute(),
            age_bracket=AgeBracketAttribute(),
            language=LanguageAttribute(),
            processing_ms=max(0, processing_ms),
            audio_quality="insufficient",
        )
        payload = validated.model_dump()
        payload["event"] = event
        payload["is_final"] = is_final
        payload["chunks_received"] = chunks_received
        payload["buffered_duration_sec"] = round(duration_sec, 3)
        return payload
