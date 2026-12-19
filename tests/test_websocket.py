"""Tests for WS /ws/analyze progressive inference, status events, overlap guard, and cleanup."""
from __future__ import annotations

import base64
import io
import threading
import time
import uuid
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.audio import TARGET_SR
import app.main as main_module
from app.main import app
from app.models import AgeBracketAttribute, GenderAttribute, LanguageAttribute
import app.streaming as streaming_module


def _make_pcm16_chunk(duration_sec: float, sr: int = TARGET_SR, freq: float = 240.0, amp: float = 0.4) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    wave_f = amp * np.sin(2.0 * np.pi * freq * t)
    return np.clip(np.round(wave_f * 32767.0), -32768, 32767).astype(np.int16).tobytes()


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = TARGET_SR) -> bytes:
    pcm = _make_pcm16_chunk(duration_sec, sr=sr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _mock_ws_predictor(monkeypatch):
    monkeypatch.setattr(
        main_module.predictor,
        "predict_audio",
        lambda _audio: {
            "gender": GenderAttribute(),
            "age_bracket": AgeBracketAttribute(),
            "language": LanguageAttribute(prediction="en", confidence=0.91),
        },
    )


def _receive_until_event(ws, target_event: str) -> list[dict]:
    """Read events sequentially until `target_event` arrives."""
    seen: list[dict] = []
    for _ in range(10):
        evt = ws.receive_json()
        seen.append(evt)
        if evt.get("event") == target_event:
            return seen
    raise AssertionError(f"Did not receive event '{target_event}', saw: {seen}")


def test_ws_binary_pcm_streaming_progressive_and_final():
    client = TestClient(app)
    custom_cid = str(uuid.uuid4())

    with client.websocket_connect("/ws/analyze") as ws:
        connected = ws.receive_json()
        assert connected["event"] == "connected"
        uuid.UUID(connected["contact_id"])

        ws.send_json(
            {
                "type": "start",
                "contact_id": custom_cid,
                "format": "pcm_s16le",
                "sample_rate": 16000,
                "channels": 1,
            }
        )
        cfg_evt = ws.receive_json()
        assert cfg_evt["event"] == "status"
        assert cfg_evt["status"] == "configured"

        # First 0.3s chunk -> below minimum duration -> buffering
        ws.send_bytes(_make_pcm16_chunk(0.3))
        buf_evt = ws.receive_json()
        assert buf_evt["event"] == "status"
        assert buf_evt["status"] == "buffering"
        assert buf_evt["chunks_received"] == 1

        # Next 1.3s chunk -> status 'analyzing' followed by 'partial' (is_final=False)
        ws.send_bytes(_make_pcm16_chunk(1.3))
        events = _receive_until_event(ws, "partial")
        assert any(e.get("event") == "status" and e.get("status") == "analyzing" for e in events)
        partial = events[-1]
        assert partial["event"] == "partial"
        assert partial["is_final"] is False
        assert partial["contact_id"] == custom_cid
        assert partial["audio_quality"] == "good"
        assert partial["language"] == {"prediction": "en", "confidence": 0.91}
        assert partial["chunks_received"] == 2
        assert partial["processing_ms"] >= 0

        # End stream -> 'final' (is_final=True) and buffers reset afterward
        ws.send_json({"type": "end"})
        final = ws.receive_json()
        assert final["event"] == "final"
        assert final["is_final"] is True
        assert final["contact_id"] == custom_cid
        assert final["language"] == {"prediction": "en", "confidence": 0.91}

        # Sending another end right after stream completed has empty cleared buffer
        ws.send_json({"type": "end"})
        after_end = ws.receive_json()
        assert after_end["event"] == "final"
        assert after_end["is_final"] is True
        assert after_end["audio_quality"] == "insufficient"


def test_ws_json_base64_chunks_and_reset():
    client = TestClient(app)
    chunk_b64 = base64.b64encode(_make_pcm16_chunk(1.6)).decode("ascii")

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected
        ws.send_json({"type": "audio_chunk", "data": chunk_b64, "seq": 0, "format": "pcm_s16le"})
        partial = _receive_until_event(ws, "partial")[-1]
        assert partial["event"] == "partial"
        assert partial["is_final"] is False
        assert partial["language"]["prediction"] == "en"

        ws.send_json({"type": "reset"})
        reset_evt = ws.receive_json()
        assert reset_evt["event"] == "status"
        assert reset_evt["status"] == "reset"
        assert reset_evt["chunks_received"] == 0

        ws.send_json({"type": "end"})
        final = ws.receive_json()
        assert final["event"] == "final"
        assert final["is_final"] is True
        assert final["audio_quality"] == "insufficient"
        assert final["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_ws_encoded_wav_chunks_supported():
    client = TestClient(app)
    wav_bytes = _make_wav_bytes(duration_sec=2.0)

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected
        ws.send_bytes(wav_bytes)
        evt = _receive_until_event(ws, "partial")[-1]
        assert evt["event"] == "partial"
        assert evt["is_final"] is False
        assert evt["audio_quality"] == "good"
        assert evt["language"] == {"prediction": "en", "confidence": 0.91}


def test_ws_prevents_overlapping_inference_jobs_for_same_client(monkeypatch):
    gate_started = threading.Event()
    gate_release = threading.Event()
    concurrent_count = 0
    max_concurrent = 0
    total_calls = 0

    def _slow_predict(_audio):
        nonlocal concurrent_count, max_concurrent, total_calls
        total_calls += 1
        concurrent_count += 1
        max_concurrent = max(max_concurrent, concurrent_count)
        if total_calls == 1:
            gate_started.set()
            gate_release.wait(timeout=3.0)
        concurrent_count -= 1
        return {
            "gender": GenderAttribute(),
            "age_bracket": AgeBracketAttribute(),
            "language": LanguageAttribute(prediction="en", confidence=0.92),
        }

    monkeypatch.setattr(main_module.predictor, "predict_audio", _slow_predict)
    client = TestClient(app)

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected

        # Chunk 1 launches progressive inference task (blocks on gate_release)
        ws.send_bytes(_make_pcm16_chunk(1.5))
        analyzing_evt = ws.receive_json()
        assert analyzing_evt == {
            "event": "status",
            "status": "analyzing",
            "contact_id": analyzing_evt["contact_id"],
            "chunks_received": 1,
            "buffered_bytes": analyzing_evt["buffered_bytes"],
            "buffered_duration_sec": analyzing_evt["buffered_duration_sec"],
        }
        assert gate_started.wait(timeout=2.0)

        # Chunk 2 arrives while job 1 is running -> emits inference_in_progress (no overlapping job!)
        ws.send_bytes(_make_pcm16_chunk(1.5))
        busy_evt = ws.receive_json()
        assert busy_evt["event"] == "status"
        assert busy_evt["status"] == "inference_in_progress"
        assert busy_evt["chunks_received"] == 2

        # Unblock progressive job -> partial arrives, then end -> final runs on all 3.0s
        gate_release.set()
        partial_evt = ws.receive_json()
        assert partial_evt["event"] == "partial"
        assert partial_evt["is_final"] is False

        ws.send_json({"type": "end"})
        final_evt = ws.receive_json()
        assert final_evt["event"] == "final"
        assert final_evt["is_final"] is True
        assert final_evt["chunks_received"] == 2
        assert abs(final_evt["buffered_duration_sec"] - 3.0) < 0.05

    assert max_concurrent == 1
    assert total_calls == 2  # 1 progressive + 1 final, never overlapping


def test_ws_emits_error_event_when_inference_fails(monkeypatch):
    def _broken_predict(_audio):
        raise RuntimeError("inference backend failure")

    monkeypatch.setattr(main_module.predictor, "predict_audio", _broken_predict)
    client = TestClient(app)

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected
        ws.send_bytes(_make_pcm16_chunk(1.5))
        err_evt = _receive_until_event(ws, "error")[-1]
        assert err_evt["event"] == "error"
        assert err_evt["code"] == "inference_error"

        ws.send_json({"type": "end"})
        final_err = ws.receive_json()
        assert final_err["event"] == "error"
        assert final_err["code"] == "inference_error"


def test_ws_handles_invalid_messages_and_oversized_chunks(monkeypatch):
    monkeypatch.setattr(streaming_module, "WS_MAX_CHUNK_BYTES", 1024)
    monkeypatch.setattr(streaming_module, "WS_MAX_SESSION_BYTES", 1500)
    client = TestClient(app)

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected

        ws.send_text("{not-valid-json")
        err_json = ws.receive_json()
        assert err_json["event"] == "error"
        assert err_json["code"] == "invalid_json"

        ws.send_json({"type": "mystery_command"})
        err_type = ws.receive_json()
        assert err_type["event"] == "error"
        assert err_type["code"] == "unsupported_message_type"

        ws.send_json({"type": "audio_chunk", "data": "not*base64!"})
        err_b64 = ws.receive_json()
        assert err_b64["event"] == "error"
        assert err_b64["code"] == "invalid_chunk_encoding"

        ws.send_bytes(b"")
        err_empty = ws.receive_json()
        assert err_empty["event"] == "error"
        assert err_empty["code"] == "empty_chunk"

        ws.send_bytes(b"\x00" * 2048)
        err_big = ws.receive_json()
        assert err_big["event"] == "error"
        assert err_big["code"] == "chunk_too_large"

        ws.send_bytes(b"\x01\x02\x03")
        err_pcm = ws.receive_json()
        assert err_pcm["event"] == "error"
        assert err_pcm["code"] == "invalid_pcm_chunk"

        ws.send_bytes(b"\x00" * 900)
        assert ws.receive_json()["event"] == "status"
        ws.send_bytes(b"\x00" * 900)
        err_sess = ws.receive_json()
        assert err_sess["event"] == "error"
        assert err_sess["code"] == "session_limit_exceeded"


def test_ws_clients_are_isolated_and_non_blocking(monkeypatch):
    worker_threads: list[int] = []
    main_thread_id = threading.get_ident()

    def _spy_predict(_audio):
        worker_threads.append(threading.get_ident())
        return {
            "gender": GenderAttribute(),
            "age_bracket": AgeBracketAttribute(),
            "language": LanguageAttribute(prediction="es", confidence=0.88),
        }

    monkeypatch.setattr(main_module.predictor, "predict_audio", _spy_predict)
    client = TestClient(app)

    with client.websocket_connect("/ws/analyze") as ws1, client.websocket_connect("/ws/analyze") as ws2:
        c1 = ws1.receive_json()
        c2 = ws2.receive_json()
        assert c1["contact_id"] != c2["contact_id"]

        ws1.send_bytes(_make_pcm16_chunk(1.6))
        r1 = _receive_until_event(ws1, "partial")[-1]
        assert r1["event"] == "partial"
        assert r1["is_final"] is False
        assert r1["language"] == {"prediction": "es", "confidence": 0.88}

        ws2.send_json({"type": "end"})
        r2 = ws2.receive_json()
        assert r2["event"] == "final"
        assert r2["is_final"] is True
        assert r2["audio_quality"] == "insufficient"
        assert r2["contact_id"] == c2["contact_id"]

    assert len(worker_threads) == 1
    assert worker_threads[0] != main_thread_id

    http_res = client.post("/analyze", files={"audio": ("clip.wav", _make_wav_bytes(), "audio/wav")})
    assert http_res.status_code == 200
    assert http_res.json()["language"] == {"prediction": "es", "confidence": 0.88}


def test_ws_sequence_ordering_reorders_out_of_order_and_rejects_duplicates():
    client = TestClient(app)
    c0 = base64.b64encode(_make_pcm16_chunk(0.6, freq=220.0)).decode("ascii")
    c1 = base64.b64encode(_make_pcm16_chunk(0.6, freq=440.0)).decode("ascii")

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected

        ws.send_json({"type": "audio_chunk", "data": c1, "seq": 1, "format": "pcm_s16le"})
        evt1 = ws.receive_json()
        assert evt1["event"] == "status"
        assert evt1["status"] == "buffering"

        ws.send_json({"type": "audio_chunk", "data": c1, "seq": 1, "format": "pcm_s16le"})
        dup_err = ws.receive_json()
        assert dup_err["event"] == "error"
        assert dup_err["code"] == "duplicate_or_stale_chunk"

        ws.send_json({"type": "audio_chunk", "data": c0, "seq": 0, "format": "pcm_s16le"})
        evt0 = _receive_until_event(ws, "partial")[-1]
        assert evt0["event"] == "partial"
        assert evt0["chunks_received"] == 2
        assert abs(evt0["buffered_duration_sec"] - 1.2) < 0.05


def test_ws_incomplete_encoded_segments_and_remaining_audio_on_end():
    client = TestClient(app)
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    split_at = len(wav_bytes) // 2
    part1, part2 = wav_bytes[:split_at], wav_bytes[split_at:]

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected

        ws.send_bytes(part1)
        first_evt = ws.receive_json()
        assert first_evt["event"] == "status" and first_evt["status"] == "analyzing"
        second_evt = ws.receive_json()
        assert second_evt["event"] == "status" and second_evt["status"] == "buffering"
        assert second_evt["incomplete_segment"] is True

        ws.send_bytes(part2)
        _ = _receive_until_event(ws, "partial")

        ws.send_json({"type": "end"})
        final = ws.receive_json()
        assert final["event"] == "final"
        assert final["is_final"] is True
        assert final["audio_quality"] == "good"
        assert final["language"] == {"prediction": "en", "confidence": 0.91}

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()
        ws.send_bytes(_make_pcm16_chunk(0.25))
        assert ws.receive_json()["status"] == "buffering"
        ws.send_json({"type": "end"})
        final_short = ws.receive_json()
        assert final_short["event"] == "final"
        assert final_short["is_final"] is True
        assert final_short["audio_quality"] == "insufficient"
        assert final_short["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_ws_buffer_bounds_and_disconnect_cleanup(monkeypatch):
    session = streaming_module.StreamingSession(window_seconds=2.0, max_buffer_bytes=128000)
    for _ in range(6):
        session.append_chunk(_make_pcm16_chunk(1.0))
    assert abs(session.buffered_duration_sec - 2.0) < 0.01
    assert session.buffered_bytes <= 2.0 * TARGET_SR * 4

    enc_session = streaming_module.StreamingSession(max_chunk_bytes=5000, max_buffer_bytes=6000)
    enc_session.append_chunk(b"RIFF" + b"\x00" * 3996, chunk_format="encoded")
    with pytest.raises(streaming_module.StreamProtocolError) as exc_info:
        enc_session.append_chunk(b"\x00" * 3000)
    assert exc_info.value.code == "buffer_limit_exceeded"

    cleared_sessions: list[int] = []
    orig_clear = streaming_module.StreamingSession.clear

    def _spy_clear(self):
        orig_clear(self)
        cleared_sessions.append(self.buffered_bytes)

    monkeypatch.setattr(streaming_module.StreamingSession, "clear", _spy_clear)
    client = TestClient(app)
    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()
        ws.send_bytes(_make_pcm16_chunk(0.3))
        ws.receive_json()
    assert cleared_sessions == [0]
