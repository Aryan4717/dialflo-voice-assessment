"""Tests for WS /ws/analyze streaming endpoint and protocol validation."""
from __future__ import annotations

import base64
import io
import threading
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
        assert cfg_evt == {
            "event": "status",
            "status": "configured",
            "contact_id": custom_cid,
            "format": "pcm_s16le",
            "sample_rate": 16000,
            "channels": 1,
        }

        # First 0.3s chunk -> still buffering (< 0.5s min)
        ws.send_bytes(_make_pcm16_chunk(0.3))
        buf_evt = ws.receive_json()
        assert buf_evt["event"] == "status"
        assert buf_evt["status"] == "buffering"
        assert buf_evt["chunks_received"] == 1

        # Next 1.3s chunk -> crosses min_analyze & infer_step -> partial prediction
        ws.send_bytes(_make_pcm16_chunk(1.3))
        partial = ws.receive_json()
        assert partial["event"] == "partial"
        assert partial["contact_id"] == custom_cid
        assert partial["audio_quality"] == "good"
        assert partial["language"] == {"prediction": "en", "confidence": 0.91}
        assert partial["chunks_received"] == 2
        assert partial["processing_ms"] >= 0

        # End stream -> final prediction
        ws.send_json({"type": "end"})
        final = ws.receive_json()
        assert final["event"] == "final"
        assert final["contact_id"] == custom_cid
        assert final["language"] == {"prediction": "en", "confidence": 0.91}


def test_ws_json_base64_chunks_and_reset():
    client = TestClient(app)
    chunk_b64 = base64.b64encode(_make_pcm16_chunk(1.6)).decode("ascii")

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected
        ws.send_json({"type": "audio_chunk", "data": chunk_b64, "seq": 0, "format": "pcm_s16le"})
        partial = ws.receive_json()
        assert partial["event"] == "partial"
        assert partial["language"]["prediction"] == "en"

        ws.send_json({"type": "reset"})
        reset_evt = ws.receive_json()
        assert reset_evt["event"] == "status"
        assert reset_evt["status"] == "reset"
        assert reset_evt["chunks_received"] == 0

        # Ending immediately after reset has no audio -> insufficient
        ws.send_json({"type": "end"})
        final = ws.receive_json()
        assert final["event"] == "final"
        assert final["audio_quality"] == "insufficient"
        assert final["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_ws_encoded_wav_chunks_supported():
    client = TestClient(app)
    wav_bytes = _make_wav_bytes(duration_sec=2.0)

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected
        ws.send_bytes(wav_bytes)
        evt = ws.receive_json()
        assert evt["event"] == "partial"
        assert evt["audio_quality"] == "good"
        assert evt["language"] == {"prediction": "en", "confidence": 0.91}


def test_ws_handles_invalid_messages_and_oversized_chunks(monkeypatch):
    monkeypatch.setattr(streaming_module, "WS_MAX_CHUNK_BYTES", 1024)
    monkeypatch.setattr(streaming_module, "WS_MAX_SESSION_BYTES", 1500)
    client = TestClient(app)

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected

        # Invalid JSON
        ws.send_text("{not-valid-json")
        err_json = ws.receive_json()
        assert err_json["event"] == "error"
        assert err_json["code"] == "invalid_json"

        # Unsupported message type
        ws.send_json({"type": "mystery_command"})
        err_type = ws.receive_json()
        assert err_type["event"] == "error"
        assert err_type["code"] == "unsupported_message_type"

        # Invalid base64 audio_chunk
        ws.send_json({"type": "audio_chunk", "data": "not*base64!"})
        err_b64 = ws.receive_json()
        assert err_b64["event"] == "error"
        assert err_b64["code"] == "invalid_chunk_encoding"

        # Empty binary chunk
        ws.send_bytes(b"")
        err_empty = ws.receive_json()
        assert err_empty["event"] == "error"
        assert err_empty["code"] == "empty_chunk"

        # Oversized binary chunk
        ws.send_bytes(b"\x00" * 2048)
        err_big = ws.receive_json()
        assert err_big["event"] == "error"
        assert err_big["code"] == "chunk_too_large"

        # Misaligned PCM int16 byte count
        ws.send_bytes(b"\x01\x02\x03")
        err_pcm = ws.receive_json()
        assert err_pcm["event"] == "error"
        assert err_pcm["code"] == "invalid_pcm_chunk"

        # Session byte limit exceeded across multiple valid chunks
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

        # Send sufficient audio only on ws1; ws2 remains independent & empty
        ws1.send_bytes(_make_pcm16_chunk(1.6))
        r1 = ws1.receive_json()
        assert r1["event"] == "partial"
        assert r1["language"] == {"prediction": "es", "confidence": 0.88}

        ws2.send_json({"type": "end"})
        r2 = ws2.receive_json()
        assert r2["event"] == "final"
        assert r2["audio_quality"] == "insufficient"
        assert r2["contact_id"] == c2["contact_id"]

    assert len(worker_threads) == 1
    assert worker_threads[0] != main_thread_id

    # Verify HTTP POST /analyze remains completely functional
    http_res = client.post("/analyze", files={"audio": ("clip.wav", _make_wav_bytes(), "audio/wav")})
    assert http_res.status_code == 200
    assert http_res.json()["language"] == {"prediction": "es", "confidence": 0.88}


def test_ws_sequence_ordering_reorders_out_of_order_and_rejects_duplicates():
    client = TestClient(app)
    c0 = base64.b64encode(_make_pcm16_chunk(0.6, freq=220.0)).decode("ascii")
    c1 = base64.b64encode(_make_pcm16_chunk(0.6, freq=440.0)).decode("ascii")

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected

        # Send seq=1 before seq=0 -> staged in reorder buffer
        ws.send_json({"type": "audio_chunk", "data": c1, "seq": 1, "format": "pcm_s16le"})
        evt1 = ws.receive_json()
        assert evt1["event"] == "status"
        assert evt1["status"] == "buffering"

        # Sending duplicate seq=1 is rejected
        ws.send_json({"type": "audio_chunk", "data": c1, "seq": 1, "format": "pcm_s16le"})
        dup_err = ws.receive_json()
        assert dup_err["event"] == "error"
        assert dup_err["code"] == "duplicate_or_stale_chunk"

        # Now send seq=0 -> flushes 0 then 1 in exact order (1.2s total -> partial inference)
        ws.send_json({"type": "audio_chunk", "data": c0, "seq": 0, "format": "pcm_s16le"})
        evt0 = ws.receive_json()
        assert evt0["event"] == "partial"
        assert evt0["chunks_received"] == 2
        assert abs(evt0["buffered_duration_sec"] - 1.2) < 0.05


def test_ws_incomplete_encoded_segments_and_remaining_audio_on_end():
    client = TestClient(app)
    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    # Split WAV mid-stream: first half (>8KB so progressive check triggers) is incomplete/truncated
    split_at = len(wav_bytes) // 2
    part1, part2 = wav_bytes[:split_at], wav_bytes[split_at:]

    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()  # connected

        # Mid-stream incomplete WAV -> graceful buffering status (not fatal crash)
        ws.send_bytes(part1)
        mid_evt = ws.receive_json()
        assert mid_evt["event"] == "status"
        assert mid_evt["status"] == "buffering"

        # Send remaining audio and end -> final processes complete WAV
        ws.send_bytes(part2)
        second_evt = ws.receive_json()
        assert second_evt["event"] in {"status", "partial"}

        ws.send_json({"type": "end"})
        final = ws.receive_json()
        assert final["event"] == "final"
        assert final["audio_quality"] == "good"
        assert final["language"] == {"prediction": "en", "confidence": 0.91}

    # Too-short PCM segment (<0.5s) at end -> processed cleanly as insufficient
    with client.websocket_connect("/ws/analyze") as ws:
        ws.receive_json()
        ws.send_bytes(_make_pcm16_chunk(0.25))
        assert ws.receive_json()["status"] == "buffering"
        ws.send_json({"type": "end"})
        final_short = ws.receive_json()
        assert final_short["event"] == "final"
        assert final_short["audio_quality"] == "insufficient"
        assert final_short["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_ws_buffer_bounds_and_disconnect_cleanup(monkeypatch):
    # Verify sliding window caps PCM memory even when streaming more than window_seconds
    session = streaming_module.StreamingSession(window_seconds=2.0, max_buffer_bytes=128000)
    for _ in range(6):
        session.append_chunk(_make_pcm16_chunk(1.0))  # 6s total streamed
    assert abs(session.buffered_duration_sec - 2.0) < 0.01
    assert session.buffered_bytes <= 2.0 * TARGET_SR * 4

    # Verify configurable max_buffer_bytes rejects exceeding encoded buffer
    enc_session = streaming_module.StreamingSession(max_chunk_bytes=5000, max_buffer_bytes=6000)
    enc_session.append_chunk(b"RIFF" + b"\x00" * 3996, chunk_format="encoded")
    with pytest.raises(streaming_module.StreamProtocolError) as exc_info:
        enc_session.append_chunk(b"\x00" * 3000)
    assert exc_info.value.code == "buffer_limit_exceeded"

    # Verify disconnect cleans up session buffer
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
