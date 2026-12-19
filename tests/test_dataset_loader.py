"""Tests for reusable Mozilla Common Voice and VoxCeleb evaluation dataset loaders."""
from __future__ import annotations

import io
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np
import pytest

from evaluation.scripts.dataset_loader import (
    create_speaker_independent_split,
    load_common_voice,
    load_voxceleb,
    map_common_voice_locale,
)

TAB = "\x09"
NL = "\x0a"


def _make_wav_bytes(duration_sec: float = 1.0, sr: int = 16000) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_mp3_bytes() -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        in_wav = Path(tmpdir) / "in.wav"
        out_mp3 = Path(tmpdir) / "out.mp3"
        in_wav.write_bytes(_make_wav_bytes(1.0))
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(in_wav), "-c:a", "libmp3lame", str(out_mp3)],
            check=True,
        )
        return out_mp3.read_bytes()


def test_map_common_voice_locale_handles_regional_and_unsupported_tags():
    assert map_common_voice_locale("en") == "en"
    assert map_common_voice_locale("en-US") == "en"
    assert map_common_voice_locale("zh-CN") == "zh"
    assert map_common_voice_locale("pt-BR") == "pt"
    assert map_common_voice_locale("iw") == "he"
    assert map_common_voice_locale("jw") == "jv"
    assert map_common_voice_locale("fr-CA") == "fr"
    assert map_common_voice_locale("zz-UNKNOWN") is None
    assert map_common_voice_locale("") is None


def test_load_common_voice_across_versions_and_skips_invalid_entries(tmp_path):
    mp3_bytes = _make_mp3_bytes()

    # Older Common Voice v4 schema (single 'accent' column, no 'locale' column)
    en_dir = tmp_path / "cv-corpus-4" / "en"
    (en_dir / "clips").mkdir(parents=True)
    (en_dir / "clips" / "valid_en.mp3").write_bytes(mp3_bytes)
    (en_dir / "clips" / "corrupt_en.mp3").write_bytes(b"not-valid-mp3-data")
    en_rows = [
        TAB.join(["client_id", "path", "sentence", "up_votes", "down_votes", "age", "gender", "accent"]),
        TAB.join(["spk_en_1", "valid_en.mp3", "Hello world", "2", "0", "thirties", "female", "us"]),
        TAB.join(["spk_en_2", "missing_en.mp3", "Missing", "2", "0", "", "male", ""]),
        TAB.join(["spk_en_3", "corrupt_en.mp3", "Corrupt", "2", "0", "", "", ""]),
    ]
    (en_dir / "test.tsv").write_text(NL.join(en_rows) + NL, encoding="utf-8")

    # Newer Common Voice v20+ schema ('accents', 'locale', 'sentence_domain', regional code)
    zh_dir = tmp_path / "cv-corpus-20" / "zh-CN"
    (zh_dir / "clips").mkdir(parents=True)
    (zh_dir / "clips" / "valid_zh.mp3").write_bytes(mp3_bytes)
    zh_rows = [
        TAB.join(["client_id", "path", "sentence_id", "sentence", "sentence_domain", "up_votes", "down_votes", "age", "gender", "accents", "locale"]),
        TAB.join(["spk_zh_1", "valid_zh.mp3", "s1", "Ni hao", "general", "3", "0", "twenties", "male_masculine", "Mandarin", "zh-CN"]),
        TAB.join(["spk_en_1", "valid_zh.mp3", "s2", "Overlap", "general", "3", "0", "", "", "", "zh-CN"]),
    ]
    (zh_dir / "test.tsv").write_text(NL.join(zh_rows) + NL, encoding="utf-8")

    # Unsupported language corpus directory
    xx_dir = tmp_path / "cv-corpus-20" / "qzx"
    (xx_dir / "clips").mkdir(parents=True)
    (xx_dir / "clips" / "clip_qzx.mp3").write_bytes(mp3_bytes)
    xx_rows = [
        TAB.join(["client_id", "path", "locale"]),
        TAB.join(["spk_x", "clip_qzx.mp3", "qzx"]),
    ]
    (xx_dir / "test.tsv").write_text(NL.join(xx_rows) + NL, encoding="utf-8")

    result = load_common_voice(tmp_path, split="test", validate_audio=True)
    assert len(result.samples) == 3  # valid_en + 2 zh-CN rows
    assert result.skip_counts["missing_audio_file"] == 1
    assert result.skip_counts["corrupted_audio_file"] == 1
    assert result.skip_counts["unmapped_language"] == 1
    assert result.language_counts == {"en": 1, "zh": 2}
    assert result.gender_counts == {"female": 1, "male": 1}

    # Verify speaker-exclusion prevents speaker overlap across splits
    filtered = load_common_voice(tmp_path, split="test", exclude_speaker_ids={"spk_en_1"})
    assert all(s.speaker_id != "spk_en_1" for s in filtered.samples)
    assert filtered.skip_counts["excluded_speaker_overlap"] == 2


def test_speaker_independent_split_has_zero_speaker_overlap(tmp_path):
    mp3_bytes = _make_mp3_bytes()
    en_dir = tmp_path / "en"
    (en_dir / "clips").mkdir(parents=True)

    rows = [TAB.join(["client_id", "path", "locale"])]
    for idx in range(20):
        clip_name = f"clip_{idx}.mp3"
        (en_dir / "clips" / clip_name).write_bytes(mp3_bytes)
        spk = f"speaker_{idx // 2}"
        rows.append(TAB.join([spk, clip_name, "en"]))
    (en_dir / "validated.tsv").write_text(NL.join(rows) + NL, encoding="utf-8")

    loaded = load_common_voice(tmp_path, split="validated", validate_audio=False)
    dev_split, test_split = create_speaker_independent_split(loaded.samples, test_ratio=0.3)

    dev_speakers = {s.speaker_id for s in dev_split}
    test_speakers = {s.speaker_id for s in test_split}
    assert dev_speakers and test_speakers
    assert dev_speakers.isdisjoint(test_speakers)
    assert len(dev_split) + len(test_split) == len(loaded.samples)


def test_load_voxceleb_enforces_test_split_and_reports_skips(tmp_path):
    wav_bytes = _make_wav_bytes(1.0)
    (tmp_path / "wav" / "id10001" / "vidA").mkdir(parents=True)
    (tmp_path / "wav" / "id10001" / "vidA" / "00001.wav").write_bytes(wav_bytes)
    (tmp_path / "wav" / "id10001" / "vidA" / "00002.wav").write_bytes(b"corrupt")
    (tmp_path / "wav" / "id10002" / "vidB").mkdir(parents=True)
    (tmp_path / "wav" / "id10002" / "vidB" / "00001.wav").write_bytes(wav_bytes)

    vox_rows = [
        TAB.join(["VoxCeleb1 ID", "VGGFace1 ID", "Gender", "Nationality", "Set"]),
        TAB.join(["id10001", "Speaker_One", "f", "USA", "test"]),
        TAB.join(["id10002", "Speaker_Two", "m", "UK", "dev"]),
        TAB.join(["id10003", "Speaker_Three", "m", "Canada", "test"]),
    ]
    (tmp_path / "vox1_meta.csv").write_text(NL.join(vox_rows) + NL, encoding="utf-8")

    result = load_voxceleb(tmp_path, validate_audio=True)
    assert len(result.samples) == 1
    assert result.samples[0].speaker_id == "id10001"
    assert result.samples[0].gender == "female"
    assert result.samples[0].split == "test"
    assert result.skip_counts["excluded_split"] == 1
    assert result.skip_counts["corrupted_audio_file"] == 1
    assert result.skip_counts["missing_audio_file"] == 1


def test_loaders_never_download_automatically_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_common_voice(tmp_path / "nonexistent_cv")

    with pytest.raises(FileNotFoundError):
        load_voxceleb(tmp_path / "nonexistent_vox")
