"""Reusable local dataset loaders for public voice-attribute evaluation.

Designed to stay strictly decoupled from model inference (`app/language.py`,
`app/gender.py`, `app/inference.py`): loaders read locally extracted Mozilla
Common Voice and VoxCeleb datasets, validate metadata and audio files, normalize
labels to canonical categories, enforce speaker-independent splits, and report
skipped/invalid samples without downloading large datasets automatically.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Literal

from app.audio import AudioValidationError, load_audio

logger = logging.getLogger(__name__)

DEFAULT_COMMON_VOICE_DIR = "evaluation/public_dataset/common_voice"
DEFAULT_VOXCELEB_DIR = "evaluation/public_dataset/voxceleb"

# Canonical 107 language codes supported by speechbrain/lang-id-voxlingua107-ecapa
# (normalized with legacy aliases iw -> he, jw -> jv to match app/language.py).
VOXLINGUA107_SUPPORTED_CODES: frozenset[str] = frozenset(
    {
        "ab", "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs",
        "ca", "ceb", "cs", "cy", "da", "de", "el", "en", "eo", "es", "et", "eu", "fa",
        "fi", "fo", "fr", "gl", "gn", "gu", "gv", "ha", "haw", "he", "hi", "hr", "ht",
        "hu", "hy", "ia", "id", "is", "it", "ja", "jv", "ka", "kk", "km", "kn", "ko",
        "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms",
        "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru",
        "sa", "sco", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw",
        "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", "war",
        "yi", "yo", "zh",
    }
)

# Explicit BCP-47 / regional locale mappings to VoxLingua107 canonical ISO codes
_LOCALE_TO_MODEL_CODE: dict[str, str] = {
    "iw": "he",
    "jw": "jv",
    "nb": "no",
    "nb-no": "no",
    "nn-no": "nn",
    "zh-cn": "zh",
    "zh-tw": "zh",
    "zh-hk": "zh",
    "yue": "zh",
    "pt-br": "pt",
    "pt-pt": "pt",
    "es-es": "es",
    "es-419": "es",
    "en-us": "en",
    "en-gb": "en",
    "en-au": "en",
    "pa-in": "pa",
    "sv-se": "sv",
    "ne-np": "ne",
    "hy-am": "hy",
}

_COMMON_VOICE_GENDER_MAP: dict[str, Literal["male", "female"]] = {
    "m": "male",
    "male": "male",
    "male_masculine": "male",
    "man": "male",
    "f": "female",
    "female": "female",
    "female_feminine": "female",
    "woman": "female",
}


@dataclass(frozen=True, slots=True)
class DatasetSample:
    """Normalized evaluation sample referencing a validated local audio file."""

    sample_id: str
    audio_path: Path
    dataset: Literal["common_voice", "voxceleb"]
    split: str
    speaker_id: str | None
    language: str | None = None
    raw_language: str | None = None
    gender: Literal["male", "female"] | None = None
    raw_gender: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SkippedSample:
    """Diagnostic record for an invalid, unmapped, or unreadable dataset entry."""

    row_index: int
    source_file: str
    audio_path: str
    reason: str


@dataclass(frozen=True, slots=True)
class DatasetLoadResult:
    """Collection of validated samples alongside explicit skip/invalid reporting."""

    dataset: Literal["common_voice", "voxceleb"]
    root_dir: Path
    samples: tuple[DatasetSample, ...]
    skipped: tuple[SkippedSample, ...]
    skip_counts: dict[str, int]
    unique_speakers: int
    language_counts: dict[str, int]
    gender_counts: dict[str, int]
    dataset_version: str = "unknown"

    @property
    def total_rows_seen(self) -> int:
        return len(self.samples) + len(self.skipped)


def map_common_voice_locale(
    raw_locale: str | None,
    *,
    supported_codes: frozenset[str] = VOXLINGUA107_SUPPORTED_CODES,
) -> str | None:
    """Map a Common Voice locale/BCP-47 tag to a model-supported ISO-639 code."""
    if not raw_locale:
        return None
    cleaned = raw_locale.strip().lower().replace("_", "-")
    if not cleaned:
        return None

    if cleaned in _LOCALE_TO_MODEL_CODE:
        mapped = _LOCALE_TO_MODEL_CODE[cleaned]
        return mapped if mapped in supported_codes else None

    if cleaned in supported_codes:
        return cleaned

    # Try primary subtag (e.g., 'fr-CA' -> 'fr', 'de-AT' -> 'de')
    primary = cleaned.split("-", 1)[0]
    primary = _LOCALE_TO_MODEL_CODE.get(primary, primary)
    if primary in supported_codes:
        return primary

    return None


def _normalize_gender_label(raw_gender: str | None) -> Literal["male", "female"] | None:
    if not raw_gender:
        return None
    cleaned = raw_gender.strip().lower()
    return _COMMON_VOICE_GENDER_MAP.get(cleaned)


def _validate_audio_file(
    audio_path: Path,
    *,
    check_corrupted: bool,
) -> str | None:
    """Return `None` if usable, or a skip reason string (`missing_audio_file` / `corrupted_audio_file`)."""
    if not audio_path.is_file():
        return "missing_audio_file"
    try:
        size = audio_path.stat().st_size
    except OSError:
        return "missing_audio_file"
    if size <= 0:
        return "corrupted_audio_file"

    if check_corrupted:
        try:
            raw = audio_path.read_bytes()
            load_audio(raw)
        except (AudioValidationError, OSError):
            return "corrupted_audio_file"
    return None


def _summarize_and_build_result(
    *,
    dataset: Literal["common_voice", "voxceleb"],
    root_dir: Path,
    samples: list[DatasetSample],
    skipped: list[SkippedSample],
    dataset_version: str = "unknown",
) -> DatasetLoadResult:
    skip_counts: dict[str, int] = {}
    for item in skipped:
        skip_counts[item.reason] = skip_counts.get(item.reason, 0) + 1

    speakers = {s.speaker_id for s in samples if s.speaker_id}
    lang_counts: dict[str, int] = {}
    gender_counts: dict[str, int] = {}
    for s in samples:
        if s.language:
            lang_counts[s.language] = lang_counts.get(s.language, 0) + 1
        if s.gender:
            gender_counts[s.gender] = gender_counts.get(s.gender, 0) + 1

    return DatasetLoadResult(
        dataset=dataset,
        root_dir=root_dir,
        samples=tuple(samples),
        skipped=tuple(skipped),
        skip_counts=skip_counts,
        unique_speakers=len(speakers),
        language_counts=lang_counts,
        gender_counts=gender_counts,
        dataset_version=dataset_version,
    )


def _discover_common_voice_tsv_files(root_dir: Path, split: str) -> list[Path]:
    """Find `<split>.tsv` files across single-locale or multi-locale Common Voice extractions."""
    target_filename = f"{split}.tsv"
    direct = root_dir / target_filename
    if direct.is_file():
        return [direct]

    matches = sorted(root_dir.rglob(target_filename))
    return [p for p in matches if p.is_file() and (p.parent / "clips").is_dir()]


def load_common_voice(
    dataset_dir: str | Path | None = None,
    *,
    split: str = "test",
    locales: Iterable[str] | None = None,
    require_language_match: bool = True,
    validate_audio: bool = True,
    exclude_speaker_ids: Iterable[str] | None = None,
    max_samples: int | None = None,
) -> DatasetLoadResult:
    """Load locally extracted Mozilla Common Voice clips and TSV metadata.

    Supports both single-locale roots (`<dir>/test.tsv` + `<dir>/clips/`) and
    versioned multi-locale roots (`<dir>/cv-corpus-*/<locale>/test.tsv`), across
    older (`accent`) and newer (`accents`, `sentence_id`, `sentence_domain`) schemas.
    """
    resolved_dir = Path(dataset_dir or os.getenv("EVAL_COMMON_VOICE_DIR", DEFAULT_COMMON_VOICE_DIR))
    if not resolved_dir.exists():
        raise FileNotFoundError(
            f"Common Voice dataset directory not found: {resolved_dir}. "
            "Download a corpus from https://commonvoice.mozilla.org/en/datasets and extract it locally."
        )

    tsv_files = _discover_common_voice_tsv_files(resolved_dir, split=split)
    if not tsv_files:
        raise FileNotFoundError(
            f"No '{split}.tsv' metadata files with a sibling 'clips/' directory found under {resolved_dir}."
        )

    allowed_locales = {loc.strip().lower() for loc in locales} if locales else None
    excluded_speakers = {spk.strip() for spk in exclude_speaker_ids if spk.strip()} if exclude_speaker_ids else set()

    samples: list[DatasetSample] = []
    skipped: list[SkippedSample] = []

    for tsv_path in tsv_files:
        locale_dir = tsv_path.parent
        clips_dir = locale_dir / "clips"
        fallback_locale = locale_dir.name

        with tsv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\x09")
            if reader.fieldnames is None or "path" not in reader.fieldnames:
                skipped.append(
                    SkippedSample(
                        row_index=0,
                        source_file=str(tsv_path),
                        audio_path="",
                        reason="invalid_metadata",
                    )
                )
                continue

            for row_idx, row in enumerate(reader, start=1):
                if max_samples is not None and len(samples) >= max_samples:
                    break

                rel_clip = (row.get("path") or "").strip()
                if not rel_clip:
                    skipped.append(
                        SkippedSample(row_idx, str(tsv_path), "", "invalid_metadata")
                    )
                    continue

                raw_locale = (row.get("locale") or fallback_locale).strip()
                if allowed_locales is not None and raw_locale.lower() not in allowed_locales:
                    continue

                speaker_id = (row.get("client_id") or "").strip() or None
                if speaker_id and speaker_id in excluded_speakers:
                    skipped.append(
                        SkippedSample(row_idx, str(tsv_path), rel_clip, "excluded_speaker_overlap")
                    )
                    continue

                mapped_lang = map_common_voice_locale(raw_locale)
                if require_language_match and mapped_lang is None:
                    skipped.append(
                        SkippedSample(row_idx, str(tsv_path), rel_clip, "unmapped_language")
                    )
                    continue

                clip_path = clips_dir / rel_clip
                if not clip_path.is_file() and (locale_dir / rel_clip).is_file():
                    clip_path = locale_dir / rel_clip

                audio_err = _validate_audio_file(clip_path, check_corrupted=validate_audio)
                if audio_err is not None:
                    skipped.append(
                        SkippedSample(row_idx, str(tsv_path), str(clip_path), audio_err)
                    )
                    continue

                raw_gender = (row.get("gender") or "").strip() or None
                norm_gender = _normalize_gender_label(raw_gender)
                accents_val = (row.get("accents") or row.get("accent") or "").strip() or None

                samples.append(
                    DatasetSample(
                        sample_id=f"cv:{raw_locale}:{rel_clip}",
                        audio_path=clip_path,
                        dataset="common_voice",
                        split=split,
                        speaker_id=speaker_id,
                        language=mapped_lang,
                        raw_language=raw_locale,
                        gender=norm_gender,
                        raw_gender=raw_gender,
                        metadata={
                            "age": (row.get("age") or "").strip() or None,
                            "accents": accents_val,
                            "sentence_domain": (row.get("sentence_domain") or "").strip() or None,
                        },
                    )
                )

    detected_versions = sorted(
        {
            part
            for tsv_path in tsv_files
            for part in tsv_path.parts
            if part.startswith("cv-corpus-")
        }
    )
    dataset_version = ", ".join(detected_versions) if detected_versions else "local-custom"

    return _summarize_and_build_result(
        dataset="common_voice",
        root_dir=resolved_dir,
        samples=samples,
        skipped=skipped,
        dataset_version=dataset_version,
    )


def create_speaker_independent_split(
    samples: Iterable[DatasetSample],
    *,
    test_ratio: float = 0.2,
    seed: str = "dialflo-eval-v1",
) -> tuple[list[DatasetSample], list[DatasetSample]]:
    """Deterministically partition samples into `(dev_split, test_split)` with zero speaker overlap.

    Samples without `speaker_id` are excluded so speaker independence is never violated.
    """
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must be in (0.0, 1.0), got {test_ratio}")

    dev_out: list[DatasetSample] = []
    test_out: list[DatasetSample] = []

    for sample in samples:
        if not sample.speaker_id:
            continue
        digest = hashlib.sha256(f"{seed}:{sample.speaker_id}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") / float(2**32)
        if bucket < test_ratio:
            test_out.append(sample)
        else:
            dev_out.append(sample)
    return dev_out, test_out


def _read_voxceleb_metadata(meta_path: Path) -> list[dict[str, str]]:
    """Parse `vox1_meta.csv` (tab/whitespace/comma separated) or `vox2_meta.csv`."""
    lines = [line.strip() for line in meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return []

    header = lines[0]
    if "\x09" in header:
        delimiter = "\x09"
    elif "," in header:
        delimiter = ","
    else:
        # VoxCeleb1 sometimes ships whitespace-aligned columns
        cols = header.split()
        rows: list[dict[str, str]] = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= len(cols):
                rows.append(dict(zip(cols, parts)))
        return rows

    reader = csv.DictReader(lines, delimiter=delimiter)
    return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in reader]


def _extract_voxceleb_fields(row: dict[str, str]) -> tuple[str | None, str | None, str | None]:
    """Return `(speaker_id, gender_raw, set_name)` across VoxCeleb1 & VoxCeleb2 header variants."""
    lowered = {k.lower(): v for k, v in row.items()}
    speaker_id = lowered.get("voxceleb1 id") or lowered.get("voxceleb2 id") or lowered.get("speaker_id") or lowered.get("id")
    gender_raw = lowered.get("gender")
    set_name = lowered.get("set") or lowered.get("split")
    return (
        speaker_id.strip() if speaker_id else None,
        gender_raw.strip() if gender_raw else None,
        set_name.strip().lower() if set_name else None,
    )


def _find_voxceleb_audio_root(root_dir: Path) -> list[Path]:
    """Locate audio directories (`wav/`, `aac/`, `dev/aac/`, `test/aac/`) under VoxCeleb root."""
    candidates = [
        root_dir / "wav",
        root_dir / "aac",
        root_dir / "test" / "wav",
        root_dir / "test" / "aac",
        root_dir / "dev" / "wav",
        root_dir / "dev" / "aac",
    ]
    return [c for c in candidates if c.is_dir()]


def load_voxceleb(
    dataset_dir: str | Path | None = None,
    *,
    allowed_sets: Iterable[str] = ("test",),
    validate_audio: bool = True,
    max_samples: int | None = None,
) -> DatasetLoadResult:
    """Load locally extracted VoxCeleb1/VoxCeleb2 files for optional non-commercial research eval.

    Defaults to `allowed_sets=("test",)` so VoxCeleb2 `dev` speakers (used during
    training of `JaesungHuh/voice-gender-classifier`) are excluded from evaluation.
    """
    resolved_dir = Path(dataset_dir or os.getenv("EVAL_VOXCELEB_DIR", DEFAULT_VOXCELEB_DIR))
    if not resolved_dir.exists():
        raise FileNotFoundError(
            f"VoxCeleb dataset directory not found: {resolved_dir}. "
            "VoxCeleb requires manual registration at https://www.robots.ox.ac.uk/~vgg/data/voxceleb/ "
            "(non-commercial academic research only)."
        )

    meta_candidates = [
        resolved_dir / "vox1_meta.csv",
        resolved_dir / "vox2_meta.csv",
        resolved_dir / "vox2_meta.txt",
    ]
    meta_files = [m for m in meta_candidates if m.is_file()]
    if not meta_files:
        raise FileNotFoundError(
            f"No VoxCeleb metadata CSV found under {resolved_dir} (expected vox1_meta.csv or vox2_meta.csv)."
        )

    audio_roots = _find_voxceleb_audio_root(resolved_dir)
    if not audio_roots:
        raise FileNotFoundError(
            f"No VoxCeleb audio directory ('wav/' or 'aac/') found under {resolved_dir}."
        )

    allowed_set_names = {s.strip().lower() for s in allowed_sets if s.strip()}
    samples: list[DatasetSample] = []
    skipped: list[SkippedSample] = []

    for meta_path in meta_files:
        rows = _read_voxceleb_metadata(meta_path)
        for row_idx, row in enumerate(rows, start=1):
            if max_samples is not None and len(samples) >= max_samples:
                break

            speaker_id, raw_gender, set_name = _extract_voxceleb_fields(row)
            if not speaker_id:
                skipped.append(SkippedSample(row_idx, str(meta_path), "", "invalid_metadata"))
                continue

            if allowed_set_names and (not set_name or set_name not in allowed_set_names):
                skipped.append(
                    SkippedSample(row_idx, str(meta_path), speaker_id, "excluded_split")
                )
                continue

            norm_gender = _normalize_gender_label(raw_gender)
            if norm_gender is None:
                skipped.append(
                    SkippedSample(row_idx, str(meta_path), speaker_id, "missing_label")
                )
                continue

            speaker_clips: list[Path] = []
            for audio_root in audio_roots:
                spk_dir = audio_root / speaker_id
                if spk_dir.is_dir():
                    for ext in ("*.wav", "*.m4a"):
                        speaker_clips.extend(sorted(spk_dir.rglob(ext)))

            if not speaker_clips:
                skipped.append(
                    SkippedSample(row_idx, str(meta_path), speaker_id, "missing_audio_file")
                )
                continue

            for clip_path in speaker_clips:
                if max_samples is not None and len(samples) >= max_samples:
                    break
                audio_err = _validate_audio_file(clip_path, check_corrupted=validate_audio)
                if audio_err is not None:
                    skipped.append(
                        SkippedSample(row_idx, str(meta_path), str(clip_path), audio_err)
                    )
                    continue

                samples.append(
                    DatasetSample(
                        sample_id=f"vox:{speaker_id}:{clip_path.parent.name}/{clip_path.name}",
                        audio_path=clip_path,
                        dataset="voxceleb",
                        split=set_name or "unknown",
                        speaker_id=speaker_id,
                        language=None,
                        raw_language=None,
                        gender=norm_gender,
                        raw_gender=raw_gender,
                        metadata={
                            "source_meta": meta_path.name,
                            "nationality": row.get("Nationality") or row.get("nationality"),
                        },
                    )
                )

    vox_versions = [m.name.split("_", 1)[0] for m in meta_files]
    return _summarize_and_build_result(
        dataset="voxceleb",
        root_dir=resolved_dir,
        samples=samples,
        skipped=skipped,
        dataset_version=", ".join(vox_versions),
    )
