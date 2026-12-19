"""Inference coordinator for caller attribute predictions.

Shares a single preprocessed `AudioData` waveform across independent language
and perceived vocal gender models without decoding or resampling twice.
"""
from __future__ import annotations

import logging
import math
import re
import time
from typing import Literal

import numpy as np

from app.audio import AudioData
from app.gender import GenderClassifier
from app.language import LanguageIdentifier
from app.models import AgeBracketAttribute, Attribute, GenderAttribute, LanguageAttribute

logger = logging.getLogger(__name__)

_VALID_LANG_RE = re.compile(r"^[a-z]{2,3}$")
_VALID_GENDER_CATEGORIES = frozenset({"male", "female"})


def _validate_language_attribute(prediction: str, confidence: float) -> LanguageAttribute:
    """Ensure API response always holds canonical `'unknown'` or valid ISO code + finite [0, 1] score."""
    if not isinstance(prediction, str) or not prediction or prediction == "unknown" or not _VALID_LANG_RE.match(prediction):
        return LanguageAttribute(prediction="unknown", confidence=0.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return LanguageAttribute(prediction="unknown", confidence=0.0)
    conf_val = float(confidence)
    if not math.isfinite(conf_val) or conf_val <= 0.0 or conf_val > 1.0:
        return LanguageAttribute(prediction="unknown", confidence=0.0)
    return LanguageAttribute(
        prediction=prediction,
        confidence=round(conf_val, 4),
    )


def _validate_gender_attribute(prediction: str, confidence: float) -> GenderAttribute:
    """Ensure API response always holds `'unknown'` or `'male'`/`'female'` + finite [0, 1] score."""
    if not isinstance(prediction, str) or prediction not in _VALID_GENDER_CATEGORIES:
        return GenderAttribute(prediction="unknown", confidence=0.0)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return GenderAttribute(prediction="unknown", confidence=0.0)
    conf_val = float(confidence)
    if not math.isfinite(conf_val) or conf_val <= 0.0 or conf_val > 1.0:
        return GenderAttribute(prediction="unknown", confidence=0.0)
    return GenderAttribute(
        prediction=prediction,  # type: ignore[arg-type]
        confidence=round(conf_val, 4),
    )


class Predictor:
    """Loads attribute models once and runs independent inference on shared waveforms."""

    def __init__(
        self,
        language_identifier: LanguageIdentifier | None = None,
        gender_classifier: GenderClassifier | None = None,
    ) -> None:
        self.language_identifier = language_identifier or LanguageIdentifier()
        self.gender_classifier = gender_classifier or GenderClassifier()

    @property
    def is_ready(self) -> bool:
        """Return True when both language and gender models are loaded."""
        return self.language_identifier.is_loaded and self.gender_classifier.is_loaded

    def model_statuses(self) -> dict[str, Literal["ready", "unavailable"]]:
        return {
            "language": "ready" if self.language_identifier.is_loaded else "unavailable",
            "gender": "ready" if self.gender_classifier.is_loaded else "unavailable",
        }

    def load(self) -> bool:
        """Load underlying pretrained models once at startup independently."""
        lang_ok = False
        gender_ok = False
        try:
            lang_ok = self.language_identifier.load()
        except Exception:
            logger.exception("Language model initialization raised unexpectedly")
        try:
            gender_ok = self.gender_classifier.load()
        except Exception:
            logger.exception("Gender model initialization raised unexpectedly")
        return lang_ok and gender_ok

    def predict(
        self,
        wave: np.ndarray,
        sr: int,
        *,
        audio_quality: str = "good",
    ) -> dict[str, Attribute]:
        """Return independent validated predictions for 'gender', 'age_bracket', and 'language'."""
        if audio_quality == "insufficient":
            return {
                "gender": GenderAttribute(),
                "age_bracket": AgeBracketAttribute(),
                "language": LanguageAttribute(),
            }

        t0 = time.perf_counter()

        try:
            lang_pred = self.language_identifier.predict(wave, sr)
            language_attr = _validate_language_attribute(lang_pred.language, lang_pred.confidence)
        except Exception:
            logger.exception("Unexpected error during language prediction")
            language_attr = LanguageAttribute()

        try:
            gender_pred = self.gender_classifier.predict(wave, sr, audio_quality=audio_quality)
            gender_attr = _validate_gender_attribute(gender_pred.gender, gender_pred.confidence)
        except Exception:
            logger.exception("Unexpected error during gender prediction")
            gender_attr = GenderAttribute()

        combined_ms = int((time.perf_counter() - t0) * 1000)
        logger.debug(
            "Combined inference finished lang=%s gender=%s combined_inference_ms=%d",
            language_attr.prediction,
            gender_attr.prediction,
            combined_ms,
        )

        return {
            "gender": gender_attr,
            "age_bracket": AgeBracketAttribute(),
            "language": language_attr,
        }

    def predict_audio(self, audio_data: AudioData) -> dict[str, Attribute]:
        """Run both language and gender inference on a single shared `AudioData`."""
        if audio_data.quality == "insufficient":
            return {
                "gender": GenderAttribute(),
                "age_bracket": AgeBracketAttribute(),
                "language": LanguageAttribute(),
            }

        t0 = time.perf_counter()

        try:
            lang_pred = self.language_identifier.predict_audio(audio_data)
            language_attr = _validate_language_attribute(lang_pred.language, lang_pred.confidence)
        except Exception:
            logger.exception("Unexpected error during language predict_audio")
            language_attr = LanguageAttribute()

        try:
            gender_pred = self.gender_classifier.predict_audio(audio_data)
            gender_attr = _validate_gender_attribute(gender_pred.gender, gender_pred.confidence)
        except Exception:
            logger.exception("Unexpected error during gender predict_audio")
            gender_attr = GenderAttribute()

        combined_ms = int((time.perf_counter() - t0) * 1000)
        logger.debug(
            "Combined audio inference finished lang=%s gender=%s combined_inference_ms=%d",
            language_attr.prediction,
            gender_attr.prediction,
            combined_ms,
        )

        return {
            "gender": gender_attr,
            "age_bracket": AgeBracketAttribute(),
            "language": language_attr,
        }
