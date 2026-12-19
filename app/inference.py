"""Inference coordinator for caller attribute predictions."""
from __future__ import annotations

import logging
import math
import re

import numpy as np

from app.audio import AudioData
from app.language import LanguageIdentifier
from app.models import AgeBracketAttribute, Attribute, GenderAttribute, LanguageAttribute

logger = logging.getLogger(__name__)

_VALID_LANG_RE = re.compile(r"^[a-z]{2,3}$")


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


class Predictor:
    """Loads attribute models once and reuses them across requests."""

    def __init__(self, language_identifier: LanguageIdentifier | None = None) -> None:
        self.language_identifier = language_identifier or LanguageIdentifier()

    @property
    def is_ready(self) -> bool:
        """Return True when required attribute inference models are loaded."""
        return self.language_identifier.is_loaded

    def load(self) -> bool:
        """Load underlying pretrained models once at startup."""
        return self.language_identifier.load()

    def predict(self, wave: np.ndarray, sr: int) -> dict[str, Attribute]:
        """Return validated predictions for 'gender', 'age_bracket', and 'language'."""
        try:
            lang_pred = self.language_identifier.predict(wave, sr)
            language_attr = _validate_language_attribute(lang_pred.language, lang_pred.confidence)
        except Exception:
            logger.exception("Unexpected error during predictor.predict")
            language_attr = LanguageAttribute()

        return {
            "gender": GenderAttribute(),
            "age_bracket": AgeBracketAttribute(),
            "language": language_attr,
        }

    def predict_audio(self, audio_data: AudioData) -> dict[str, Attribute]:
        """Run inference directly on standardized `AudioData` from the audio pipeline."""
        if audio_data.quality == "insufficient":
            return {
                "gender": GenderAttribute(),
                "age_bracket": AgeBracketAttribute(),
                "language": LanguageAttribute(),
            }
        return self.predict(audio_data.waveform, audio_data.sample_rate)
