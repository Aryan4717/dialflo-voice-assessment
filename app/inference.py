"""Inference coordinator for caller attribute predictions."""
from __future__ import annotations

import math
import re

import numpy as np

from app.audio import AudioData
from app.language import LanguageIdentifier
from app.models import Attribute

_VALID_LANG_RE = re.compile(r"^[a-z]{2,3}$")


def _validate_language_attribute(prediction: str, confidence: float) -> Attribute:
    """Ensure API response always holds canonical `'unknown'` or valid ISO code + finite score."""
    if not prediction or prediction == "unknown" or not _VALID_LANG_RE.match(prediction):
        return Attribute(prediction="unknown", confidence=0.0)
    if not math.isfinite(confidence) or confidence <= 0.0:
        return Attribute(prediction="unknown", confidence=0.0)
    return Attribute(
        prediction=prediction,
        confidence=round(min(1.0, float(confidence)), 4),
    )


class Predictor:
    """Loads attribute models once and reuses them across requests."""

    def __init__(self, language_identifier: LanguageIdentifier | None = None) -> None:
        self.language_identifier = language_identifier or LanguageIdentifier()

    def load(self) -> bool:
        """Load underlying pretrained models once at startup."""
        return self.language_identifier.load()

    def predict(self, wave: np.ndarray, sr: int) -> dict[str, Attribute]:
        """Return validated predictions for 'gender', 'age_bracket', and 'language'."""
        lang_pred = self.language_identifier.predict(wave, sr)
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": _validate_language_attribute(lang_pred.language, lang_pred.confidence),
        }

    def predict_audio(self, audio_data: AudioData) -> dict[str, Attribute]:
        """Run inference directly on standardized `AudioData` from the audio pipeline."""
        if audio_data.quality == "insufficient":
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(),
            }
        lang_pred = self.language_identifier.predict_audio(audio_data)
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": _validate_language_attribute(lang_pred.language, lang_pred.confidence),
        }
