"""Inference coordinator for caller attribute predictions."""
from __future__ import annotations

import numpy as np

from app.audio import AudioData
from app.language import LanguageIdentifier
from app.models import Attribute


class Predictor:
    """Loads attribute models once and reuses them across requests."""

    def __init__(self, language_identifier: LanguageIdentifier | None = None) -> None:
        self.language_identifier = language_identifier or LanguageIdentifier()

    def load(self) -> bool:
        """Load underlying pretrained models once at startup."""
        return self.language_identifier.load()

    def predict(self, wave: np.ndarray, sr: int) -> dict[str, Attribute]:
        """Return predictions for 'gender', 'age_bracket', and 'language'."""
        lang_pred = self.language_identifier.predict(wave, sr)
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(
                prediction=lang_pred.language,
                confidence=round(lang_pred.confidence, 4),
            ),
        }

    def predict_audio(self, audio_data: AudioData) -> dict[str, Attribute]:
        """Run inference directly on standardized `AudioData` from the audio pipeline."""
        return self.predict(audio_data.waveform, audio_data.sample_rate)
