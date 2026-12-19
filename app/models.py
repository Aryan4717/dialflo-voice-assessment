"""The /analyze response contract.

`gender` and `age_bracket` remain at their default `"unknown"` (`0.0` confidence)
until implemented; `language` holds the spoken-language prediction and confidence,
and `audio_quality` reflects whether the recording was usable (`good | degraded | insufficient`).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AudioQuality = Literal["good", "degraded", "insufficient"]


class Attribute(BaseModel):
    prediction: str = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    contact_id: str
    gender: Attribute = Field(default_factory=Attribute)
    age_bracket: Attribute = Field(default_factory=Attribute)
    language: Attribute = Field(default_factory=Attribute)
    processing_ms: int = Field(default=0, ge=0)
    audio_quality: AudioQuality = "insufficient"
