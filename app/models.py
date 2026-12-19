"""Validated API response schemas matching the /analyze assessment contract.

All response models forbid extra fields (`extra="forbid"`) and non-finite floats
(`allow_inf_nan=False`) so internal objects, raw tensors, or unexpected model
metadata can never leak into public JSON responses.
"""
from __future__ import annotations

import math
import re
from typing import Annotated, Literal, Self
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AudioQuality = Literal["good", "degraded", "insufficient"]
GenderCategory = Literal["male", "female", "unknown"]
AgeBracketCategory = Literal["18-30", "31-45", "46-60", "60+", "unknown"]

_ISO_LANG_RE = re.compile(r"^[a-z]{2,3}$")


def _reject_bool_numeric(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for numeric field")
    return value


class Attribute(BaseModel):
    """Base prediction + confidence pair enforcing consistent `'unknown'` semantics."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    prediction: str = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence_type(cls, value: object) -> object:
        value = _reject_bool_numeric(value)
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError("Confidence must be a finite number")
        return value

    @model_validator(mode="after")
    def _validate_unknown_consistency(self) -> Self:
        if self.prediction == "unknown" and self.confidence != 0.0:
            raise ValueError("Confidence must be 0.0 when prediction is 'unknown'")
        if self.prediction != "unknown" and self.confidence <= 0.0:
            raise ValueError("Confidence must be > 0.0 for non-unknown predictions")
        return self


class GenderAttribute(Attribute):
    prediction: GenderCategory = "unknown"


class AgeBracketAttribute(Attribute):
    prediction: AgeBracketCategory = "unknown"


class LanguageAttribute(Attribute):
    prediction: str = "unknown"

    @field_validator("prediction", mode="after")
    @classmethod
    def _validate_language_code(cls, value: str) -> str:
        if value == "unknown":
            return value
        if not _ISO_LANG_RE.match(value):
            raise ValueError("Language prediction must be 'unknown' or a 2-3 letter lowercase ISO-639 code")
        return value


class AnalyzeResponse(BaseModel):
    """Public response contract for `POST /analyze`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    contact_id: Annotated[str, Field(description="Caller UUID4 string")]
    gender: GenderAttribute = Field(default_factory=GenderAttribute)
    age_bracket: AgeBracketAttribute = Field(default_factory=AgeBracketAttribute)
    language: LanguageAttribute = Field(default_factory=LanguageAttribute)
    processing_ms: int = Field(default=0, ge=0)
    audio_quality: AudioQuality = "insufficient"

    @field_validator("contact_id", mode="after")
    @classmethod
    def _validate_contact_uuid(cls, value: str) -> str:
        try:
            return str(uuid.UUID(value))
        except ValueError as exc:
            raise ValueError("contact_id must be a valid UUID string") from exc

    @field_validator("processing_ms", mode="before")
    @classmethod
    def _validate_processing_ms(cls, value: object) -> object:
        return _reject_bool_numeric(value)

    @model_validator(mode="after")
    def _validate_insufficient_audio_has_unknown_attributes(self) -> Self:
        if self.audio_quality == "insufficient":
            for attr_name in ("gender", "age_bracket", "language"):
                attr: Attribute = getattr(self, attr_name)
                if attr.prediction != "unknown" or attr.confidence != 0.0:
                    raise ValueError(
                        f"{attr_name} must be ('unknown', 0.0) when audio_quality is 'insufficient'"
                    )
        return self


class HealthResponse(BaseModel):
    """Response schema for `GET /healthz`."""

    model_config = ConfigDict(extra="forbid")

    ok: bool = True


class ReadinessResponse(BaseModel):
    """Response schema for `GET /readyz`."""

    model_config = ConfigDict(extra="forbid")

    ready: bool
    models: dict[str, Literal["ready", "unavailable"]]
