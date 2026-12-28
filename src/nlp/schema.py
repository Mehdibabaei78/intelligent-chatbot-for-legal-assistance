"""Schema validation for the LLM classifier output."""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

INTENTS = ("definition", "procedure", "rights", "consequence", "other")


class SchemaError(ValueError):
    """The classifier output is not valid JSON or does not match the schema."""


class ClassifierOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str
    intent: Literal["definition", "procedure", "rights", "consequence", "other"]
    is_ambiguous: StrictBool
    missing_info: list[str] = Field(default_factory=list)

    @field_validator("missing_info")
    @classmethod
    def _clean_missing(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for item in v:
            text = str(item).strip()
            if text:
                out.append(text)
        return out[:5]


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from LLM text (tolerates code fences and prose)."""
    if not isinstance(text, str) or not text.strip():
        raise SchemaError("Empty LLM response.")
    cleaned = text.strip()
    m = _FENCE_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
    start = cleaned.find("{")
    if start == -1:
        raise SchemaError("No JSON object found in LLM response.")
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(cleaned[start:])
    except json.JSONDecodeError as exc:
        raise SchemaError(f"Invalid JSON in LLM response: {exc.msg}") from exc
    if not isinstance(obj, dict):
        raise SchemaError("LLM response JSON is not an object.")
    return obj


def validate_classifier_output(obj: dict[str, Any], categories: list[str]) -> ClassifierOutput:
    if not isinstance(obj, dict):
        raise SchemaError("Classifier output must be a JSON object.")
    try:
        out = ClassifierOutput.model_validate(obj)
    except Exception as exc:
        raise SchemaError(f"Classifier output failed schema validation: {exc}") from exc
    if out.category not in categories:
        raise SchemaError(f"Category {out.category!r} is not one of {categories}.")
    return out


def parse_classifier_output(text: str, categories: list[str]) -> ClassifierOutput:
    return validate_classifier_output(extract_json_object(text), categories)
