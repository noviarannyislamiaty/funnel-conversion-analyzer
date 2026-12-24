"""Funnel configuration: loaded from JSON and validated with pydantic."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "funnel.json"


class DriverModelConfig(BaseModel):
    from_step: str
    to_step: str
    categorical: list[str] = Field(default_factory=list)
    numeric: list[str] = Field(default_factory=list)
    reference_levels: dict[str, str] = Field(default_factory=dict)


class FunnelConfig(BaseModel):
    name: str = "funnel"
    steps: list[str]
    step_labels: dict[str, str] = Field(default_factory=dict)
    session_timeout_minutes: float = 30.0
    conversion_window_minutes: float = 60.0
    mode: Literal["loose", "strict"] = "loose"
    confidence_level: float = 0.95
    alpha: float = 0.05
    correction: Literal["holm", "bonferroni", "bh", "none"] = "holm"
    segments: list[str] = Field(default_factory=list)
    min_segment_sessions: int = 100
    driver_model: DriverModelConfig | None = None
    top_paths: int = 10

    @field_validator("steps")
    @classmethod
    def _steps_ok(cls, v: list[str]) -> list[str]:
        if len(v) < 2:
            raise ValueError("a funnel needs at least two steps")
        if len(set(v)) != len(v):
            raise ValueError("funnel steps must be unique")
        return v

    @field_validator("session_timeout_minutes", "conversion_window_minutes")
    @classmethod
    def _positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("must be positive")
        return v

    @field_validator("confidence_level", "alpha")
    @classmethod
    def _unit(cls, v: float) -> float:
        if not 0 < v < 1:
            raise ValueError("must be between 0 and 1")
        return v

    @model_validator(mode="after")
    def _driver_steps(self):
        dm = self.driver_model
        if dm is not None:
            for s in (dm.from_step, dm.to_step):
                if s not in self.steps:
                    raise ValueError(f"driver_model step {s!r} is not a funnel step")
            if self.steps.index(dm.from_step) >= self.steps.index(dm.to_step):
                raise ValueError("driver_model.from_step must come before to_step")
        return self

    def label(self, step: str) -> str:
        return self.step_labels.get(step, step.replace("_", " ").capitalize())


def load_config(path: str | Path | None = None, **overrides) -> FunnelConfig:
    path = Path(path) if path else DEFAULT_CONFIG
    data = json.loads(Path(path).read_text())
    data.update({k: v for k, v in overrides.items() if v is not None})
    return FunnelConfig(**data)
