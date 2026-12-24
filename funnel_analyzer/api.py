"""FastAPI service: POST raw events, get the funnel analysis back as JSON."""
from __future__ import annotations

from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .config import FunnelConfig, load_config
from .pipeline import result_to_json, run_analysis


class Event(BaseModel):
    user_id: str
    timestamp: str
    event_name: str
    event_id: str | None = None
    device: str | None = None
    traffic_source: str | None = None
    country: str | None = None


class AnalyzeRequest(BaseModel):
    events: list[Event] = Field(..., min_length=1)
    mode: Literal["loose", "strict"] | None = None
    conversion_window_minutes: float | None = Field(None, gt=0)
    steps: list[str] | None = None
    include_paths: bool = True
    include_drivers: bool = False


app = FastAPI(title="Conversion Funnel & Drop-off Analyzer", version=__version__)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    try:
        base = load_config(mode=req.mode, conversion_window_minutes=req.conversion_window_minutes)
        if req.steps is not None:  # custom steps: the default driver model no longer applies
            data = base.model_dump()
            data.update(steps=req.steps, driver_model=None)
            base = FunnelConfig(**data)
        cfg = base
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    df = pd.DataFrame([e.model_dump() for e in req.events])
    for c in ("device", "traffic_source", "country"):
        if df[c].isna().all():
            df = df.drop(columns=c)
    cfg = cfg.model_copy(update={"segments": [s for s in cfg.segments if s in df.columns or s == "visitor_type"],
                                 "min_segment_sessions": min(cfg.min_segment_sessions, 1)})
    try:
        res = run_analysis(df, cfg, with_paths=req.include_paths, with_drivers=req.include_drivers)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    out = result_to_json(res)
    keys = ["n_events", "n_users", "n_sessions", "summary", "summary_other_mode", "other_mode", "insights",
            "time_to_convert", "omnibus_tests", "pairwise_tests", "top_paths", "next_after_drop", "loops"]
    payload = {k: out[k] for k in keys if k in out}
    if "drivers" in out:
        payload["drivers"] = out["drivers"]
    return payload
