"""End-to-end analysis: events -> sessions -> funnel -> segments -> paths -> drivers -> insights."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths as P
from . import plots
from .config import FunnelConfig
from .drivers import driver_model
from .funnel import funnel_summary, session_funnel
from .ingest import clean_events, session_table, sessionise
from .insights import generate_insights
from .segments import segment_breakdown, segment_tests
from .timing import describe_minutes, step_durations, time_to_convert, time_to_convert_by_segment


def run_analysis(events: pd.DataFrame, cfg: FunnelConfig, with_paths: bool = True, with_drivers: bool = True) -> dict:
    ev = clean_events(events)
    sess_ev = sessionise(ev, cfg.session_timeout_minutes)
    sess = session_table(sess_ev)
    per = session_funnel(sess_ev, cfg.steps, cfg.conversion_window_minutes, cfg.mode)
    labels = {s: cfg.label(s) for s in cfg.steps}
    summary = funnel_summary(per, cfg.steps, cfg.confidence_level, labels)
    other_mode = "strict" if cfg.mode == "loose" else "loose"
    other = funnel_summary(session_funnel(sess_ev, cfg.steps, cfg.conversion_window_minutes, other_mode),
                           cfg.steps, cfg.confidence_level, labels)
    dims = [d for d in cfg.segments if d in sess.columns]
    breakdowns = pd.concat([segment_breakdown(per, sess, cfg.steps, d, cfg.confidence_level, cfg.min_segment_sessions)
                            for d in dims], ignore_index=True) if dims else pd.DataFrame()
    omni, pair = segment_tests(breakdowns, cfg.alpha, cfg.correction) if len(breakdowns) else (pd.DataFrame(), pd.DataFrame())
    ttc = time_to_convert(per, cfg.steps)
    result = {
        "config": cfg.model_dump(),
        "n_events": int(len(ev)), "n_users": int(ev["user_id"].nunique()), "n_sessions": int(len(sess)),
        "sessions_events": sess_ev, "sessions": sess, "per_session": per,
        "summary": summary, "summary_other_mode": other, "other_mode": other_mode,
        "segment_breakdowns": breakdowns, "omnibus_tests": omni, "pairwise_tests": pair,
        "time_to_convert": describe_minutes(ttc), "ttc_minutes": ttc,
        "step_durations": step_durations(per, cfg.steps),
        "ttc_by_device": time_to_convert_by_segment(per, sess, cfg.steps, "device") if "device" in sess else pd.DataFrame(),
    }
    if with_paths:
        sp = P.session_paths(sess_ev)
        result["top_paths"] = P.top_paths(sp, per, len(cfg.steps), cfg.top_paths)
        result["loops"] = P.loop_stats(sess_ev, cfg.steps)
        result["next_after_drop"] = P.next_after_drop(sess_ev, per, cfg.steps)
    if with_drivers and cfg.driver_model is not None:
        dm = cfg.driver_model
        result["drivers"] = driver_model(per, sess, cfg.steps, dm.from_step, dm.to_step,
                                         [c for c in dm.categorical if c in sess], [c for c in dm.numeric if c in sess],
                                         dm.reference_levels, cfg.confidence_level)
    result["insights"] = generate_insights(result, labels)
    return result


def _jsonable(obj):
    if isinstance(obj, pd.DataFrame):
        return json.loads(obj.to_json(orient="records"))
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    return obj


SKIP_KEYS = {"sessions_events", "sessions", "per_session", "ttc_minutes"}


def result_to_json(result: dict) -> dict:
    return _jsonable({k: v for k, v in result.items() if k not in SKIP_KEYS})


def write_outputs(result: dict, cfg: FunnelConfig, out_dir: str | Path) -> dict[str, Path]:
    from .report import render_html

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = {s: cfg.label(s) for s in cfg.steps}
    files: dict[str, Path] = {}
    files["funnel_png"] = plots.plot_funnel(result["summary"], out / "funnel.png")
    bd = result["segment_breakdowns"]
    if len(bd) and "device" in set(bd["dimension"]):
        files["device_png"] = plots.plot_segment_steps(bd[bd["dimension"] == "device"], cfg.steps, labels,
                                                       out / "segment_device.png", "Step conversion by device (95% Wilson CI)")
    if len(bd) and "traffic_source" in set(bd["dimension"]):
        files["source_png"] = plots.plot_segment_steps(bd[bd["dimension"] == "traffic_source"], cfg.steps, labels,
                                                       out / "segment_traffic_source.png", "Step conversion by traffic source (95% Wilson CI)")
    files["ttc_png"] = plots.plot_time_to_convert(result["ttc_minutes"], out / "time_to_convert.png")
    if "next_after_drop" in result and len(result["next_after_drop"]):
        files["paths_png"] = plots.plot_next_after_drop(result["next_after_drop"], labels, out / "dropoff_next_event.png")
    if "drivers" in result and len(result["drivers"]["table"]):
        d = result["drivers"]
        files["drivers_png"] = plots.plot_odds_ratios(d["table"], out / "driver_odds_ratios.png",
                                                      f"Drop-off drivers: {labels[d['from_step']]} -> {labels[d['to_step']]}")
    result["summary"].to_csv(out / "funnel_summary.csv", index=False)
    bd.to_csv(out / "segment_breakdowns.csv", index=False)
    result["pairwise_tests"].to_csv(out / "segment_pairwise_tests.csv", index=False)
    result["omnibus_tests"].to_csv(out / "segment_omnibus_tests.csv", index=False)
    if "top_paths" in result:
        result["top_paths"].to_csv(out / "top_paths.csv", index=False)
        result["next_after_drop"].to_csv(out / "next_after_drop.csv", index=False)
    if "drivers" in result:
        result["drivers"]["table"].to_csv(out / "driver_odds_ratios.csv", index=False)
    (out / "insights.txt").write_text("\n".join(result["insights"]) + "\n")
    (out / "analysis.json").write_text(json.dumps(result_to_json(result), indent=2, default=str))
    files["report_html"] = render_html(result, cfg, files, out / "report.html")
    return files
