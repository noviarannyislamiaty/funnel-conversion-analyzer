"""Ordered funnel computation (strict and loose) with a conversion window.

Definitions (unit of analysis = session):

* loose  - steps must happen in order; any other events may happen in between.
* strict - after collapsing consecutive repeats of the same event, each step must
           be immediately followed by the next step (no other event in between).

Both modes anchor on an occurrence of the first step and only count later steps
whose timestamp is within `window_minutes` of that anchor. Every occurrence of the
first step is tried as an anchor; the session keeps the deepest result (earliest
anchor on ties). Order inside a session is the event position, so equal
timestamps are handled deterministically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import wilson_interval


def _loose_one(names: np.ndarray, ts: np.ndarray, steps: list[str], window_ns: int):
    best_depth, best_times = 0, []
    anchors = np.flatnonzero(names == steps[0])
    for a in anchors:
        times = [ts[a]]
        pos = a
        for step in steps[1:]:
            cand = np.flatnonzero((names[pos + 1:] == step))
            if cand.size == 0:
                break
            j = pos + 1 + cand[0]
            if ts[j] - ts[a] > window_ns:
                break
            times.append(ts[j])
            pos = j
        if len(times) > best_depth:
            best_depth, best_times = len(times), times
            if best_depth == len(steps):
                break
    return best_depth, best_times


def collapse_repeats(names: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop consecutive duplicates of the same event, keeping the first of each run."""
    if names.size == 0:
        return names, ts
    keep = np.ones(names.size, dtype=bool)
    keep[1:] = names[1:] != names[:-1]
    return names[keep], ts[keep]


def _strict_one(names: np.ndarray, ts: np.ndarray, steps: list[str], window_ns: int):
    names, ts = collapse_repeats(names, ts)
    best_depth, best_times = 0, []
    for a in np.flatnonzero(names == steps[0]):
        times = [ts[a]]
        k = 1
        while k < len(steps) and a + k < names.size and names[a + k] == steps[k] and ts[a + k] - ts[a] <= window_ns:
            times.append(ts[a + k])
            k += 1
        if len(times) > best_depth:
            best_depth, best_times = len(times), times
            if best_depth == len(steps):
                break
    return best_depth, best_times


def session_funnel(sessions: pd.DataFrame, steps: list[str], window_minutes: float = 60.0,
                   mode: str = "loose") -> pd.DataFrame:
    """Per-session funnel result: depth (steps reached) and the time each step was reached."""
    if mode not in ("loose", "strict"):
        raise ValueError("mode must be 'loose' or 'strict'")
    fn = _loose_one if mode == "loose" else _strict_one
    window_ns = int(window_minutes * 60 * 1e9)
    df = sessions.sort_values(["session_id", "event_idx"], kind="mergesort")
    names_all = df["event_name"].to_numpy()
    ts_all = df["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    sid = df["session_id"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1], True])
    ids, depths = [], []
    times = np.full((len(bounds) - 1, len(steps)), np.iinfo(np.int64).min, dtype=np.int64)
    for i in range(len(bounds) - 1):
        lo, hi = bounds[i], bounds[i + 1]
        d, t = fn(names_all[lo:hi], ts_all[lo:hi], steps, window_ns)
        ids.append(sid[lo])
        depths.append(d)
        times[i, :d] = t
    out = pd.DataFrame({"session_id": ids, "depth": depths}).set_index("session_id")
    for k, s in enumerate(steps):
        col = times[:, k]
        out[f"t_{s}"] = pd.to_datetime(col.view("datetime64[ns]"))  # int64 min is NaT
    return out


def funnel_summary(per_session: pd.DataFrame, steps: list[str], confidence: float = 0.95,
                   labels: dict | None = None) -> pd.DataFrame:
    """Counts, step conversion and overall conversion (with Wilson CIs) for each step."""
    labels = labels or {}
    depth = per_session["depth"].to_numpy()
    rows = []
    first = int((depth >= 1).sum())
    prev = None
    for k, s in enumerate(steps):
        n = int((depth >= k + 1).sum())
        step_base = first if prev is None else prev
        sc = n / step_base if step_base else float("nan")
        oc = n / first if first else float("nan")
        slo, shi = wilson_interval(n, step_base, confidence) if step_base else (float("nan"),) * 2
        olo, ohi = wilson_interval(n, first, confidence) if first else (float("nan"),) * 2
        rows.append({
            "step": s, "label": labels.get(s, s), "sessions": n,
            "step_conversion": sc, "step_ci_low": slo, "step_ci_high": shi,
            "overall_conversion": oc, "overall_ci_low": olo, "overall_ci_high": ohi,
            "dropped": (step_base - n) if prev is not None else 0,
        })
        prev = n
    return pd.DataFrame(rows)
