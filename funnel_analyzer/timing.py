"""Time-to-convert distributions."""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_to_convert(per_session: pd.DataFrame, steps: list[str], from_step: str | None = None,
                    to_step: str | None = None) -> pd.Series:
    """Minutes from `from_step` to `to_step` for sessions that reached `to_step`."""
    a, b = from_step or steps[0], to_step or steps[-1]
    ok = per_session[f"t_{b}"].notna() & per_session[f"t_{a}"].notna()
    return ((per_session.loc[ok, f"t_{b}"] - per_session.loc[ok, f"t_{a}"]).dt.total_seconds() / 60.0).rename("minutes")


def describe_minutes(x: pd.Series) -> dict:
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "p25": float("nan"), "median": float("nan"),
                "p75": float("nan"), "p90": float("nan")}
    q = np.percentile(x, [25, 50, 75, 90])
    return {"n": int(len(x)), "mean": float(x.mean()), "p25": float(q[0]), "median": float(q[1]),
            "p75": float(q[2]), "p90": float(q[3])}


def step_durations(per_session: pd.DataFrame, steps: list[str]) -> pd.DataFrame:
    rows = []
    for a, b in zip(steps[:-1], steps[1:]):
        d = describe_minutes(time_to_convert(per_session, steps, a, b))
        rows.append({"transition": f"{a} -> {b}", **d})
    return pd.DataFrame(rows)


def time_to_convert_by_segment(per_session: pd.DataFrame, sess: pd.DataFrame, steps: list[str], dimension: str) -> pd.DataFrame:
    t = time_to_convert(per_session, steps).to_frame().join(sess[[dimension]])
    rows = [{"dimension": dimension, "level": lvl, **describe_minutes(g["minutes"])}
            for lvl, g in t.groupby(dimension)]
    return pd.DataFrame(rows)
