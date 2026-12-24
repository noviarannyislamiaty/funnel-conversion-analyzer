"""Path analysis: top paths, loops, and where dropped users went next."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .funnel import collapse_repeats

EXIT = "(exit)"


def session_paths(sessions: pd.DataFrame, max_len: int = 8) -> pd.Series:
    """Collapsed event path per session, e.g. 'landing > product_view > add_to_cart'."""
    df = sessions.sort_values(["session_id", "event_idx"], kind="mergesort")
    out = {}
    for sid, g in df.groupby("session_id", sort=False):
        names, _ = collapse_repeats(g["event_name"].to_numpy(), g["timestamp"].to_numpy())
        p = list(names[:max_len]) + (["..."] if len(names) > max_len else [])
        out[sid] = " > ".join(p)
    return pd.Series(out, name="path")


def top_paths(paths: pd.Series, per_session: pd.DataFrame, n_steps: int, top: int = 10) -> pd.DataFrame:
    df = paths.to_frame().join(per_session["depth"])
    df["converted"] = df["depth"] >= n_steps
    g = df.groupby("path").agg(sessions=("converted", "size"), conversions=("converted", "sum"))
    g["share"] = g["sessions"] / g["sessions"].sum()
    g["conversion_rate"] = g["conversions"] / g["sessions"]
    return g.sort_values(["sessions", "path"], ascending=[False, True]).head(top).reset_index()


def loop_stats(sessions: pd.DataFrame, steps: list[str]) -> dict:
    """Share of sessions that revisit an earlier funnel step after a later one (a loop)."""
    order = {s: i for i, s in enumerate(steps)}
    df = sessions[sessions["event_name"].isin(order)].sort_values(["session_id", "event_idx"], kind="mergesort")
    rank = df["event_name"].map(order).to_numpy()
    sid = df["session_id"].to_numpy()
    looped = set()
    run_max = {}
    for s, r in zip(sid, rank):
        m = run_max.get(s, -1)
        if r < m:
            looped.add(s)
        run_max[s] = max(m, r)
    n = sessions["session_id"].nunique()
    return {"sessions": int(n), "looping_sessions": len(looped), "loop_share": len(looped) / n if n else float("nan")}


def next_after_drop(sessions: pd.DataFrame, per_session: pd.DataFrame, steps: list[str]) -> pd.DataFrame:
    """For sessions that reached step k but not k+1: the first different event after step k (or exit)."""
    df = sessions.sort_values(["session_id", "event_idx"], kind="mergesort")
    groups = {sid: g for sid, g in df.groupby("session_id", sort=False)}
    rows = []
    for sid, r in per_session.iterrows():
        d = r["depth"]
        if d < 1 or d >= len(steps):
            continue
        step = steps[d - 1]
        t = r[f"t_{step}"]
        g = groups[sid]
        after = g[(g["timestamp"] > t) & (g["event_name"] != step)]
        nxt = after["event_name"].iloc[0] if len(after) else EXIT
        rows.append({"dropped_after": step, "next_event": nxt})
    res = pd.DataFrame(rows, columns=["dropped_after", "next_event"])
    if res.empty:
        return pd.DataFrame(columns=["dropped_after", "next_event", "sessions", "share_of_step_drops"])
    c = res.value_counts().rename("sessions").reset_index()
    c["share_of_step_drops"] = c["sessions"] / c.groupby("dropped_after")["sessions"].transform("sum")
    c["_order"] = c["dropped_after"].map({s: i for i, s in enumerate(steps)})
    return c.sort_values(["_order", "sessions"], ascending=[True, False]).drop(columns="_order").reset_index(drop=True)
