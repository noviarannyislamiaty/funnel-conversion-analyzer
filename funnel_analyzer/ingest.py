"""Event log ingestion and sessionisation (inactivity timeout rule)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["user_id", "timestamp", "event_name"]
SESSION_ATTRS = ["device", "traffic_source", "country"]


def load_events(path: str | Path) -> pd.DataFrame:
    """Read a CSV (optionally gzip-compressed) event log and validate it."""
    df = pd.read_csv(path)
    return clean_events(df)


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"event log is missing required columns: {missing}")
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["user_id", "timestamp", "event_name"])
    out["user_id"] = out["user_id"].astype(str)
    out["event_name"] = out["event_name"].astype(str).str.strip().str.lower()
    if "event_id" in out.columns:
        out = out.drop_duplicates(subset=["event_id"])
    sort_cols = ["user_id", "timestamp"] + (["event_id"] if "event_id" in out.columns else [])
    return out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def sessionise(events: pd.DataFrame, timeout_minutes: float = 30.0) -> pd.DataFrame:
    """Assign a session id: a new session starts when a user is inactive > timeout.

    Adds columns: session_id, session_index (0-based per user), event_idx (0-based
    position within session) and visitor_type ('new' for a user's first session in
    the log, otherwise 'returning').
    """
    df = clean_events(events) if not np.issubdtype(events["timestamp"].dtype, np.datetime64) else events.copy()
    df = df.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    gap = df.groupby("user_id")["timestamp"].diff()
    new_session = gap.isna() | (gap > pd.Timedelta(minutes=timeout_minutes))
    df["session_index"] = new_session.astype(int).groupby(df["user_id"]).cumsum() - 1
    df["session_id"] = df["user_id"] + "_s" + df["session_index"].astype(str)
    df["event_idx"] = df.groupby("session_id").cumcount()
    df["visitor_type"] = np.where(df["session_index"] == 0, "new", "returning")
    return df


def session_table(sessions: pd.DataFrame) -> pd.DataFrame:
    """One row per session with attributes from its first event and simple counts."""
    g = sessions.groupby("session_id", sort=False)
    first = g.first()
    tab = pd.DataFrame({
        "user_id": first["user_id"],
        "start": first["timestamp"],
        "end": g["timestamp"].max(),
        "n_events": g.size(),
        "visitor_type": first["visitor_type"],
    })
    for c in SESSION_ATTRS:
        if c in sessions.columns:
            tab[c] = first[c]
    tab["duration_s"] = (tab["end"] - tab["start"]).dt.total_seconds()
    tab["hour_of_day"] = tab["start"].dt.hour
    counts = pd.crosstab(sessions["session_id"], sessions["event_name"])
    for name, col in [("product_view", "n_product_views"), ("search", "n_search")]:
        tab[col] = counts[name].reindex(tab.index).fillna(0).astype(int) if name in counts.columns else 0
    return tab
