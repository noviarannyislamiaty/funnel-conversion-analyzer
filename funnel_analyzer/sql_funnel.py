"""SQL implementation of the same funnel (SQLite, standard library only).

Used to cross-check the pandas implementation and to hand a client a query they
can port to their warehouse. Both strict and loose modes are supported; the
conversion window is measured from the anchor (first step) like in pandas.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd


def load_into_sqlite(sessions: pd.DataFrame, conn: sqlite3.Connection | None = None) -> sqlite3.Connection:
    conn = conn or sqlite3.connect(":memory:")
    ev = pd.DataFrame({
        "session_id": sessions["session_id"].astype(str),
        "event_idx": sessions["event_idx"].astype(int),
        "event_name": sessions["event_name"].astype(str),
        "ts": sessions["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64),
    })
    ev.to_sql("events", conn, index=False, if_exists="replace")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_ev ON events(session_id, event_name, event_idx)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_ev2 ON events(session_id, event_idx)")
    return conn


def _q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def loose_funnel_sql(steps: list[str], window_minutes: float) -> str:
    w = int(window_minutes * 60 * 1e9)
    cols = ["e.session_id", "e.event_idx AS i1", "e.ts AS a"]
    sql = f"WITH anchors AS (SELECT {', '.join(cols)} FROM events e WHERE e.event_name = {_q(steps[0])})"
    prev = "anchors"
    for k in range(2, len(steps) + 1):
        sql += (f",\n s{k} AS (SELECT p.*, (SELECT MIN(e.event_idx) FROM events e WHERE e.session_id = p.session_id"
                f" AND e.event_name = {_q(steps[k - 1])} AND e.event_idx > p.i{k - 1} AND e.ts - p.a <= {w}) AS i{k} FROM {prev} p)")
        prev = f"s{k}"
    depth = "1 + " + " + ".join(f"(i{k} IS NOT NULL)" for k in range(2, len(steps) + 1))
    sql += (f",\n per_anchor AS (SELECT session_id, {depth} AS depth FROM {prev})"
            f"\nSELECT s.session_id, COALESCE(MAX(p.depth), 0) AS depth"
            f"\nFROM (SELECT DISTINCT session_id FROM events) s LEFT JOIN per_anchor p ON p.session_id = s.session_id"
            f"\nGROUP BY s.session_id")
    return sql


def strict_funnel_sql(steps: list[str], window_minutes: float) -> str:
    w = int(window_minutes * 60 * 1e9)
    values = ", ".join(f"({i + 1}, {_q(s)})" for i, s in enumerate(steps))
    return f"""WITH RECURSIVE steps(k, name) AS (VALUES {values}),
 c0 AS (SELECT session_id, event_idx, event_name, ts,
               LAG(event_name) OVER (PARTITION BY session_id ORDER BY event_idx) AS prev FROM events),
 c AS (SELECT session_id, event_name, ts,
              ROW_NUMBER() OVER (PARTITION BY session_id ORDER BY event_idx) AS p
       FROM c0 WHERE prev IS NULL OR prev <> event_name),
 walk(session_id, p, a, depth) AS (
   SELECT session_id, p, ts, 1 FROM c WHERE event_name = (SELECT name FROM steps WHERE k = 1)
   UNION ALL
   SELECT w.session_id, c.p, w.a, w.depth + 1
   FROM walk w
   JOIN c ON c.session_id = w.session_id AND c.p = w.p + 1
   JOIN steps st ON st.k = w.depth + 1 AND st.name = c.event_name
   WHERE c.ts - w.a <= {w})
SELECT s.session_id, COALESCE(MAX(walk.depth), 0) AS depth
FROM (SELECT DISTINCT session_id FROM events) s LEFT JOIN walk ON walk.session_id = s.session_id
GROUP BY s.session_id"""


def sql_session_depths(sessions: pd.DataFrame, steps: list[str], window_minutes: float = 60.0,
                       mode: str = "loose", conn: sqlite3.Connection | None = None) -> pd.Series:
    if mode not in ("loose", "strict"):
        raise ValueError("mode must be 'loose' or 'strict'")
    conn = load_into_sqlite(sessions, conn)
    sql = loose_funnel_sql(steps, window_minutes) if mode == "loose" else strict_funnel_sql(steps, window_minutes)
    res = pd.read_sql_query(sql, conn).set_index("session_id")["depth"].astype(int)
    return res.sort_index()


def sql_funnel_counts(depths: pd.Series, n_steps: int) -> list[int]:
    return [int((depths >= k).sum()) for k in range(1, n_steps + 1)]
