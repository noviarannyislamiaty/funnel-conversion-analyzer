import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from funnel_analyzer.config import load_config  # noqa: E402
from funnel_analyzer.ingest import load_events, sessionise  # noqa: E402
from funnel_analyzer.pipeline import run_analysis  # noqa: E402

STEPS = ["landing", "product_view", "add_to_cart", "checkout_start", "payment", "order_confirmed"]


def make_events(rows, user="u1", start="2026-12-01 10:00:00"):
    """rows: list of (minutes_offset, event_name[, extra dict])."""
    t0 = pd.Timestamp(start)
    out = []
    for i, r in enumerate(rows):
        extra = r[2] if len(r) > 2 else {}
        out.append({"event_id": f"{user}-{i}", "user_id": user, "timestamp": t0 + pd.Timedelta(minutes=r[0]),
                    "event_name": r[1], "device": extra.get("device", "desktop"),
                    "traffic_source": extra.get("traffic_source", "organic"), "country": extra.get("country", "US")})
    return pd.DataFrame(out)


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "config" / "funnel.json")


@pytest.fixture(scope="session")
def events(root):
    return load_events(root / "data" / "events.csv.gz")


@pytest.fixture(scope="session")
def sess_events(events, cfg):
    return sessionise(events, cfg.session_timeout_minutes)


@pytest.fixture(scope="session")
def result(events, cfg):
    return run_analysis(events, cfg)
