import pandas as pd
import pytest

from funnel_analyzer.ingest import clean_events, session_table, sessionise
from tests.conftest import make_events


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        clean_events(pd.DataFrame({"user_id": ["a"], "event_name": ["x"]}))


def test_clean_sorts_and_lowercases():
    df = make_events([(5, "Payment "), (0, "LANDING")])
    out = clean_events(df)
    assert list(out["event_name"]) == ["landing", "payment"]


def test_clean_drops_duplicate_event_ids_and_bad_timestamps():
    df = make_events([(0, "landing"), (1, "product_view")])
    df = pd.concat([df, df.iloc[[0]]])
    df.loc[len(df)] = {"event_id": "x", "user_id": "u1", "timestamp": "not a date", "event_name": "landing",
                       "device": "desktop", "traffic_source": "organic", "country": "US"}
    out = clean_events(df)
    assert len(out) == 2


def test_gap_under_timeout_same_session():
    s = sessionise(make_events([(0, "landing"), (29, "product_view")]), 30)
    assert s["session_id"].nunique() == 1
    # exactly the timeout still continues the session; one minute more starts a new one
    assert sessionise(make_events([(0, "landing"), (30, "product_view")]), 30)["session_id"].nunique() == 1
    assert sessionise(make_events([(0, "landing"), (31, "product_view")]), 30)["session_id"].nunique() == 2


def test_inactivity_measured_from_last_event_not_first():
    s = sessionise(make_events([(0, "landing"), (25, "search"), (50, "product_view"), (75, "search")]), 30)
    assert s["session_id"].nunique() == 1


def test_custom_timeout():
    s = sessionise(make_events([(0, "landing"), (11, "search")]), 10)
    assert s["session_id"].nunique() == 2


def test_users_never_share_sessions():
    df = pd.concat([make_events([(0, "landing")], user="a"), make_events([(1, "landing")], user="b")])
    assert sessionise(df, 30)["session_id"].nunique() == 2


def test_visitor_type_and_event_idx():
    s = sessionise(make_events([(0, "landing"), (1, "search"), (120, "landing")]), 30)
    assert list(s["visitor_type"]) == ["new", "new", "returning"]
    assert list(s["event_idx"]) == [0, 1, 0]


def test_unsorted_input_is_sorted():
    df = make_events([(10, "product_view"), (0, "landing")])
    s = sessionise(df, 30)
    assert list(s["event_name"]) == ["landing", "product_view"]


def test_session_table_attributes():
    df = make_events([(0, "landing", {"device": "mobile"}), (2, "product_view"), (3, "product_view"), (4, "search")])
    t = session_table(sessionise(df, 30))
    r = t.iloc[0]
    assert r["device"] == "mobile" and r["n_product_views"] == 2 and r["n_search"] == 1
    assert r["n_events"] == 4 and r["duration_s"] == 240


def test_real_data_sessionisation_matches_ground_truth(sess_events, root):
    import json
    truth = json.loads((root / "data" / "ground_truth.json").read_text())
    # each injected long pause (>30 min) splits one visit into two sessions
    assert sess_events["session_id"].nunique() == truth["n_visits"] + truth["n_long_pauses"]


def test_real_data_size(events, root):
    import json
    truth = json.loads((root / "data" / "ground_truth.json").read_text())
    assert len(events) == truth["n_events"]
    assert 45_000 <= len(events) <= 55_000
