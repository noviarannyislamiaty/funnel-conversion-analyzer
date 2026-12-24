import pandas as pd
import pytest

from funnel_analyzer.funnel import funnel_summary, session_funnel
from funnel_analyzer.ingest import sessionise
from funnel_analyzer.sql_funnel import loose_funnel_sql, sql_funnel_counts, sql_session_depths, strict_funnel_sql
from tests.conftest import make_events


@pytest.mark.parametrize("mode", ["loose", "strict"])
@pytest.mark.parametrize("window", [5, 60])
def test_sql_matches_pandas_per_session(sess_events, cfg, mode, window):
    py = session_funnel(sess_events, cfg.steps, window, mode)["depth"].sort_index()
    sq = sql_session_depths(sess_events, cfg.steps, window, mode)
    assert sq.index.equals(py.index)
    assert (sq.values == py.values).all()


@pytest.mark.parametrize("mode", ["loose", "strict"])
def test_sql_matches_pandas_counts(sess_events, cfg, mode):
    py = funnel_summary(session_funnel(sess_events, cfg.steps, 60, mode), cfg.steps)["sessions"].tolist()
    assert sql_funnel_counts(sql_session_depths(sess_events, cfg.steps, 60, mode), len(cfg.steps)) == py


def test_sql_tricky_cases_match():
    frames = [
        make_events([(0, "landing"), (1, "search"), (2, "product_view"), (3, "add_to_cart")], user="a"),
        make_events([(0, "landing"), (100, "landing"), (101, "product_view")], user="b"),
        make_events([(0, "landing"), (1, "product_view"), (1, "product_view"), (2, "add_to_cart")], user="c"),
        make_events([(0, "add_to_cart"), (1, "landing")], user="d"),
    ]
    s = sessionise(pd.concat(frames), 1000)
    steps = ["landing", "product_view", "add_to_cart"]
    for mode in ("loose", "strict"):
        py = session_funnel(s, steps, 20, mode)["depth"].sort_index()
        sq = sql_session_depths(s, steps, 20, mode)
        assert list(py) == list(sq)


def test_sql_escapes_quotes():
    assert "'it''s'" in loose_funnel_sql(["a", "it's"], 10)
    assert "'it''s'" in strict_funnel_sql(["a", "it's"], 10)


def test_sql_invalid_mode(sess_events, cfg):
    with pytest.raises(ValueError):
        sql_session_depths(sess_events.head(10), cfg.steps, 10, "bad")
