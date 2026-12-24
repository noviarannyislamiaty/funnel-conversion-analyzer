import numpy as np
import pandas as pd
import pytest

from funnel_analyzer.funnel import collapse_repeats, funnel_summary, session_funnel
from funnel_analyzer.ingest import sessionise
from tests.conftest import STEPS, make_events

S3 = ["landing", "product_view", "add_to_cart"]


def depth(rows, mode="loose", window=60, steps=S3):
    s = sessionise(make_events(rows), 1000)
    return int(session_funnel(s, steps, window, mode)["depth"].iloc[0])


def test_full_path_loose_and_strict():
    rows = [(0, "landing"), (1, "product_view"), (2, "add_to_cart")]
    assert depth(rows, "loose") == 3 and depth(rows, "strict") == 3


def test_other_event_in_between_loose_only():
    rows = [(0, "landing"), (1, "search"), (2, "product_view"), (3, "add_to_cart")]
    assert depth(rows, "loose") == 3
    assert depth(rows, "strict") == 1


def test_repeats_allowed_in_strict():
    rows = [(0, "landing"), (1, "product_view"), (2, "product_view"), (3, "add_to_cart")]
    assert depth(rows, "strict") == 3


def test_out_of_order_not_counted():
    rows = [(0, "landing"), (1, "add_to_cart"), (2, "product_view")]
    assert depth(rows, "loose") == 2
    assert depth(rows, "strict") == 1


def test_no_first_step_depth_zero():
    assert depth([(0, "product_view"), (1, "add_to_cart")]) == 0


def test_window_cuts_late_steps():
    rows = [(0, "landing"), (10, "product_view"), (25, "add_to_cart")]
    assert depth(rows, "loose", window=20) == 2
    assert depth(rows, "loose", window=25) == 3  # boundary is inclusive
    assert depth(rows, "strict", window=20) == 2


def test_window_measured_from_anchor():
    rows = [(0, "landing"), (19, "product_view"), (38, "add_to_cart")]
    assert depth(rows, "loose", window=20) == 2


def test_later_anchor_can_complete():
    rows = [(0, "landing"), (100, "landing"), (101, "product_view"), (102, "add_to_cart")]
    assert depth(rows, "loose", window=20) == 3
    # strict collapses the repeated landing into its FIRST occurrence, so the window
    # is measured from minute 0 and the later steps fall outside it (documented rule)
    assert depth(rows, "strict", window=20) == 1


def test_strict_later_anchor_after_interruption():
    rows = [(0, "landing"), (1, "search"), (2, "landing"), (3, "product_view"), (4, "add_to_cart")]
    assert depth(rows, "strict") == 3


def test_step_times_recorded():
    s = sessionise(make_events([(0, "landing"), (2, "product_view"), (5, "add_to_cart")]), 30)
    r = session_funnel(s, S3, 60)
    assert (r["t_add_to_cart"].iloc[0] - r["t_landing"].iloc[0]) == pd.Timedelta(minutes=5)


def test_unreached_steps_are_nat():
    s = sessionise(make_events([(0, "landing")]), 30)
    r = session_funnel(s, S3, 60)
    assert r["t_product_view"].isna().all()


def test_equal_timestamps_respect_order():
    rows = [(0, "landing"), (0, "product_view"), (0, "add_to_cart")]
    assert depth(rows, "loose") == 3


def test_invalid_mode():
    s = sessionise(make_events([(0, "landing")]), 30)
    with pytest.raises(ValueError):
        session_funnel(s, S3, 60, "fuzzy")


def test_collapse_repeats():
    names = np.array(["a", "a", "b", "a", "a"])
    n, t = collapse_repeats(names, np.arange(5))
    assert list(n) == ["a", "b", "a"] and list(t) == [0, 2, 3]


def test_summary_counts_and_rates():
    per = pd.DataFrame({"depth": [0, 1, 1, 2, 3, 3]})
    s = funnel_summary(per, S3)
    assert list(s["sessions"]) == [5, 3, 2]
    assert s["step_conversion"].iloc[1] == pytest.approx(3 / 5)
    assert s["step_conversion"].iloc[2] == pytest.approx(2 / 3)
    assert s["overall_conversion"].iloc[2] == pytest.approx(2 / 5)
    assert list(s["dropped"]) == [0, 2, 1]


def test_summary_ci_brackets_rates():
    per = pd.DataFrame({"depth": [1] * 50 + [2] * 30 + [3] * 20})
    s = funnel_summary(per, S3)
    assert ((s["step_ci_low"] <= s["step_conversion"]) & (s["step_conversion"] <= s["step_ci_high"])).all()


def test_loose_never_below_strict(sess_events, cfg):
    lo = session_funnel(sess_events, cfg.steps, 60, "loose")["depth"]
    st = session_funnel(sess_events, cfg.steps, 60, "strict")["depth"]
    assert (lo >= st.reindex(lo.index)).all()


def test_funnel_counts_monotone(result):
    assert (np.diff(result["summary"]["sessions"]) <= 0).all()


def test_wider_window_never_lowers_conversion(sess_events, cfg):
    a = session_funnel(sess_events, cfg.steps, 5, "loose")["depth"].sum()
    b = session_funnel(sess_events, cfg.steps, 60, "loose")["depth"].sum()
    assert b >= a


def test_short_window_reduces_conversions(sess_events, cfg):
    s5 = funnel_summary(session_funnel(sess_events, cfg.steps, 5, "loose"), cfg.steps)
    s60 = funnel_summary(session_funnel(sess_events, cfg.steps, 60, "loose"), cfg.steps)
    assert s5["sessions"].iloc[-1] < s60["sessions"].iloc[-1]
