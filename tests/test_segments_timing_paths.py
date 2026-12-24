import pandas as pd
import pytest

from funnel_analyzer.funnel import session_funnel
from funnel_analyzer.ingest import session_table, sessionise
from funnel_analyzer.paths import EXIT, loop_stats, next_after_drop, session_paths, top_paths
from funnel_analyzer.segments import segment_breakdown, segment_tests
from funnel_analyzer.timing import describe_minutes, step_durations, time_to_convert
from tests.conftest import make_events

S3 = ["landing", "product_view", "add_to_cart"]


def tiny():
    frames = [
        make_events([(0, "landing", {"device": "mobile"}), (1, "product_view"), (2, "help_page")], user="a"),
        make_events([(0, "landing"), (1, "product_view"), (4, "add_to_cart")], user="b"),
        make_events([(0, "landing"), (1, "search")], user="c"),
        make_events([(0, "landing"), (1, "product_view"), (2, "add_to_cart"), (3, "product_view"), (4, "add_to_cart")], user="d"),
    ]
    s = sessionise(pd.concat(frames), 30)
    return s, session_table(s), session_funnel(s, S3, 60)


def test_breakdown_levels_and_rates():
    s, t, per = tiny()
    b = segment_breakdown(per, t, S3, "device", min_sessions=1)
    assert set(b["level"]) == {"desktop", "mobile"}
    mob = b[(b["level"] == "mobile") & (b["transition"] == "product_view -> add_to_cart")].iloc[0]
    assert mob["base"] == 1 and mob["converted"] == 0


def test_breakdown_min_sessions_filter():
    s, t, per = tiny()
    b = segment_breakdown(per, t, S3, "device", min_sessions=2)
    assert set(b["level"]) == {"desktop"}


def test_breakdown_has_overall_transition():
    s, t, per = tiny()
    b = segment_breakdown(per, t, S3, "device", min_sessions=1)
    desk = b[(b["level"] == "desktop") & (b["transition"] == "landing -> add_to_cart")].iloc[0]
    assert desk["base"] == 3 and desk["converted"] == 2


def test_segment_tests_columns():
    s, t, per = tiny()
    b = segment_breakdown(per, t, S3, "device", min_sessions=1)
    omni, pair = segment_tests(b)
    assert {"p_adjusted", "significant"} <= set(omni.columns) and {"diff_pp", "z"} <= set(pair.columns)


def test_time_to_convert_values():
    s, t, per = tiny()
    m = time_to_convert(per, S3)
    assert sorted(m.round(6).tolist()) == [2.0, 4.0]


def test_describe_minutes_empty():
    assert describe_minutes(pd.Series([], dtype=float))["n"] == 0
    d = describe_minutes(pd.Series([1.0, 2.0, 3.0, 4.0]))
    assert d["median"] == 2.5 and d["n"] == 4


def test_step_durations_rows():
    s, t, per = tiny()
    assert len(step_durations(per, S3)) == 2


def test_session_paths_collapse_and_truncate():
    s, t, per = tiny()
    p = session_paths(s, max_len=3)
    assert p[p.index.str.startswith("c_")].iloc[0] == "landing > search"
    assert p[p.index.str.startswith("d_")].iloc[0].endswith("...")


def test_top_paths_conversion():
    s, t, per = tiny()
    tp = top_paths(session_paths(s), per, len(S3))
    assert tp["sessions"].sum() == 4
    assert tp["conversions"].sum() == 2


def test_loop_detection():
    s, t, per = tiny()
    ls = loop_stats(s, S3)
    assert ls["looping_sessions"] == 1 and ls["loop_share"] == pytest.approx(0.25)


def test_next_after_drop():
    s, t, per = tiny()
    nx = next_after_drop(s, per, S3)
    got = {(r.dropped_after, r.next_event): r.sessions for r in nx.itertuples()}
    assert got[("product_view", "help_page")] == 1
    assert got[("landing", "search")] == 1


def test_next_after_drop_exit():
    s = sessionise(make_events([(0, "landing")]), 30)
    nx = next_after_drop(s, session_funnel(s, S3, 60), S3)
    assert nx.iloc[0]["next_event"] == EXIT and nx.iloc[0]["share_of_step_drops"] == 1.0


# ---- injected effects are recovered on the demo data ----

def _rate(result, dim, level, transition):
    b = result["segment_breakdowns"]
    return b[(b["dimension"] == dim) & (b["level"] == level) & (b["transition"] == transition)].iloc[0]["rate"]


def test_finds_mobile_checkout_bug(result):
    omni = result["omnibus_tests"]
    row = omni[(omni["dimension"] == "device") & (omni["transition"] == "checkout_start -> payment")].iloc[0]
    assert row["significant"] and row["max_gap_pp"] > 30
    assert _rate(result, "device", "mobile", "checkout_start -> payment") < _rate(result, "device", "desktop", "checkout_start -> payment") - 0.3


def test_device_not_flagged_on_unaffected_steps(result):
    omni = result["omnibus_tests"]
    other = omni[(omni["dimension"] == "device") & omni["transition"].isin(
        ["landing -> product_view", "product_view -> add_to_cart", "add_to_cart -> checkout_start", "payment -> order_confirmed"])]
    assert not other["significant"].any()


def test_finds_paid_social_cart_effect(result):
    omni = result["omnibus_tests"]
    row = omni[(omni["dimension"] == "traffic_source") & (omni["transition"] == "product_view -> add_to_cart")].iloc[0]
    assert row["significant"]
    rates = result["segment_breakdowns"].query("dimension == 'traffic_source' and transition == 'product_view -> add_to_cart'")
    assert rates.sort_values("rate").iloc[0]["level"] == "paid_social"


def test_finds_returning_visitor_effect(result):
    assert _rate(result, "visitor_type", "returning", "landing -> product_view") > _rate(result, "visitor_type", "new", "landing -> product_view") + 0.1


def test_country_null_control_not_significant(result):
    omni = result["omnibus_tests"]
    assert not omni[omni["dimension"] == "country"]["significant"].any()


def test_pairwise_adjusted_ge_raw(result):
    pw = result["pairwise_tests"]
    assert (pw["p_adjusted"] >= pw["p_value"] - 1e-15).all()


def test_dropped_mobile_users_go_to_help(result):
    nx = result["next_after_drop"]
    sub = nx[nx["dropped_after"] == "checkout_start"]
    assert sub.iloc[0]["next_event"] == "help_page"


def test_ttc_positive_and_ordered(result):
    t = result["time_to_convert"]
    assert 0 < t["p25"] <= t["median"] <= t["p75"] <= t["p90"] <= result["config"]["conversion_window_minutes"]
