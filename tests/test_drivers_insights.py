import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from funnel_analyzer.drivers import build_design, fit_logit
from funnel_analyzer.insights import biggest_drop, generate_insights


def test_build_design_reference_level():
    df = pd.DataFrame({"device": ["desktop", "mobile", "tablet"], "x": [1, 2, 3]})
    X = build_design(df, ["device"], ["x"], {"device": "desktop"})
    assert list(X.columns) == ["device=mobile", "device=tablet", "x"]
    # an unknown reference level falls back to the first level alphabetically
    X = build_design(pd.DataFrame({"device": ["a", "b"]}), ["device"], [], {"device": "zzz"})
    assert list(X.columns) == ["device=b"]


def test_fit_logit_matches_sklearn_unpenalised():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2000, 3))
    y = (rng.uniform(size=2000) < 1 / (1 + np.exp(-(0.5 + X @ [1.0, -0.5, 0.0])))).astype(float)
    beta, se = fit_logit(np.column_stack([np.ones(2000), X]), y)
    import inspect
    params = inspect.signature(LogisticRegression).parameters
    kw = {"alpha": 0.0} if "alpha" in params else {"C": 1e10}  # unpenalised across sklearn versions
    sk = LogisticRegression(max_iter=5000, **kw).fit(X, y)
    assert np.allclose(beta[1:], sk.coef_[0], atol=1e-3)
    assert (se > 0).all()


def test_fit_logit_recovers_coefficients():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20000, 2))
    y = (rng.uniform(size=20000) < 1 / (1 + np.exp(-(X @ [0.8, -1.2])))).astype(float)
    beta, _ = fit_logit(np.column_stack([np.ones(20000), X]), y)
    assert beta[1] == pytest.approx(0.8, abs=0.08) and beta[2] == pytest.approx(-1.2, abs=0.08)


def test_driver_model_flags_mobile(result):
    d = result["drivers"]
    top = d["table"].iloc[0]
    assert top["feature"] == "device=mobile" and top["odds_ratio"] > 3 and top["p_value"] < 1e-6
    assert top["or_ci_low"] > 1


def test_driver_model_tablet_like_desktop(result):
    t = result["drivers"]["table"].set_index("feature")
    assert t.loc["device=tablet", "or_ci_low"] < 1 < t.loc["device=tablet", "or_ci_high"]


def test_driver_model_basic_fields(result):
    d = result["drivers"]
    assert d["n"] == int(result["summary"].set_index("step").loc["checkout_start", "sessions"])
    assert 0.5 < d["cv_auc"] < 1
    assert 0 < d["drop_rate"] < 1


def test_biggest_drop():
    s = pd.DataFrame({"step": ["a", "b", "c"], "label": ["A", "B", "C"], "step_conversion": [1, 0.8, 0.3],
                      "dropped": [0, 20, 56]})
    assert biggest_drop(s)["to"] == "c"


def test_insights_deterministic(result, cfg):
    labels = {s: cfg.label(s) for s in cfg.steps}
    assert generate_insights(result, labels) == generate_insights(result, labels)


def test_insights_mention_key_findings(result):
    text = " ".join(result["insights"])
    assert "mobile" in text and "paid_social" in text and "country" in text
    assert result["insights"][0].startswith(f"{int(result['summary']['sessions'].iloc[0]):,} sessions")


def test_insights_report_weakest_step(result):
    assert any("weakest step" in i for i in result["insights"])
