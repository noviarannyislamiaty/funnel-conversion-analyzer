import math

import numpy as np
import pytest
from scipy import stats as st

from funnel_analyzer.stats import adjust_pvalues, chi_square_independence, two_proportion_ztest, wilson_interval


def test_wilson_known_value():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)


def test_wilson_zero_successes_has_positive_upper():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0 < hi < 0.2
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and 0.8 < lo < 1.0


def test_wilson_empty_returns_nan():
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_wilson_contains_point_estimate():
    for x, n in [(3, 10), (77, 300), (999, 1000)]:
        lo, hi = wilson_interval(x, n)
        assert lo <= x / n <= hi


def test_wilson_wider_at_higher_confidence():
    a = wilson_interval(30, 100, 0.90)
    b = wilson_interval(30, 100, 0.99)
    assert b[1] - b[0] > a[1] - a[0]


def test_wilson_rejects_invalid():
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_ztest_equal_rates_not_significant():
    z, p = two_proportion_ztest(50, 100, 50, 100)
    assert z == 0 and p == pytest.approx(1.0)


def test_ztest_matches_chi_square():
    z, p = two_proportion_ztest(80, 200, 50, 200)
    chi2, p2, _ = chi_square_independence([80, 50], [200, 200])
    assert z ** 2 == pytest.approx(chi2, rel=1e-9)
    assert p == pytest.approx(p2, rel=1e-9)


def test_ztest_sign():
    z, _ = two_proportion_ztest(10, 100, 40, 100)
    assert z < 0
    assert two_proportion_ztest(0, 10, 0, 10) == (0.0, 1.0)
    assert math.isnan(two_proportion_ztest(1, 0, 1, 10)[0])


def test_chi_square_matches_scipy():
    s, t = [30, 45, 60], [100, 100, 100]
    chi2, p, dof = chi_square_independence(s, t)
    ref = st.chi2_contingency(np.array([[a, b - a] for a, b in zip(s, t)]), correction=False)
    assert chi2 == pytest.approx(ref[0]) and p == pytest.approx(ref[1]) and dof == 2


def test_chi_square_single_group():
    assert chi_square_independence([5], [10])[1] == 1.0


def test_bonferroni():
    assert np.allclose(adjust_pvalues([0.01, 0.04, 0.5], "bonferroni"), [0.03, 0.12, 1.0])


def test_holm_known():
    assert np.allclose(adjust_pvalues([0.01, 0.04, 0.03], "holm"), [0.03, 0.06, 0.06])


def test_bh_known():
    assert np.allclose(adjust_pvalues([0.01, 0.04, 0.03, 0.2], "bh"), [0.04, 0.0533333, 0.0533333, 0.2])


def test_holm_is_monotone_and_ge_raw():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=30)
    adj = adjust_pvalues(p, "holm")
    assert (adj >= p - 1e-12).all()
    order = np.argsort(p)
    assert (np.diff(adj[order]) >= -1e-12).all()


def test_none_and_empty():
    assert np.allclose(adjust_pvalues([0.2, 0.3], "none"), [0.2, 0.3])
    assert len(adjust_pvalues([], "holm")) == 0


def test_unknown_method():
    with pytest.raises(ValueError):
        adjust_pvalues([0.1, 0.2], "magic")
