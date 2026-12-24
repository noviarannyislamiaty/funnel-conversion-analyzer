"""Segment breakdowns and significance tests between segments."""
from __future__ import annotations

from itertools import combinations

import pandas as pd

from .stats import adjust_pvalues, chi_square_independence, two_proportion_ztest, wilson_interval


def _transitions(steps: list[str]) -> list[tuple[int, str, str]]:
    """(index of 'to' step, from, to) for each consecutive pair plus the overall pair."""
    pairs = [(k, steps[k - 1], steps[k]) for k in range(1, len(steps))]
    return pairs + [(len(steps) - 1, steps[0], steps[-1])]


def _counts(depth: pd.Series, from_k: int, to_k: int) -> tuple[int, int]:
    base = int((depth >= from_k + 1).sum())
    hit = int((depth >= to_k + 1).sum())
    return hit, base


def segment_breakdown(per_session: pd.DataFrame, sess: pd.DataFrame, steps: list[str], dimension: str,
                      confidence: float = 0.95, min_sessions: int = 100) -> pd.DataFrame:
    """Conversion of every transition for every level of `dimension` (levels below min_sessions dropped)."""
    df = per_session[["depth"]].join(sess[[dimension]])
    rows = []
    for level, grp in df.groupby(dimension, observed=True):
        if (grp["depth"] >= 1).sum() < min_sessions:
            continue
        for to_k, a, b in _transitions(steps):
            from_k = 0 if (a == steps[0] and b == steps[-1]) else to_k - 1
            hit, base = _counts(grp["depth"], from_k, to_k)
            lo, hi = wilson_interval(hit, base, confidence) if base else (float("nan"),) * 2
            rows.append({"dimension": dimension, "level": level, "transition": f"{a} -> {b}",
                         "base": base, "converted": hit, "rate": hit / base if base else float("nan"),
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def segment_tests(breakdowns: pd.DataFrame, alpha: float = 0.05, correction: str = "holm") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Omnibus chi-square per (dimension, transition) and pairwise z-tests between levels.

    Each family (omnibus tests; pairwise tests) is corrected for multiple testing
    across the whole run with the chosen method.
    """
    omni, pair = [], []
    for (dim, tr), g in breakdowns.groupby(["dimension", "transition"], sort=False):
        g = g[g["base"] > 0]
        if len(g) < 2:
            continue
        chi2, p, dof = chi_square_independence(g["converted"].tolist(), g["base"].tolist())
        omni.append({"dimension": dim, "transition": tr, "chi2": chi2, "dof": dof, "p_value": p,
                     "max_gap_pp": 100 * (g["rate"].max() - g["rate"].min())})
        for (_, r1), (_, r2) in combinations(g.iterrows(), 2):
            z, pz = two_proportion_ztest(r1["converted"], r1["base"], r2["converted"], r2["base"])
            pair.append({"dimension": dim, "transition": tr, "level_a": r1["level"], "level_b": r2["level"],
                         "rate_a": r1["rate"], "rate_b": r2["rate"], "diff_pp": 100 * (r1["rate"] - r2["rate"]),
                         "z": z, "p_value": pz})
    omni_df, pair_df = pd.DataFrame(omni), pd.DataFrame(pair)
    for d in (omni_df, pair_df):
        if len(d):
            d["p_adjusted"] = adjust_pvalues(d["p_value"].to_numpy(), correction)
            d["significant"] = d["p_adjusted"] < alpha
    return omni_df, pair_df
