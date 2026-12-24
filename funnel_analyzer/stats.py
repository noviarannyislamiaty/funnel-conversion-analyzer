"""Statistical helpers: Wilson intervals, two-proportion z-test, chi-square, corrections."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (nan, nan) when n == 0."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def two_proportion_ztest(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    """Pooled two-sided two-proportion z-test. Returns (z, p_value)."""
    if n1 <= 0 or n2 <= 0:
        return (float("nan"), float("nan"))
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0)
    z = (p1 - p2) / se
    return (z, float(2 * stats.norm.sf(abs(z))))


def chi_square_independence(successes: list[int], totals: list[int]) -> tuple[float, float, int]:
    """Chi-square test of equal proportions across k groups. Returns (chi2, p, dof)."""
    table = np.array([[s, t - s] for s, t in zip(successes, totals)], dtype=float)
    table = table[table.sum(axis=1) > 0]
    if table.shape[0] < 2 or (table.sum(axis=0) == 0).any():
        return (0.0, 1.0, max(0, table.shape[0] - 1))
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    return (float(chi2), float(p), int(dof))


def adjust_pvalues(pvalues, method: str = "holm") -> np.ndarray:
    """Multiple-testing correction: holm, bonferroni, bh (Benjamini-Hochberg) or none."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0 or method == "none":
        return p.copy()
    if method == "bonferroni":
        return np.minimum(1.0, p * m)
    order = np.argsort(p)
    ranked = p[order]
    if method == "holm":
        adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    elif method == "bh":
        adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    else:
        raise ValueError(f"unknown correction method {method!r}")
    out = np.empty(m)
    out[order] = np.minimum(1.0, adj)
    return out
