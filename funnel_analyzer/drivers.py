"""Drop-off driver model: logistic regression on session features with odds ratios.

The model is fitted by Newton-Raphson (IRLS) in numpy so that standard errors,
Wald confidence intervals and p-values are available. Odds ratios > 1 mean the
feature is associated with a HIGHER chance of dropping off between the two steps.
A 5-fold cross-validated ROC AUC (scikit-learn) is reported as an honest measure
of how much the features explain - this is an association model, not causal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def build_design(sess: pd.DataFrame, categorical: list[str], numeric: list[str],
                 reference_levels: dict[str, str] | None = None) -> pd.DataFrame:
    reference_levels = reference_levels or {}
    parts = []
    for c in categorical:
        col = sess[c].astype(str)
        levels = sorted(col.unique())
        ref = reference_levels.get(c, levels[0])
        if ref not in levels:
            ref = levels[0]
        for lvl in levels:
            if lvl != ref:
                parts.append((col == lvl).astype(float).rename(f"{c}={lvl}"))
    for c in numeric:
        parts.append(sess[c].astype(float).rename(c))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=sess.index)


def fit_logit(X: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-10, ridge: float = 1e-8):
    """Unpenalised logistic regression via IRLS. X must include an intercept column."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = p * (1 - p)
        H = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        g = X.T @ (y - p)
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    eta = np.clip(X @ beta, -30, 30)
    p = 1 / (1 + np.exp(-eta))
    H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
    cov = np.linalg.inv(H)
    return beta, np.sqrt(np.diag(cov))


def driver_model(per_session: pd.DataFrame, sess: pd.DataFrame, steps: list[str], from_step: str, to_step: str,
                 categorical: list[str], numeric: list[str], reference_levels: dict | None = None,
                 confidence: float = 0.95, seed: int = 0) -> dict:
    k_from, k_to = steps.index(from_step), steps.index(to_step)
    reached = per_session["depth"] >= k_from + 1
    sub = sess.loc[per_session.index[reached]]
    y = (per_session.loc[reached, "depth"] < k_to + 1).astype(float).to_numpy()  # 1 = dropped
    Xdf = build_design(sub, categorical, numeric, reference_levels)
    # standardise numeric columns so their odds ratio is "per 1 SD"
    scales = {}
    for c in numeric:
        sd = Xdf[c].std(ddof=0)
        scales[c] = float(sd) if sd > 0 else 1.0
        Xdf[c] = (Xdf[c] - Xdf[c].mean()) / scales[c]
    X = np.column_stack([np.ones(len(Xdf)), Xdf.to_numpy()])
    beta, se = fit_logit(X, y)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    names = ["intercept"] + list(Xdf.columns)
    tab = pd.DataFrame({"feature": names, "coef": beta, "se": se})
    lim = lambda v: np.exp(np.clip(v, -50, 50))  # noqa: E731  (guards separation in tiny samples)
    tab["odds_ratio"] = lim(tab["coef"])
    tab["or_ci_low"] = lim(tab["coef"] - z * tab["se"])
    tab["or_ci_high"] = lim(tab["coef"] + z * tab["se"])
    tab["p_value"] = 2 * stats.norm.sf(np.abs(tab["coef"] / tab["se"]))
    tab["unit"] = ["-"] + ["vs reference" if "=" in n else f"per 1 SD ({scales[n]:.2f})" for n in names[1:]]
    auc = float("nan")
    if len(np.unique(y)) == 2 and min(np.bincount(y.astype(int))) >= 5:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        auc = float(cross_val_score(LogisticRegression(max_iter=2000), Xdf.to_numpy(), y, cv=cv, scoring="roc_auc").mean())
    return {"from_step": from_step, "to_step": to_step, "n": int(len(y)), "drop_rate": float(y.mean()) if len(y) else float("nan"),
            "cv_auc": auc, "table": tab[tab["feature"] != "intercept"].sort_values("odds_ratio", ascending=False).reset_index(drop=True),
            "intercept": float(beta[0])}
