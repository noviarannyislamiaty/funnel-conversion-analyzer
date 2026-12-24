"""Deterministic insight sentences generated from analysis results (no LLM, no randomness)."""
from __future__ import annotations

import pandas as pd


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def biggest_drop(summary: pd.DataFrame) -> dict | None:
    s = summary.iloc[1:]
    if s.empty:
        return None
    r = s.loc[s["step_conversion"].idxmin()]
    prev = summary.iloc[summary.index.get_loc(r.name) - 1]
    return {"from": prev["step"], "to": r["step"], "from_label": prev["label"], "to_label": r["label"],
            "rate": float(r["step_conversion"]), "dropped": int(r["dropped"])}


def generate_insights(result: dict, labels: dict | None = None) -> list[str]:
    labels = labels or {}
    lab = lambda s: labels.get(s, s)  # noqa: E731
    out: list[str] = []
    summ: pd.DataFrame = result["summary"]
    first, last = summ.iloc[0], summ.iloc[-1]
    out.append(f"{int(first['sessions']):,} sessions entered the funnel and {int(last['sessions']):,} reached "
               f"{last['label']} ({_pct(last['overall_conversion'], 2)} overall, 95% CI "
               f"{_pct(last['overall_ci_low'], 2)}-{_pct(last['overall_ci_high'], 2)}).")
    bd = biggest_drop(summ)
    if bd:
        out.append(f"The weakest step is {bd['from_label']} -> {bd['to_label']}: only {_pct(bd['rate'])} continue "
                   f"and {bd['dropped']:,} sessions are lost there.")
    pair: pd.DataFrame = result.get("pairwise_tests", pd.DataFrame())
    if len(pair) and "significant" in pair:
        sig = pair[pair["significant"] & ~pair["transition"].str.startswith(f"{summ.iloc[0]['step']} -> {summ.iloc[-1]['step']}")]
        if len(sig):
            top = (sig.reindex(sig["diff_pp"].abs().sort_values(ascending=False).index)
                   .drop_duplicates(subset=["dimension", "transition"]).head(3))
            for _, r in top.iterrows():
                lo, hi = (r["level_a"], r["level_b"]) if r["diff_pp"] < 0 else (r["level_b"], r["level_a"])
                lo_rate, hi_rate = min(r["rate_a"], r["rate_b"]), max(r["rate_a"], r["rate_b"])
                a, b = r["transition"].split(" -> ")
                out.append(f"At {lab(a)} -> {lab(b)}, {r['dimension']} '{lo}' converts at {_pct(lo_rate)} vs "
                           f"{_pct(hi_rate)} for '{hi}' ({abs(r['diff_pp']):.1f} pp gap, adjusted p = {r['p_adjusted']:.2g}).")
    omni: pd.DataFrame = result.get("omnibus_tests", pd.DataFrame())
    if len(omni) and "significant" in omni:
        clean = [d for d, g in omni.groupby("dimension", sort=False) if not g["significant"].any()]
        if clean:
            out.append("No significant conversion differences after multiple-testing correction for: "
                       + ", ".join(clean) + ".")
    ttc = result.get("time_to_convert")
    if ttc and ttc.get("n", 0) > 0:
        out.append(f"Converting sessions take a median of {ttc['median']:.1f} minutes from first to last step "
                   f"(90th percentile {ttc['p90']:.1f} minutes).")
    nxt: pd.DataFrame = result.get("next_after_drop", pd.DataFrame())
    if bd and len(nxt):
        sub = nxt[(nxt["dropped_after"] == bd["from"]) & (nxt["next_event"] != "(exit)")]
        if len(sub):
            r = sub.iloc[0]
            out.append(f"Of sessions that stopped after {bd['from_label']}, {_pct(r['share_of_step_drops'])} went to "
                       f"'{r['next_event']}' next.")
    drv = result.get("drivers")
    if drv and len(drv["table"]):
        t = drv["table"]
        sig = t[t["p_value"] < 0.05]
        if len(sig):
            r = sig.iloc[0]
            out.append(f"Drop-off model ({lab(drv['from_step'])} -> {lab(drv['to_step'])}, n = {drv['n']:,}): "
                       f"'{r['feature']}' has the highest odds ratio of dropping, {r['odds_ratio']:.2f} "
                       f"(95% CI {r['or_ci_low']:.2f}-{r['or_ci_high']:.2f}); cross-validated AUC {drv['cv_auc']:.2f}.")
    loops = result.get("loops")
    if loops:
        out.append(f"{_pct(loops['loop_share'])} of sessions loop back to an earlier funnel step at least once.")
    return out
