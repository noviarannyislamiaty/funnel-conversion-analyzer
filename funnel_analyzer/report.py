"""Self-contained HTML report (charts embedded as base64)."""
from __future__ import annotations

import base64
import html
from pathlib import Path

import pandas as pd

CSS = """body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;max-width:1000px;margin:24px auto;padding:0 16px;line-height:1.45}
h1{font-size:22px;margin-bottom:4px}h2{font-size:17px;margin-top:28px;border-bottom:1px solid #e6e6e6;padding-bottom:4px}
.meta{color:#666}table{border-collapse:collapse;font-size:12px;margin:8px 0}td,th{border-bottom:1px solid #eee;padding:4px 8px;text-align:right}
th{background:#f7f7f7}td:first-child,th:first-child{text-align:left}img{max-width:100%;margin:8px 0}li{margin:4px 0}
.note{color:#666;font-size:12px}"""


def _img(path: Path | None) -> str:
    if not path or not Path(path).exists():
        return ""
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img alt="{html.escape(Path(path).stem)}" src="data:image/png;base64,{b64}">'


def _table(df: pd.DataFrame, pct_cols=(), digits: int = 3) -> str:
    if df is None or len(df) == 0:
        return "<p class='note'>No data.</p>"
    d = df.copy()
    for c in d.columns:
        if c in pct_cols:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{100 * v:.1f}%")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}g}")
    return d.to_html(index=False, escape=True, border=0)


def render_html(result: dict, cfg, files: dict, path: Path) -> Path:
    s = result["summary"]
    pct = ("step_conversion", "step_ci_low", "step_ci_high", "overall_conversion", "overall_ci_low", "overall_ci_high")
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(cfg.name)}</title><style>{CSS}</style></head><body>",
             f"<h1>{html.escape(cfg.name)}</h1>",
             f"<p class='meta'>{result['n_events']:,} events, {result['n_users']:,} users, {result['n_sessions']:,} sessions "
             f"({cfg.session_timeout_minutes:g}-minute inactivity rule). Mode: {cfg.mode}; conversion window "
             f"{cfg.conversion_window_minutes:g} min; {cfg.correction} correction at alpha = {cfg.alpha}. Synthetic data for a fictional client.</p>",
             "<h2>Key insights</h2><ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in result["insights"]) + "</ul>",
             "<h2>Funnel</h2>", _img(files.get("funnel_png")),
             _table(s.drop(columns=["step"]), pct),
             f"<p class='note'>Same data in {result['other_mode']} mode:</p>",
             _table(result["summary_other_mode"][["label", "sessions", "step_conversion", "overall_conversion"]], pct),
             "<h2>Segments</h2>", _img(files.get("device_png")), _img(files.get("source_png")),
             "<p class='note'>Omnibus chi-square tests per dimension and transition:</p>",
             _table(result["omnibus_tests"]),
             "<p class='note'>Significant pairwise two-proportion z-tests (adjusted):</p>",
             _table(result["pairwise_tests"][result["pairwise_tests"]["significant"]] if len(result["pairwise_tests"]) else None,
                    ("rate_a", "rate_b")),
             "<h2>Time to convert</h2>", _img(files.get("ttc_png")), _table(result["step_durations"]),
             _table(result["ttc_by_device"])]
    if "top_paths" in result:
        parts += ["<h2>Paths</h2>", _img(files.get("paths_png")), _table(result["top_paths"], ("share", "conversion_rate")),
                  f"<p>{result['loops']['looping_sessions']:,} of {result['loops']['sessions']:,} sessions "
                  f"({100 * result['loops']['loop_share']:.1f}%) loop back to an earlier funnel step.</p>"]
    if "drivers" in result:
        d = result["drivers"]
        parts += ["<h2>Drop-off drivers</h2>", _img(files.get("drivers_png")),
                  f"<p>Logistic regression on {d['n']:,} sessions that reached {html.escape(cfg.label(d['from_step']))}; "
                  f"outcome = did not reach {html.escape(cfg.label(d['to_step']))} (drop rate {100 * d['drop_rate']:.1f}%). "
                  f"5-fold CV ROC AUC = {d['cv_auc']:.3f}. Associations, not causal effects.</p>",
                  _table(d["table"])]
    parts.append("</body></html>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")
    return Path(path)
