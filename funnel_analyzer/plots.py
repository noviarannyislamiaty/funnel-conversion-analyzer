"""Static PNG charts (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.title.set_color(TEXT)


def plot_funnel(summary: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(summary))[::-1]
    ax.barh(y, summary["sessions"], color=SERIES[0], height=0.6)
    for yi, (_, r) in zip(y, summary.iterrows()):
        txt = f"{int(r['sessions']):,}  ({100 * r['overall_conversion']:.1f}% overall"
        txt += ")" if r.name == 0 else f", {100 * r['step_conversion']:.1f}% of prev)"
        ax.text(r["sessions"] + summary["sessions"].max() * 0.01, yi, txt, va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, summary["label"])
    ax.set_xlim(0, summary["sessions"].max() * 1.55)
    ax.set_xlabel("Sessions", color=MUTED)
    ax.set_title("Purchase funnel (sessions reaching each step)", loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_segment_steps(breakdown: pd.DataFrame, steps: list[str], labels: dict, path: Path, title: str) -> Path:
    trans = [f"{a} -> {b}" for a, b in zip(steps[:-1], steps[1:])]
    df = breakdown[breakdown["transition"].isin(trans)]
    levels = list(dict.fromkeys(df["level"]))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / max(1, len(levels))
    x = np.arange(len(trans))
    for i, lvl in enumerate(levels):
        g = df[df["level"] == lvl].set_index("transition").reindex(trans)
        err = np.vstack([g["rate"] - g["ci_low"], g["ci_high"] - g["rate"]]) * 100
        ax.bar(x + (i - (len(levels) - 1) / 2) * width, g["rate"] * 100, width * 0.92, yerr=err,
               color=SERIES[i % len(SERIES)], label=str(lvl), error_kw={"elinewidth": 1, "ecolor": MUTED, "capsize": 2})
    ax.set_xticks(x, [f"{labels.get(t.split(' -> ')[0], t)}\n-> {labels.get(t.split(' -> ')[1], t)}" for t in trans], fontsize=8)
    ax.set_ylabel("Step conversion (%)", color=MUTED)
    ax.set_ylim(0, 105)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=len(levels))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_time_to_convert(minutes: pd.Series, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    if len(minutes):
        ax.hist(minutes, bins=40, color=SERIES[0], edgecolor="white", linewidth=0.8)
        med = float(np.median(minutes))
        ax.axvline(med, color=TEXT, linewidth=1.2, linestyle="--")
        ax.text(med, ax.get_ylim()[1] * 0.95, f"  median {med:.1f} min", color=TEXT, fontsize=9, va="top")
    ax.set_xlabel("Minutes from landing to order confirmed", color=MUTED)
    ax.set_ylabel("Converted sessions", color=MUTED)
    ax.set_title("Time to convert", loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_next_after_drop(nxt: pd.DataFrame, labels: dict, path: Path, top: int = 12) -> Path:
    df = nxt.sort_values("sessions", ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    names = [f"after {labels.get(a, a)}  ->  {b}" for a, b in zip(df["dropped_after"], df["next_event"])]
    ax.barh(names, df["sessions"], color=SERIES[1], height=0.6)
    for i, (v, sh) in enumerate(zip(df["sessions"], df["share_of_step_drops"])):
        ax.text(v, i, f" {v:,} ({100 * sh:.0f}%)", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, df["sessions"].max() * 1.25 if len(df) else 1)
    ax.set_xlabel("Dropped sessions (share of drops at that step)", color=MUTED)
    ax.set_title("Where dropped sessions went next", loc="left", fontsize=11)
    ax.tick_params(axis="y", labelsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_odds_ratios(table: pd.DataFrame, path: Path, title: str) -> Path:
    df = table.sort_values("odds_ratio").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(df) + 1)))
    y = np.arange(len(df))
    sig = df["p_value"] < 0.05
    ax.hlines(y, df["or_ci_low"], df["or_ci_high"], color=MUTED, linewidth=1.5)
    ax.scatter(df["odds_ratio"], y, s=36, color=np.where(sig, SERIES[1], "#b0b0b0"), zorder=3)
    ax.axvline(1, color=TEXT, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y, df["feature"], fontsize=8)
    ax.set_xlabel("Odds ratio of dropping off (log scale, 95% CI; orange = p < 0.05)", color=MUTED)
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
