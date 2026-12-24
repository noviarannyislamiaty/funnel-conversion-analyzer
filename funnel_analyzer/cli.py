"""Command-line interface: generate | analyze | sql."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PROJECT_ROOT, load_config
from .generate import write_dataset
from .ingest import load_events, sessionise
from .pipeline import run_analysis, write_outputs
from .sql_funnel import sql_funnel_counts, sql_session_depths

DEFAULT_EVENTS = PROJECT_ROOT / "data" / "events.csv.gz"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="funnel-analyzer", description="Conversion funnel & drop-off analyzer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write the seeded synthetic event log")
    g.add_argument("--out", default=str(PROJECT_ROOT / "data"))
    g.add_argument("--users", type=int, default=9800)
    g.add_argument("--seed", type=int, default=20261223)
    a = sub.add_parser("analyze", help="run the full analysis and write the report")
    a.add_argument("--events", default=str(DEFAULT_EVENTS))
    a.add_argument("--config", default=None)
    a.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    a.add_argument("--mode", choices=["loose", "strict"], default=None)
    a.add_argument("--window", type=float, default=None, help="conversion window in minutes")
    s = sub.add_parser("sql", help="compute funnel counts with the SQLite query")
    s.add_argument("--events", default=str(DEFAULT_EVENTS))
    s.add_argument("--config", default=None)
    s.add_argument("--mode", choices=["loose", "strict"], default=None)
    s.add_argument("--window", type=float, default=None)
    args = ap.parse_args(argv)

    if args.cmd == "generate":
        path, truth = write_dataset(args.out, args.users, args.seed)
        print(f"wrote {truth.n_events:,} events ({truth.n_visits:,} visits) to {path}")
        return 0
    cfg = load_config(args.config, mode=args.mode, conversion_window_minutes=args.window)
    events = load_events(args.events)
    if args.cmd == "analyze":
        result = run_analysis(events, cfg)
        files = write_outputs(result, cfg, args.out)
        print("\n".join(f"- {i}" for i in result["insights"]))
        print(f"report: {files['report_html']}")
        return 0
    depths = sql_session_depths(sessionise(events, cfg.session_timeout_minutes), cfg.steps,
                                cfg.conversion_window_minutes, cfg.mode)
    print(json.dumps(dict(zip(cfg.steps, sql_funnel_counts(depths, len(cfg.steps)))), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
