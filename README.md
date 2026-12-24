# Conversion Funnel & Drop-off Analyzer

Product-analytics toolkit that turns raw clickstream events into a session-level purchase funnel,
tells you **where** users drop off, **which segments** drop off significantly more, **where they go
next**, and **which session features** are associated with dropping. Python (pandas, SciPy,
scikit-learn), with a CLI, a FastAPI endpoint, a portable SQL version of the funnel query and a
self-contained HTML report.

> Client and data are fictional. "Tidewater Meal Kits" is an invented D2C meal-kit subscription
> brand, and every event in `data/` is synthetic, produced by a seeded generator.

## Client problem

Tidewater Meal Kits exports raw event logs (`user_id, timestamp, event_name, device,
traffic_source, country`) but has no reliable answer to:

* How many visits get from **landing -> product view -> add to cart -> checkout start -> payment ->
  order confirmed**, and how certain are those rates?
* Is a drop at one step specific to a device, a traffic source, new vs returning visitors or a country,
  or is it just noise?
* How long does it take to convert, what paths do people take, and what do they do right after they drop?
* Can the funnel be reproduced in SQL in the data warehouse, with the same numbers?

## Solution

| Need | What the analyzer does |
|---|---|
| Sessions | Sorts events, drops duplicate `event_id`s, starts a new session after **30 min of inactivity** (configurable) and tags each user's first session `new`, later ones `returning`. |
| Funnel | **Loose** mode: steps in order, other events allowed in between. **Strict** mode: after collapsing consecutive repeats, each step must be immediately followed by the next one. Both use a **conversion window** measured from the first step. Every occurrence of the first step is tried as an anchor and the deepest result is kept. |
| Uncertainty | Step and overall conversion with **Wilson score intervals**. |
| Segments | Device, traffic source, visitor type, country: chi-square omnibus test per dimension and step, plus pairwise **two-proportion z-tests**, with **Holm** correction (Bonferroni, Benjamini-Hochberg or none are configurable). |
| Timing | Time-to-convert distribution (median, p25/p75/p90), per-step durations and medians by device. |
| Paths | Top collapsed paths with their conversion rates, the share of sessions that loop back to an earlier step, and the first event after each drop (or exit). |
| Drivers | Logistic regression (IRLS, numpy) for drop-off between two configurable steps. It reports odds ratios with 95% Wald CIs and p-values, plus a 5-fold cross-validated ROC AUC. |
| Insights | Rule-based, deterministic sentences, so the same input always gives the same text. No LLM is involved. |
| Delivery | HTML report with embedded PNGs, CSV/JSON tables, CLI, FastAPI `/analyze`, plus SQLite SQL for both modes. |

All parameters (steps, labels, timeout, window, mode, alpha, correction method, segments, driver model)
live in `config/funnel.json`.

## Architecture

```
 events.csv(.gz) / JSON (API)
          |
          v
  ingest.clean_events ──> ingest.sessionise (30-min rule) ──> ingest.session_table
          |                                                     (device, source, country,
          |                                                      visitor_type, counts)
          v
  funnel.session_funnel (loose | strict, window)  <══ cross-checked ══>  sql_funnel (SQLite)
          |
          +──> funnel.funnel_summary (Wilson CIs)
          +──> segments.segment_breakdown + segment_tests (chi2, z-test, Holm/BH)
          +──> timing (time to convert)
          +──> paths (top paths, loops, next-after-drop)
          +──> drivers.driver_model (logit, odds ratios, CV AUC)
          v
  insights.generate_insights ──> pipeline.write_outputs ──> report.html, PNGs, CSV, JSON
          ^                                   ^
        cli.py (generate | analyze | sql)   api.py (FastAPI: GET /health, POST /analyze)
```

```
funnel-conversion-analyzer/
├── config/funnel.json          funnel definition and analysis settings
├── data/events.csv.gz          49,324 synthetic events (seed 20261223)
├── data/ground_truth.json      generator settings and injected effects
├── funnel_analyzer/            library (ingest, funnel, stats, segments, timing, paths,
│                               drivers, sql_funnel, insights, plots, report, pipeline, cli, api)
├── outputs/                    demo report, PNG charts, CSV/JSON tables (produced by the CLI)
└── tests/                      pytest suite
```

## How to run

```bash
python3 -m pip install -r requirements.txt     # numpy, pandas, scipy, scikit-learn, matplotlib, fastapi, httpx, pydantic, pytest

python3 -m funnel_analyzer generate             # (re)writes data/events.csv.gz deterministically
python3 -m funnel_analyzer analyze              # full analysis -> outputs/report.html + PNG/CSV/JSON
python3 -m funnel_analyzer analyze --mode strict --window 20 --out outputs_strict
python3 -m funnel_analyzer sql                  # same funnel counts from the SQLite query
python3 -m pytest -q                            # test suite

uvicorn funnel_analyzer.api:app --port 8000     # optional API
# POST /analyze {"events":[{"user_id":"u1","timestamp":"2026-12-01 10:00:00","event_name":"landing"}, ...],
#                "mode":"strict", "conversion_window_minutes":30, "include_drivers":false}
```

Your own data only needs the `user_id`, `timestamp` and `event_name` columns. `device`,
`traffic_source` and `country` are optional segment columns.

## Demo results (measured on the bundled synthetic data)

The data has 49,324 events, 9,800 users and 14,423 sessions. The generator produced 14,179 visits and
injected 244 long pauses of more than 30 minutes. Sessionisation split each paused visit in two, which
gives exactly 14,179 + 244 = 14,423 sessions (a test checks this). Settings: loose mode, 60-minute
window, Holm correction, alpha = 0.05. One full `analyze` run took about 12 s on the build machine.

| Step | Sessions | Step conversion | Overall (95% Wilson CI) |
|---|---:|---:|---:|
| Landing | 14,179 | - | 100% |
| Product view | 8,468 | 59.7% | 59.7% |
| Add to cart | 3,217 | 38.0% | 22.7% |
| Checkout start | 2,000 | 62.2% | 14.1% |
| Payment | 1,190 | 59.5% | 8.4% |
| Order confirmed | 1,114 | 93.6% | **7.86% (7.43%-8.31%)** |

In strict mode the same data gives 547 orders (3.86%), because interruptions such as `search`
between steps break a strict sequence.

The analyzer recovered the effects that were planted in the data:

| Injected effect (ground truth) | What the analyzer reported |
|---|---|
| Mobile checkout bug: P(payment given checkout start) set to 0.38 on mobile vs 0.82 elsewhere | Checkout start -> payment: mobile **36.4%** vs desktop 79.7% and tablet 79.5%; Holm-adjusted p = 1e-74. Device was not flagged on any other single step. The driver model's top feature is `device=mobile`, with an odds ratio of dropping of **6.08 (95% CI 4.94-7.48)** and CV AUC 0.71. 43% of checkout drop-offs go to `help_page` next. |
| Paid social adds to cart less often (0.22 vs 0.40) | Product view -> add to cart: paid_social 22.5% vs direct 44.3%, adjusted p = 1.1e-35 |
| Returning visitors view products more often (0.75 vs 0.55) | Landing -> product view: returning 72.9% vs new 53.8%, adjusted p = 1.2e-99 |
| Country has **no** effect (null control) | No country difference is significant after correction, on any step. |

Other measured numbers: median time to convert is 7.0 min (p90 11.9 min), 3.2% of sessions loop back
to an earlier funnel step, and 14 of 120 pairwise segment tests are significant after Holm correction.

Charts in `outputs/`: `funnel.png`, `segment_device.png`, `segment_traffic_source.png`,
`time_to_convert.png`, `dropoff_next_event.png` and `driver_odds_ratios.png`. The full report is
`outputs/report.html`.

**Caveats.** In the driver model, `traffic_source=paid_search` also comes out at p = 0.006
(OR 0.69). No such effect was injected, and the driver model's p-values are not corrected for
multiple testing, so this looks like a chance finding. The model shows associations, not causes. On
real data its odds ratios point to where to look; they do not prove what caused the drop.

## What is tested / not tested

**Tested** (`python3 -m pytest -q`, 110 tests):
* Wilson intervals against known values, the z-test against chi-square (z² = χ²), chi-square against
  SciPy, and Holm, Bonferroni and BH against worked examples.
* Sessionisation edge cases: exactly 30 min vs 31 min, inactivity measured from the last event,
  unsorted input, duplicates, bad timestamps, and agreement with the generator's ground truth.
* Funnel semantics: loose vs strict, repeats, out-of-order steps, an inclusive window boundary,
  re-anchoring, equal timestamps, and the property loose ≥ strict.
* **SQL equals pandas.** Per-session depth matches for every session in both modes with 5- and
  60-minute windows, the CLI's SQL counts equal the report's counts, and hand-made edge cases also match.
* Recovery of every injected effect, no false flag on the country null control, and a regenerated
  dataset *without* the bug shows no significant mobile gap.
* The IRLS logistic fit agrees with unpenalised scikit-learn and recovers known coefficients.
* Insight determinism, the FastAPI endpoints (health, analyze, strict mode, custom steps, 422 on bad
  input, results equal to the library), the CLI commands, and the HTML/PNG/CSV/JSON outputs.

**Not tested or out of scope:**
* Real client data. All results above come from synthetic data with known effects.
* Very large logs. Per-session funnel matching is a Python loop that took a few seconds here; tens of
  millions of events would need the SQL version in a warehouse, or vectorisation.
* The SQL has only been run on SQLite 3.45 (window functions, recursive CTE). Other dialects
  (BigQuery, Snowflake, Postgres) were not run.
* Visual quality of the charts is checked by eye only. Tests check that the files exist and are
  valid PNGs.
* The API was smoke-tested once by hand under uvicorn (`/health`, `/analyze`). The automated tests use
  FastAPI's TestClient, and there is no load or auth testing.
* Time zones: timestamps are treated as naive local time.
