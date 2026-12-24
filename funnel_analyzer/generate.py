"""Seeded synthetic clickstream generator for the fictional brand "Tidewater Meal Kits".

The generator simulates visits that walk (or fail to walk) the purchase funnel and
injects *known* effects, so the analyzer can be checked against ground truth:

1. Mobile checkout bug: P(payment | checkout_start) is much lower on mobile.
2. Paid-social traffic adds to cart less often after viewing a product.
3. Returning visitors move from landing to product view more often.
4. Country has NO effect (a null control: the analyzer should not flag it).

Visits are separated by gaps of hours/days. A small share of visits contain a
long pause (> 30 minutes) mid-visit, which the 30-minute sessionisation rule is
expected to split into two sessions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd

DEVICES = ["desktop", "mobile", "tablet"]
DEVICE_P = [0.42, 0.48, 0.10]
SOURCES = ["organic", "paid_search", "paid_social", "email", "direct"]
SOURCE_P = [0.30, 0.22, 0.22, 0.11, 0.15]
COUNTRIES = ["US", "CA", "GB", "AU"]
COUNTRY_P = [0.55, 0.15, 0.18, 0.12]
DISTRACTORS = ["search", "help_page", "account_page", "promo_page"]


@dataclass
class Effects:
    p_view_new: float = 0.55
    p_view_returning: float = 0.75
    p_cart: float = 0.40
    p_cart_paid_social: float = 0.22
    p_checkout: float = 0.62
    p_payment: float = 0.82
    p_payment_mobile: float = 0.38
    p_confirm: float = 0.93


@dataclass
class GroundTruth:
    seed: int
    n_users: int
    n_visits: int = 0
    n_long_pauses: int = 0
    n_events: int = 0
    effects: dict = field(default_factory=dict)


def _gap(rng: np.random.Generator, lo: float = 8, hi: float = 240) -> float:
    """Seconds between two in-visit events (log-uniform, well below 30 minutes)."""
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _simulate_visit(rng: np.random.Generator, ctx: dict, eff: Effects) -> tuple[list[str], list[str]]:
    """Return (event names, 'next action after drop' style distractors are inline)."""
    ev = ["landing"]
    returning = ctx["visitor_type"] == "returning"
    if rng.random() < 0.25:
        ev.append("search")
    p_view = eff.p_view_returning if returning else eff.p_view_new
    if rng.random() >= p_view:
        if rng.random() < 0.4:
            ev.append(rng.choice(["promo_page", "help_page"]))
        return ev, []
    ev.append("product_view")
    n_extra_views = rng.poisson(0.8)
    for _ in range(n_extra_views):
        if rng.random() < 0.3:
            ev.append("search")
        ev.append("product_view")
    p_cart = eff.p_cart_paid_social if ctx["traffic_source"] == "paid_social" else eff.p_cart
    p_cart = min(0.95, p_cart + 0.03 * min(n_extra_views, 3))
    if rng.random() >= p_cart:
        if rng.random() < 0.35:
            ev.append(rng.choice(["search", "promo_page"]))
        return ev, []
    ev.append("add_to_cart")
    if rng.random() < 0.15:  # loop: back to browsing then add again
        ev += ["product_view", "add_to_cart"]
    if rng.random() >= eff.p_checkout:
        if rng.random() < 0.4:
            ev.append(rng.choice(["promo_page", "account_page"]))
        return ev, []
    ev.append("checkout_start")
    p_pay = eff.p_payment_mobile if ctx["device"] == "mobile" else eff.p_payment
    if rng.random() >= p_pay:
        # dropped at checkout: mobile users hit the bug and look for help
        if ctx["device"] == "mobile" and rng.random() < 0.6:
            ev.append("help_page")
        elif rng.random() < 0.3:
            ev.append("account_page")
        return ev, []
    ev.append("payment")
    if rng.random() >= eff.p_confirm:
        return ev, []
    ev.append("order_confirmed")
    return ev, []


def generate_events(n_users: int = 4200, seed: int = 20261223, effects: Effects | None = None,
                    long_pause_rate: float = 0.03) -> tuple[pd.DataFrame, GroundTruth]:
    """Generate a raw event log (one row per event) and the ground truth used to build it."""
    eff = effects or Effects()
    rng = np.random.default_rng(seed)
    truth = GroundTruth(seed=seed, n_users=n_users, effects=asdict(eff))
    start = pd.Timestamp("2026-11-01 00:00:00")
    rows = []
    for u in range(n_users):
        user_id = f"u{u:05d}"
        country = rng.choice(COUNTRIES, p=COUNTRY_P)
        n_visits = 1 + rng.poisson(0.45)
        t = rng.uniform(0, 28 * 86400)
        for v in range(n_visits):
            ctx = {
                "device": rng.choice(DEVICES, p=DEVICE_P),
                "traffic_source": rng.choice(SOURCES, p=SOURCE_P),
                "country": country,
                "visitor_type": "new" if v == 0 else "returning",
            }
            names, _ = _simulate_visit(rng, ctx, eff)
            truth.n_visits += 1
            pause_at = None
            if len(names) >= 3 and rng.random() < long_pause_rate:
                pause_at = int(rng.integers(1, len(names) - 1))
                truth.n_long_pauses += 1
            for i, name in enumerate(names):
                if i > 0:
                    t += _gap(rng)
                    if pause_at is not None and i == pause_at:
                        t += rng.uniform(35 * 60, 90 * 60)
                rows.append((user_id, start + pd.Timedelta(seconds=round(t, 3)), name,
                             ctx["device"], ctx["traffic_source"], country))
            t += rng.uniform(3 * 3600, 6 * 86400)  # next visit much later
    df = pd.DataFrame(rows, columns=["user_id", "timestamp", "event_name", "device", "traffic_source", "country"])
    # shuffle rows so ingestion has to sort (real logs arrive out of order)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "event_id", [f"e{i:06d}" for i in range(len(df))])
    truth.n_events = len(df)
    return df, truth


def write_dataset(out_dir: str | Path, n_users: int = 4200, seed: int = 20261223) -> tuple[Path, GroundTruth]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, truth = generate_events(n_users=n_users, seed=seed)
    path = out_dir / "events.csv.gz"
    df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    (out_dir / "ground_truth.json").write_text(json.dumps(asdict(truth), indent=2))
    return path, truth
