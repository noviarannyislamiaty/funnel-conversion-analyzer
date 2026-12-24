import json

import pytest
from pydantic import ValidationError

from funnel_analyzer.config import FunnelConfig, load_config
from funnel_analyzer.generate import Effects, generate_events


def test_default_config_loads(cfg):
    assert cfg.steps[0] == "landing" and cfg.steps[-1] == "order_confirmed"
    assert cfg.session_timeout_minutes == 30


def test_overrides(root):
    c = load_config(root / "config" / "funnel.json", mode="strict", conversion_window_minutes=15)
    assert c.mode == "strict" and c.conversion_window_minutes == 15
    # None overrides are ignored
    assert load_config(root / "config" / "funnel.json", mode=None).mode == "loose"


BAD_CONFIGS = [
    {"steps": ["only"]},
    {"steps": ["a", "a"]},
    {"steps": ["a", "b"], "mode": "fuzzy"},
    {"steps": ["a", "b"], "conversion_window_minutes": 0},
    {"steps": ["a", "b"], "alpha": 1.5},
    {"steps": ["a", "b"], "driver_model": {"from_step": "b", "to_step": "a"}},
    {"steps": ["a", "b"], "driver_model": {"from_step": "x", "to_step": "b"}},
    ]


def test_invalid_configs_rejected():
    for bad in BAD_CONFIGS:
        with pytest.raises(ValidationError):
            FunnelConfig(**bad)


def test_label_fallback():
    c = FunnelConfig(steps=["add_to_cart", "payment"], step_labels={"payment": "Pay"})
    assert c.label("payment") == "Pay" and c.label("add_to_cart") == "Add to cart"


def test_config_file_is_valid_json(root):
    json.loads((root / "config" / "funnel.json").read_text())


def test_generator_deterministic():
    a, _ = generate_events(n_users=200, seed=7)
    b, _ = generate_events(n_users=200, seed=7)
    assert a.equals(b)
    c, _ = generate_events(n_users=200, seed=8)
    assert not a.equals(c)


def test_generator_schema_and_truth():
    df, truth = generate_events(n_users=300, seed=1)
    assert {"event_id", "user_id", "timestamp", "event_name", "device", "traffic_source", "country"} <= set(df.columns)
    assert truth.n_events == len(df) and df["event_id"].is_unique


def test_generator_without_bug_has_no_mobile_gap():
    from funnel_analyzer.config import load_config as lc
    from funnel_analyzer.pipeline import run_analysis
    eff = Effects(p_payment_mobile=Effects().p_payment)
    df, _ = generate_events(n_users=3000, seed=11, effects=eff)
    res = run_analysis(df, lc(), with_paths=False, with_drivers=False)
    omni = res["omnibus_tests"]
    row = omni[(omni["dimension"] == "device") & (omni["transition"] == "checkout_start -> payment")].iloc[0]
    assert not row["significant"]


def test_committed_data_is_regenerable(root, tmp_path):
    import pandas as pd
    from funnel_analyzer.generate import write_dataset
    path, _ = write_dataset(tmp_path, n_users=9800, seed=20261223)
    assert pd.read_csv(path).equals(pd.read_csv(root / "data" / "events.csv.gz"))
