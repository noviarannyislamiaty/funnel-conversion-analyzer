import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from funnel_analyzer.api import app
from funnel_analyzer.cli import main
from funnel_analyzer.pipeline import result_to_json, write_outputs
from tests.conftest import make_events

client = TestClient(app)


def _payload(events_df):
    d = events_df.copy()
    d["timestamp"] = d["timestamp"].astype(str)
    return d.to_dict(orient="records")


@pytest.fixture(scope="module")
def sample_events(events):
    users = events["user_id"].drop_duplicates().head(400)
    return events[events["user_id"].isin(users)]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_analyze_endpoint(sample_events):
    r = client.post("/analyze", json={"events": _payload(sample_events)})
    assert r.status_code == 200
    body = r.json()
    assert body["n_users"] == 400 and len(body["summary"]) == 6 and body["insights"]


def test_analyze_endpoint_matches_library(sample_events, cfg):
    from funnel_analyzer.pipeline import run_analysis
    lib = run_analysis(sample_events, cfg, with_paths=False, with_drivers=False)["summary"]["sessions"].tolist()
    r = client.post("/analyze", json={"events": _payload(sample_events), "include_paths": False})
    assert [row["sessions"] for row in r.json()["summary"]] == lib


def test_analyze_strict_mode_and_window(sample_events):
    loose = client.post("/analyze", json={"events": _payload(sample_events)}).json()
    strict = client.post("/analyze", json={"events": _payload(sample_events), "mode": "strict",
                                           "conversion_window_minutes": 10}).json()
    assert strict["summary"][-1]["sessions"] <= loose["summary"][-1]["sessions"]
    assert strict["other_mode"] == "loose"


def test_analyze_custom_steps():
    df = make_events([(0, "landing"), (1, "product_view"), (2, "add_to_cart")])
    r = client.post("/analyze", json={"events": _payload(df), "steps": ["landing", "add_to_cart"]})
    assert r.status_code == 200
    assert [s["sessions"] for s in r.json()["summary"]] == [1, 1]


def test_analyze_with_drivers(sample_events):
    r = client.post("/analyze", json={"events": _payload(sample_events), "include_drivers": True})
    assert r.status_code == 200 and "drivers" in r.json()


def test_analyze_rejects_empty():
    assert client.post("/analyze", json={"events": []}).status_code == 422


def test_analyze_rejects_bad_window_and_steps():
    df = make_events([(0, "landing")])
    assert client.post("/analyze", json={"events": _payload(df), "conversion_window_minutes": -5}).status_code == 422
    assert client.post("/analyze", json={"events": _payload(df), "steps": ["landing"]}).status_code == 422


def test_result_json_serialisable(result):
    s = json.dumps(result_to_json(result))
    assert "sessions_events" not in json.loads(s)


def test_write_outputs(result, cfg, tmp_path):
    files = write_outputs(result, cfg, tmp_path)
    for k in ("funnel_png", "device_png", "ttc_png", "paths_png", "drivers_png", "report_html"):
        assert files[k].exists() and files[k].stat().st_size > 1000
    assert files["funnel_png"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    html = files["report_html"].read_text()
    assert "<img" in html and "Key insights" in html and "Drop-off drivers" in html
    s = pd.read_csv(tmp_path / "funnel_summary.csv")
    assert s["sessions"].tolist() == result["summary"]["sessions"].tolist()


def test_cli_sql_matches_analysis(capsys, root, result):
    main(["sql", "--events", str(root / "data" / "events.csv.gz")])
    counts = json.loads(capsys.readouterr().out)
    assert list(counts.values()) == result["summary"]["sessions"].tolist()


def test_cli_generate(tmp_path, capsys):
    assert main(["generate", "--out", str(tmp_path), "--users", "50"]) == 0
    assert (tmp_path / "events.csv.gz").exists() and (tmp_path / "ground_truth.json").exists()


def test_cli_analyze(tmp_path, root, capsys):
    df = pd.read_csv(root / "data" / "events.csv.gz")
    users = df["user_id"].drop_duplicates().head(1500)
    small = tmp_path / "small.csv"
    df[df["user_id"].isin(users)].to_csv(small, index=False)
    assert main(["analyze", "--events", str(small), "--out", str(tmp_path / "out"), "--mode", "strict"]) == 0
    assert (tmp_path / "out" / "report.html").exists()
    assert "report:" in capsys.readouterr().out
