import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from rul import api
from rul.data import load_split
from rul.features import add_rul
from rul.train import make_pipeline, predict_rul


@pytest.fixture
def setup(raw_dir, monkeypatch):
    train = load_split(raw_dir, "FD001", "train")
    model = make_pipeline(LinearRegression(), 10).fit(train, add_rul(train, 125))
    monkeypatch.setattr(api.holder, "get", lambda: (model, "7"))
    return TestClient(api.app), model, load_split(raw_dir, "FD001", "test")


def body(rows):
    cols = ["cycle", *[c for c in rows.columns if c.startswith(("setting_", "s_"))]]
    return {"unit": rows.unit.iloc[0], "cycles": rows[cols].to_dict("records")}


def test_predict_matches_training_code(setup):
    client, model, test = setup
    eng = test[test.unit == "FD001/test/1"]
    r = client.post("/predict", json=body(eng.tail(30)))
    assert r.status_code == 200, r.text
    out = r.json()
    expected = predict_rul(model, eng, 125)[-1]  # full history through the training code path
    assert out["rul"] == pytest.approx(expected, abs=0.01)
    assert out["model_version"] == "7" and out["cycle"] == eng.cycle.iloc[-1] and not out["short_history"]
    assert out["risk_level"] in {"low", "medium", "high"}


def test_short_history_is_flagged(setup):
    client, _, test = setup
    r = client.post("/predict", json=body(test[test.unit == "FD001/test/2"].head(3)))
    assert r.status_code == 200 and r.json()["short_history"] and r.json()["history_cycles"] == 3


@pytest.mark.parametrize("breaks", ["missing_sensor", "nan", "decreasing", "empty", "string"])
def test_bad_input_rejected(setup, breaks):
    client, _, test = setup
    b = body(test[test.unit == "FD001/test/1"].head(5))
    if breaks == "missing_sensor":
        del b["cycles"][0]["s_4"]
    elif breaks == "nan":
        b["cycles"][0]["s_4"] = float("nan")
    elif breaks == "decreasing":
        b["cycles"][1]["cycle"] = b["cycles"][0]["cycle"]
    elif breaks == "empty":
        b["cycles"] = []
    elif breaks == "string":
        b["cycles"][0]["s_4"] = "hot"
    r = client.post("/predict", content=__import__("json").dumps(b, allow_nan=True),
                    headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_risk_levels():
    assert [api.risk_level(x) for x in (10, 30, 31, 60, 61)] == ["high", "high", "medium", "medium", "low"]


def test_health_and_metrics(setup):
    client, _, test = setup
    assert client.get("/health").json()["model_version"] == "7"
    client.post("/predict", json=body(test[test.unit == "FD001/test/1"].tail(10)))
    m = client.get("/metrics").text
    assert 'rul_requests_total{endpoint="/predict",status="200"}' in m and "rul_predicted_cycles_bucket" in m


def test_no_champion_gives_503(monkeypatch):
    monkeypatch.setattr(api.registry, "version_by_alias", lambda *a: None)
    monkeypatch.setattr(api, "holder", api.ModelHolder())
    assert TestClient(api.app).get("/health").status_code == 503
