"""Training smoke test: the whole Prefect flow on tiny synthetic data, with a throwaway MLflow store."""
import copy

import pytest
from prefect.testing.utilities import prefect_test_harness

from rul import registry
from rul.config import load_config
from rul.data import load_split
from rul.features import split_units
from rul.pipeline import training_flow


def test_should_promote_needs_margin():
    assert registry.should_promote(10.0, None, 0.02)  # no champion yet
    assert registry.should_promote(9.7, 10.0, 0.02)
    assert not registry.should_promote(9.9, 10.0, 0.02)  # better, but not by 2%


def test_holdout_engines_stable_when_data_grows(raw_dir):
    df = load_split(raw_dir, "FD001", "train")
    small = df[df.engine_id <= 4]
    assert set(split_units(small, 0.5, 1)[1].unit) == set(split_units(df, 0.5, 1)[1].unit) & set(small.unit)


@pytest.fixture(scope="module")
def harness():
    with prefect_test_harness():
        yield


@pytest.fixture
def cfg(raw_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    c = copy.deepcopy(load_config())
    c["data"]["raw_dir"] = str(raw_dir)  # absolute, so ROOT / raw_dir resolves to it
    c["split"]["val_fraction"] = 0.3
    c["models"] = {"linear": {}, "xgboost": {"n_estimators": 20, "max_depth": 2}}
    return c


def test_flow_registers_then_keeps_champion(harness, cfg):
    first = training_flow(cfg)
    assert first["promoted"] and first["champion_version"] is None
    name = cfg["registry"]["model_name"]
    assert str(registry.version_by_alias(name, "champion").version) == first["version"]
    # Same data and code: the new model is not 2% better, so the champion must stay.
    second = training_flow(cfg)
    assert not second["promoted"]
    assert second["champion_rmse"] == pytest.approx(first["val_rmse"])
    assert str(registry.version_by_alias(name, "champion").version) == first["version"]
    assert str(registry.version_by_alias(name, "challenger").version) == second["version"]
    assert registry.load_alias(name, "champion").predict(load_split(cfg["data"]["raw_dir"], "FD001", "test")).size


def make_live_batch(raw_dir, cfg, monkeypatch, tmp_path, finished: int):
    """Write a fake FD002 replay into a temporary store: every engine's cycles, but only some have failed."""
    import pandas as pd
    from fixtures import write_fake_raw

    from rul import store

    write_fake_raw(raw_dir, subset="FD002", n_train=10, seed=1, op_shift=20.0)
    cfg["monitoring"]["store"] = str(tmp_path / "store.db")
    monkeypatch.setattr(store, "load_config", lambda: cfg)
    df = load_split(raw_dir, "FD002", "train")
    store.append("predictions", df.drop(columns="engine_id").assign(batch="live", rul=50.0))
    done = df.groupby("unit", sort=False)["cycle"].max().head(finished)
    store.append("failures", pd.DataFrame({"batch": "live", "unit": done.index, "last_cycle": done.values}))
    return df, done


def test_live_rows_only_from_finished_engines(raw_dir, cfg, monkeypatch, tmp_path):
    from rul import store

    df, done = make_live_batch(raw_dir, cfg, monkeypatch, tmp_path, finished=6)
    rows = store.finished_engine_rows("live")
    assert set(rows.unit) == set(done.index)
    expected = df[df.unit.isin(done.index)].reset_index(drop=True)
    assert rows.sort_values(["unit", "cycle"]).reset_index(drop=True).equals(
        expected.sort_values(["unit", "cycle"]).reset_index(drop=True)[rows.columns])


def test_retrain_waits_for_approval_then_rollback(harness, raw_dir, cfg, monkeypatch, tmp_path):
    name = cfg["registry"]["model_name"]
    alias = lambda a: str(registry.version_by_alias(name, a).version)
    v1 = training_flow(cfg)["version"]
    make_live_batch(raw_dir, cfg, monkeypatch, tmp_path, finished=8)

    cfg["registry"]["promotion_margin"] = -10.0  # make any challenger eligible, to test the approval gate
    r = training_flow(cfg, live_batches=["live"])
    assert r["eligible"] and not r["promoted"] and alias("champion") == v1
    assert {"FD001", "FD002"} <= set(r["scores"]) and {"FD001", "FD002"} <= set(r["champion_scores"])

    registry.approve(name)
    assert alias("champion") == r["version"] and alias("previous") == v1
    registry.rollback(name)
    assert alias("champion") == v1 and alias("previous") == r["version"]
    registry.rollback(name)  # rolling back twice undoes the rollback
    assert alias("champion") == r["version"]

    cfg["registry"]["promotion_margin"] = 0.99  # now nothing can be eligible
    assert not training_flow(cfg, live_batches=["live"])["eligible"]
    with pytest.raises(SystemExit, match="did not beat"):
        registry.approve(name)
