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
