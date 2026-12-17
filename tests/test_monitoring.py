import numpy as np
import pandas as pd

from rul.data import SENSORS, SETTINGS
from rul.monitor import drift, live_accuracy


def test_live_accuracy_only_for_finished_engines():
    preds = pd.DataFrame({"unit": ["a", "a", "b"], "cycle": [1, 2, 1], "rul": [1.0, 0.0, 50.0]})
    failures = pd.DataFrame({"unit": ["a"], "last_cycle": [2]})
    acc = live_accuracy(preds, failures, cap=125)
    assert acc["n"] == 2 and acc["rmse"] == 0 and acc["finished_engines"] == 1 and acc["unfinished_engines"] == 1
    assert live_accuracy(preds, failures.iloc[:0], 125) is None


def test_drift_detects_shifted_inputs_and_predictions():
    rng = np.random.default_rng(0)
    cols = [*SETTINGS, *SENSORS]
    ref = pd.DataFrame(rng.normal(0, 1, (400, len(cols))), columns=cols).assign(rul=rng.normal(80, 10, 400))
    same = pd.DataFrame(rng.normal(0, 1, (400, len(cols))), columns=cols).assign(rul=rng.normal(80, 10, 400))
    shifted = same.copy()
    shifted[SENSORS[:12]] += 3
    shifted["rul"] -= 40
    calm, _ = drift(ref, same)
    moved, _ = drift(ref, shifted)
    assert calm["input_drift_share"] < 0.2 and not calm["prediction_drift"]
    assert moved["input_drift_share"] >= 0.5 and moved["prediction_drift"]
    assert set(SENSORS[:12]) <= set(moved["drifted_inputs"])
