import numpy as np
import pandas as pd

from rul.data import load_split
from rul.features import RollingFeatures, add_rul, split_units
from rul.metrics import nasa_score


def test_rul_label_capped(raw_dir):
    df = load_split(raw_dir, "FD001", "train")
    y = add_rul(df, cap=30)
    first = df[df.unit == "FD001/train/1"]
    assert y[first.index[-1]] == 0 and y.max() == 30


def test_split_is_by_engine(raw_dir):
    df = load_split(raw_dir, "FD001", "train")
    tr, va = split_units(df, 0.25, seed=0)
    assert set(tr.unit).isdisjoint(va.unit) and len(tr) + len(va) == len(df)


def test_constant_sensor_dropped_using_train_only(raw_dir):
    df = load_split(raw_dir, "FD001", "train")
    f = RollingFeatures(5).fit(df)
    assert "s_1" not in f.sensors_ and "setting_3" not in f.settings_
    other = df.copy()
    other["s_1"] += np.arange(len(df))  # varies at serving time: still dropped, decision came from fit
    assert "s_1" not in f.transform(other).columns


def test_no_feature_leakage(raw_dir):
    """Features at cycle t must not change when the engine's future cycles are removed."""
    df = load_split(raw_dir, "FD001", "train")
    f = RollingFeatures(5).fit(df)
    full = f.transform(df)
    for cut in (1, 3, 20):
        past = df.groupby("unit", sort=False).head(cut)
        pd.testing.assert_frame_equal(f.transform(past), full.loc[past.index].reset_index(drop=True))


def test_slope_matches_polyfit(raw_dir):
    df = load_split(raw_dir, "FD001", "train")
    f = RollingFeatures(5).fit(df)
    out = f.transform(df)
    rows = df.iloc[10:15]
    assert np.isclose(out.loc[14, "s_2_slope"], np.polyfit(rows.cycle, rows.s_2, 1)[0])


def test_nasa_score_penalises_late_more():
    assert nasa_score([50], [60]) > nasa_score([50], [40]) > 0
    assert np.isclose(nasa_score([50], [60]), np.e - 1)
