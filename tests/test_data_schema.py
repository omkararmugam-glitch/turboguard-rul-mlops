import pandera.errors
import pytest

from rul.data import load_split, load_test_rul


def test_loads_and_keys_units(raw_dir):
    df = load_split(raw_dir, "FD001", "train")
    assert df["unit"].iloc[0] == "FD001/train/1"
    assert df["unit"].nunique() == 8
    assert len(load_test_rul(raw_dir, "FD001")) == 4


def _corrupt(raw_dir, fn):
    p = raw_dir / "train_FD001.txt"
    lines = p.read_text().splitlines()
    p.write_text("\n".join(fn(lines)) + "\n")


def test_rejects_decreasing_cycles(raw_dir):
    _corrupt(raw_dir, lambda ls: [ls[1], ls[0], *ls[2:]])
    with pytest.raises(pandera.errors.SchemaErrors, match="strictly increase"):
        load_split(raw_dir, "FD001", "train")


def test_rejects_out_of_range_sensor(raw_dir):
    _corrupt(raw_dir, lambda ls: [ls[0].rsplit(" ", 1)[0] + " -5.0", *ls[1:]])
    with pytest.raises(pandera.errors.SchemaErrors):
        load_split(raw_dir, "FD001", "train")


def test_rejects_missing_value(raw_dir):
    _corrupt(raw_dir, lambda ls: [ls[0].rsplit(" ", 1)[0] + " NaN", *ls[1:]])
    with pytest.raises(pandera.errors.SchemaErrors):
        load_split(raw_dir, "FD001", "train")


def test_rejects_wrong_column_count(raw_dir):
    _corrupt(raw_dir, lambda ls: [line.rsplit(" ", 1)[0] for line in ls])
    with pytest.raises(ValueError, match="expected 26 columns"):
        load_split(raw_dir, "FD001", "train")
