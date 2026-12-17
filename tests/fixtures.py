"""Tiny synthetic C-MAPSS-format data so tests never need the real files."""
import numpy as np

from rul.data import SENSORS


def make_engine_rows(engine_id: int, n_cycles: int, rng, op_shift: float = 0.0) -> list[list]:
    rows = []
    for c in range(1, n_cycles + 1):
        wear = c / n_cycles  # sensors drift as the engine wears out
        settings = [rng.normal(0, 0.002) + op_shift, rng.normal(0, 0.0003) + 0.5 * bool(op_shift), 100.0]
        sensors = [500 + 10 * i + (5 * wear if i % 3 else 0) + rng.normal(0, 0.3) for i in range(len(SENSORS))]
        sensors[0] = 518.67  # constant sensor, like s_1 in FD001
        rows.append([engine_id, c, *settings, *sensors])
    return rows


def write_fake_raw(raw_dir, subset="FD001", n_train=8, n_test=4, seed=0, op_shift=0.0):
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    lines = lambda rows: "\n".join(" ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) for r in rows)
    train = [r for e in range(1, n_train + 1) for r in make_engine_rows(e, int(rng.integers(60, 120)), rng, op_shift)]
    (raw_dir / f"train_{subset}.txt").write_text(lines(train) + "\n")
    test, ruls = [], []
    for e in range(1, n_test + 1):
        full = int(rng.integers(60, 120))
        cut = int(rng.integers(30, full))
        test += make_engine_rows(e, full, rng, op_shift)[:cut]
        ruls.append(full - cut)
    (raw_dir / f"test_{subset}.txt").write_text(lines(test) + "\n")
    (raw_dir / f"RUL_{subset}.txt").write_text("\n".join(map(str, ruls)) + "\n")
    return raw_dir
