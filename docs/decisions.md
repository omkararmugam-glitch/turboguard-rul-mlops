# Design decisions

Each entry says what was chosen and why, in plain language.

## Phase 1: Setup and data

**One config file (`config.yaml`).** Every setting someone might want to change (paths, the RUL cap,
thresholds) is in one place, so nothing important is hidden in the code.

**An engine is identified by subset + split + id (for example `FD001/train/3`).** Engine ids restart at 1
in every file, so "engine 3" in `train_FD001` and "engine 3" in `test_FD001` are different engines. One
string key used everywhere means a groupby can never mix two engines by accident.

**Pandera schema checks at load time.** Bad data should fail loudly before it reaches a model. The schema
checks the exact column set (no extras), types, missing values, value ranges, and that cycles strictly
increase within each engine. The ranges are deliberately wide. They must accept all four subsets (FD002
and FD004 fly at many altitudes, so `setting_1` goes up to about 42), and they are there to catch broken
files, not to detect drift. Drift detection is Evidently's job (Phase 7).

**DVC for the raw data.** The data files should not live in git and should not change silently. DVC keeps
a small hash file in git, so every model can record exactly which data it was trained on. Storage is a
local folder, because the project must not need a paid cloud service.

**Tests use a tiny synthetic dataset, not the real files.** The synthetic data (`tests/fixtures.py`) has the
same text format and is generated in milliseconds, so tests run in CI without downloading NASA data.

**Column types are set when reading, not guessed.** In the real files, sensors `s_17` and `s_18` are written
as whole numbers (`392`), so pandas guessed they were integers and the schema rejected them. They are
measurements, so the loader casts every setting and sensor to float and keeps id and cycle as integers.
The schema still checks types after that, so a file with text in a number column still fails.

**Result on the real data:** all 8 train/test files of FD001 to FD004 pass the schema, and each test file has
exactly as many engines as its RUL file (100, 259, 100, 248).
