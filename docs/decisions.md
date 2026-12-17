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

## Phase 2: Features and baseline

**RUL label capped at 125 (`features.rul_cap`).** Early in an engine's life nothing in the sensors shows wear,
so the model cannot tell "300 cycles left" from "200 cycles left". Capping the label at 125 says "healthy" for
all of that period and lets the model spend its effort on the degrading part. Predictions are also clipped to
the range 0 to 125.

**Constant sensors are decided by `fit()` on training rows only.** A sensor with a single value in the training
data carries no information. The decision is stored in the fitted model, so serving drops exactly the same
columns even if those sensors start moving later (that movement is drift, and Evidently reports it).
On FD001 this drops `s_1, s_5, s_10, s_16, s_18, s_19` and `setting_3`.

**Rolling mean, standard deviation and slope over the last 10 cycles (`features.window`), per engine.** One
reading is noisy; the trend over recent cycles shows wear. Each row uses only its own cycle and earlier ones
from the same engine. A test (`test_no_feature_leakage`) cuts off each engine's future cycles and checks that
the features of the remaining rows do not change. With fewer than 10 cycles of history, the window uses what
exists; slope is 0 when there is one cycle.

**The feature step is a scikit-learn transformer inside the model pipeline** (features, then scaler, then model).
The fitted pipeline is one object: it holds the kept-sensor list and the scaler fitted on training engines, and
the API calls the same `transform` code as training. Nothing can be fitted on validation or test data by
mistake.

**Split by engine (`GroupShuffleSplit`), 80 / 20.** Rows of one engine are strongly correlated. Splitting by row
would put cycle 50 of an engine in training and cycle 51 in validation, which makes validation look much better
than real use.

**Validation is scored on every cycle of the validation engines; the official test set is scored once per engine.**
The test set has one cut point per engine (100 points), which is how NASA defines it. Scoring validation on all
cycles of 20 engines gives about 4,000 points instead of 20, so comparing models is less noisy. Because the NASA
score is a sum, it grows with the number of points: compare it only between models scored on the same engines.

**Library versions were adjusted for this laptop.** scikit-learn 1.10.0 is blocked by Windows Smart App Control
(a compiled file has no reputation yet), so it is pinned to 1.8.0, which loads. Evidently 0.7.23 does not import
with pandas 3, so pandas is pinned to 2.3.3.

## Phase 3: Experiments and model selection

**MLflow runs as a small server (SQLite database + local artifact folder).** Every run records its parameters,
the DVC data version, the engine split, validation metrics and the fitted pipeline. Running it as a server
rather than writing files directly means the model paths it stores (`mlflow-artifacts:/...`) also work from inside
the Docker containers in Phase 5.

**Three candidates: linear regression (baseline), Random Forest, XGBoost.** Hyperparameters are fixed, sensible
values in `config.yaml`, not tuned. Tuning would add complexity, and with only 20 validation engines it would
risk fitting the validation set.

**Selection uses validation RMSE only; the official test set is used once, by the selected model.** If the test
set were used to choose, it would stop being an honest estimate of performance on new engines.

**Models are saved with skops, not pickle.** This is MLflow 3's default. Loading a pickle file can run any code
inside it; skops only rebuilds types on an allow-list. Our own feature class, the scikit-learn tree structure and
XGBoost's classes are listed in `TRUSTED_TYPES` because we create these files ourselves.

**Test RUL is compared uncapped.** Predictions are capped at 125, but the official true RUL values are used as
published. Some papers also cap the true values, which gives lower RMSE; we report the stricter number.

## Phase 4: Pipeline and registry

**One Prefect flow, six steps: ingest, validate, features, train, evaluate, register.** Run with
`python -m rul.pipeline`. Each step is a Prefect task, so the Prefect UI shows which step failed and how long each
took. Prefect starts a temporary local server for the run, so no extra service is needed. The "features" step makes
the labels and the engine split; the rolling features are fitted inside each model pipeline (Phase 2), so they
cannot be fitted on validation data.

**Held-out engines are chosen by a hash of the engine key, not a random shuffle.** An engine is held out if
`crc32(seed:unit)` falls in the bottom 20%. Unlike a shuffle, adding data never moves an existing engine to the
other side. This matters in Phase 8: when FD002 engines are added, the FD001 held-out engines stay the same, and
champion and challenger are always scored on the same engines. A test checks this. With this split FD001 holds out
22 of 100 engines and FD002 holds out 50 of 260.

**Registry aliases, not stages.** MLflow has deprecated stages ("Staging", "Production") in favour of aliases.
`champion` is the version the API serves; `challenger` is the newest candidate. The API loads
`models:/rul-model@champion`, so promoting is one alias change and needs no redeploy.

**Promotion needs a margin (`registry.promotion_margin`, default 2%).** Both models are scored on the same
held-out engines, and the challenger must have lower RMSE by at least 2%. Without a margin, random noise between
two equally good models would swap the champion back and forth. The first registered model becomes champion
because there is nothing to compare it with. The second real run showed this: an identical model was registered
as v2 but not promoted (val RMSE 17.16 vs 17.16).

## Phase 5: Serving

**The request carries the engine's recent cycles, not a single reading.** Features are rolling statistics, so
the API needs history. It accepts 1 to 500 cycles (`serving.max_cycles`) and predicts for the latest one.
Sending at least 10 cycles (the feature window) gives exactly the prediction the model makes on the full history:
this was checked against the running container (for example engine `FD001/test/34`: 5.64 from the API and 5.64 from
the full history). With fewer cycles the rolling statistics use what exists, the API still answers, and it sets
`short_history: true` so the client knows the answer is less reliable.

**Input validation with Pydantic.** Every setting and sensor is required and must be a finite number, cycles
must strictly increase, and the list cannot be empty or too long. Invalid requests get a 422 with the field
location and message. The default FastAPI error echoes the input back, and a NaN in it cannot be written as JSON,
which turned a 422 into a 500; a custom handler returns only location and message.

**Risk level from fixed RUL thresholds:** high at 30 cycles or fewer, medium at 60 or fewer, otherwise low
(`serving.risk_thresholds`). Simple to explain, and easy to change to match a maintenance planning horizon.

**The API loads `models:/rul-model@champion` and checks the alias every 30 seconds.** After a promotion or rollback
the API switches to the new version without a restart. Each response includes `model_version`, so every
prediction can be traced to a model. If no champion exists, `/predict` and `/health` return 503. Only the two
MLflow "not found" errors mean "no champion"; any other MLflow error (server down, request rejected) is raised.

**`/metrics` in Prometheus format:** request count by endpoint and status, latency, predicted RUL distribution and
predictions by risk level.

**One Docker image for both services.** Compose runs the MLflow server and the API from the same image. MLflow's
database and artifacts live on a named Docker volume, not in the project folder, so OneDrive never syncs a database
file while it is being written. The image is 2.7 GB because it installs the whole stack; a smaller serving-only
image would be the next step if size mattered. Containers run as a non-root user.

## Phase 6: CI/CD

**One GitHub Actions workflow, two jobs.** `test` runs lint (ruff), then the data schema tests, feature tests,
API tests and the training smoke test as separate steps, so a failure names the area that broke. `docker` builds
the image only after the tests pass. Nothing is pushed or deployed: there is no paid registry or cloud.

**CI never uses the NASA data.** All tests use the synthetic engines from `tests/fixtures.py`, which have the same
file format. The training smoke test runs the whole Prefect flow twice against a throwaway SQLite MLflow store and
checks that the first model becomes champion and an equal model does not replace it.

**The leakage test was checked by breaking the code on purpose.** Changing the rolling window to `center=True`
(which averages in future cycles) makes `test_no_feature_leakage` fail on `s_2_mean`; restoring the code makes it pass.

**Checked before committing:** the workflow passes `actionlint`, and the same lint and test steps pass on Linux
inside the project image (schema 5, features 6, API 10, smoke 3 tests). The workflow has not run on GitHub yet,
because this repository has no GitHub remote.

## Phase 7: Monitoring

**Simulated time.** C-MAPSS has no timestamps. `rul.replay` plays each engine forward one cycle at a time and sends
the API the last 30 cycles (`monitoring.history_cycles`) at each step. Several engines run in parallel threads, like a
small fleet. Every request and answer goes into a SQLite file (`monitoring/store.db`) under a batch name. Replay uses the
*train* files, because those run every engine until it fails, which is what makes live accuracy possible.

**Live accuracy only for finished engines.** When an engine sends its last cycle, it has failed and that cycle is
stored in a `failures` table. Only then is the true RUL of each earlier prediction known (last cycle minus current
cycle, capped at 125, the quantity the model is trained to predict). Engines still running are counted but not
scored.

**Reference batch = the 22 held-out FD001 engines replayed through the API.** The reference has to be data the model
did not train on, sent through the same API, so the only difference from a later batch is the data itself.

**Evidently `DataDriftPreset` over all 24 raw inputs plus the prediction.** Raw inputs rather than engineered
features, because a person can read "sensor s_1 moved" and act on it. For samples this large Evidently uses the
normalised Wasserstein distance (drift if 0.1 or more) instead of a p-value test, since with thousands of rows a
p-value test flags even tiny harmless shifts. Sensors that never change in FD001 give 0 against FD001 and a very large
distance against FD002; the "invalid value in divide" warnings come from Evidently's correlation charts for those
constant columns, not from the drift values. Each run writes an HTML report and a JSON summary to `reports/`.

**Result of the drift demo (real run).** FD001 against itself: drift share 0.0, no prediction drift, live RMSE 17.16
on 22 engines (4,747 predictions). FD002 (first 100 engines, 20,210 predictions) against the FD001 reference: all 24
inputs drift (share 1.0), the predictions drift (distance 0.599), and live RMSE rises to 35.38. FD002 runs in six
operating conditions while FD001 has one, so the sensor levels the model learned no longer mean the same wear.

**Prometheus and Grafana for the service itself:** request rate by status, p50/p95 latency, error ratio, predictions
by risk level, share of high-risk predictions, and predictions by model version (this panel shows when a promotion or
rollback takes effect). The dashboard and data source are provisioned from files, so a fresh `docker compose up` shows
them with no clicking. Grafana allows anonymous read-only viewing; that is for a local demo only.
Drift is reported by Evidently rather than Prometheus; pushing drift scores into Prometheus would need a Pushgateway,
one more service for a number that changes once per batch.

## Phase 8: Retraining and rollback

**Retraining is triggered by input drift.** `python -m rul.retrain --reference <batch> --current <batch>` builds the
Phase 7 report. If the share of drifted inputs reaches `retrain.drift_threshold` (0.3: about 7 of 24 inputs), it runs
the same Prefect training flow with the live batch added. Input drift, not live accuracy, is the trigger because
accuracy is only known after engines fail, which can be long after the data changed.

**Only finished engines become training data.** An engine's labels (cycles until failure) exist only after it has
failed, so the flow takes every stored cycle of engines in the `failures` table and nothing from engines still running.
The flow refuses data where the same engine and cycle come from two sources.

**Held-out engines of each subset stay fixed and are scored separately.** The hash split from Phase 4 keeps the FD001
held-out engines unchanged when FD002 data arrives, and also holds out about 20% of FD002 engines. Champion and
challenger are scored on exactly these engines, and the RMSE is reported for all of them and per subset. A model that
gets better on FD002 by getting worse on FD001 is visible before anyone approves it.

**Promotion needs approval.** When a champion exists, the flow registers the challenger and tags it `eligible=true` if
it beats the champion by the margin. It is not promoted until `python -m rul.registry approve` is run. Approving a
challenger that failed the margin check needs `--force`, so that is a deliberate act. The first model ever is
promoted automatically, because nothing is being served and there is nothing to compare it with.

**One-command rollback.** Promotion records the old champion under the alias `previous`.
`python -m rul.registry rollback` swaps `champion` and `previous`; running it again undoes the rollback. The API checks
the alias every 30 seconds, so no restart is needed.

**Result of the real retraining run.** Drift share 1.0 against the 0.3 threshold triggered retraining on 100 FD001
engines plus 100 finished FD002 engines (40,841 rows). Validation RMSE on the same held-out engines:
champion v1 FD001 17.16, FD002 35.19; challenger v2 FD001 17.04, FD002 17.55. v2 was registered as eligible and
left waiting for approval.

## Phase 9: Documentation

**Every number in the README was read back from MLflow or measured through the running API**, not copied from
memory. The Phase 3 runs used an earlier random split and were deleted when the hash split replaced it, so the
README table comes from the current runs. The official test sets were scored for both registered versions for the
report only; they were never used to choose or promote a model.

**The README explains the FD002 test RMSE gap instead of hiding it.** v2 scores 17.55 on held-out FD002 engines but
29.61 on the official FD002 test set. Checked: 57 of the 259 test engines have a true RUL above 125, which the capped
model cannot predict; with the truth also capped, the test RMSE is 17.87.

**The README setup was checked on a fresh clone.** Following it in a new folder with a new venv: install worked, all 28
tests passed, and `python -m rul.pipeline` on the real data reproduced the validation RMSE of 17.16. Two README
mistakes were found and fixed: a clone has no `data/raw/` folder (git does not store it), and `dvc status` cannot
confirm the data in a fresh clone because DVC's cache is empty. The README now says to compare the hash written by
`dvc add`; changing one byte of one file changed the hash, and restoring it brought the original hash back.
