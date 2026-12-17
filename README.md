# Turbofan engine failure prediction with an end-to-end MLOps pipeline

Predicts the **Remaining Useful Life (RUL)** of turbofan engines, in cycles, from the NASA C-MAPSS dataset, and runs
the model as a monitored service that can be retrained, approved and rolled back. Everything runs on one laptop with
Docker; no cloud services.

**Data and time are simulated.** C-MAPSS is simulated engine data, and it has no timestamps. "Live traffic" here is
a replay script that plays engines forward one cycle at a time. See [Limitations](#limitations).

Design decisions, in plain language: [docs/decisions.md](docs/decisions.md).
Likely interview questions and answers: [docs/interview_questions.md](docs/interview_questions.md).

## Architecture

```mermaid
flowchart LR
  raw["data/raw<br/>C-MAPSS files<br/>(DVC-tracked)"] --> flow
  subgraph flow["Prefect flow: python -m rul.pipeline"]
    direction LR
    ingest --> validate["validate<br/>(Pandera)"] --> features["features<br/>(labels, engine split)"] --> train["train<br/>linear / RF / XGBoost"] --> evaluate["evaluate<br/>vs champion,<br/>same held-out engines"] --> register
  end
  register --> mlflow[("MLflow<br/>runs + registry<br/>champion / challenger / previous")]
  mlflow -- "models:/rul-model@champion" --> api["FastAPI<br/>/predict /health /metrics"]
  replay["replay script<br/>(simulated live traffic)"] -- "recent cycles" --> api
  replay --> store[("SQLite store<br/>inputs, predictions,<br/>engine failures")]
  store --> monitor["Evidently drift +<br/>live accuracy<br/>(finished engines)"]
  monitor -- "drift share ≥ 0.3" --> retrain["python -m rul.retrain"] --> flow
  store -. "finished engines<br/>as new training data" .-> flow
  you(["you"]) -- "registry approve / rollback" --> mlflow
  api --> prom["Prometheus"] --> grafana["Grafana"]
```

Docker Compose runs MLflow, the API, Prometheus and Grafana. The training flow, replay, monitoring and registry
commands run on the host and talk to MLflow at `http://localhost:5000`.

## Setup

You need Python 3.12, Docker with Compose, and git.

```bash
git clone <this repo> mlops && cd mlops
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

**Data.** Download the C-MAPSS zip ("Turbofan Engine Degradation Simulation") from the NASA Prognostics Center of
Excellence Data Set Repository. Create the folder `data/raw/` (git does not store it, because DVC tracks it), then
put the zip's files directly in it: `train_FD00{1-4}.txt`, `test_FD00{1-4}.txt`, `RUL_FD00{1-4}.txt` (the zip's
`readme.txt` and PDF too). Then:

```bash
mkdir data/raw                  # then copy the files in
python -m dvc add data/raw      # hashes the files and records the hash in data/raw.dvc
type data\raw.dvc               # Windows; on macOS/Linux: cat data/raw.dvc
```

The results below came from files whose hash is `43f328008844d7fd56733c63103d09ef.dir`. If `data/raw.dvc` shows the
same `md5`, you have identical data. A different hash means your copy differs. (Compare the hash, not `git diff`: on
Windows DVC rewrites the file with different line endings, so git reports a change even when the hash is the same.)

If you have access to the DVC storage folder these files were pushed to (`../mlops-dvc-storage`), `python -m dvc pull`
fetches them instead.

**Tests** (about a minute; they use a small synthetic dataset, not the NASA files):

```bash
python -m pytest -q
```

## The demo: train, serve, drift, retrain, approve, roll back

```bash
docker compose up -d --build                 # MLflow :5000, API :8000, Prometheus :9090, Grafana :3000

python -m rul.pipeline                       # 1. train on FD001; the best model becomes champion v1
curl http://localhost:8000/health            #    {"status":"ok","model_version":"1",...}

python -m rul.replay --subset FD001 --batch fd001-reference --holdout-only   # 2. normal traffic (~2 min)
python -m rul.replay --subset FD002 --batch fd002-live --limit 100           # 3. drifted traffic (~7 min)
python -m rul.monitor --reference fd001-reference --current fd002-live       # 4. drift + live accuracy report

python -m rul.retrain --reference fd001-reference --current fd002-live       # 5. drift ≥ threshold: retrain;
                                                                             #    v2 waits for approval
python -m rul.registry status                # compare v2 with the champion, per subset
python -m rul.registry approve               # 6. you approve: v2 becomes champion (API follows within 30 s)
python -m rul.registry rollback              # 7. back to v1; run it again to restore v2
```

Open the Grafana dashboard at http://localhost:3000 (no login), the MLflow UI at http://localhost:5000, the API docs
at http://localhost:8000/docs, and the drift report at `reports/drift_fd002-live.html`.

One `/predict` request:

```bash
curl -X POST http://localhost:8000/predict -H "content-type: application/json" -d '{
  "unit": "FD001/test/34",
  "cycles": [{"cycle": 1, "setting_1": -0.0007, "setting_2": -0.0004, "setting_3": 100.0,
              "s_1": 518.67, "s_2": 641.82, "...": "all 21 sensors, one object per cycle, oldest first"}]}'
# -> {"unit": "...", "cycle": ..., "rul": ..., "risk_level": "high|medium|low", "model_version": "2",
#     "history_cycles": ..., "short_history": false}
```

Send at least 10 recent cycles (the feature window). Fewer still works, and the response then says
`"short_history": true`.

## Results

Every number below comes from a run in this repository (MLflow experiment `rul`, December 2026). RMSE and MAE are in
cycles. The NASA score is the asymmetric PHM08 score summed over predictions; it penalises late predictions more,
and lower is better.

**Model selection on FD001** (78 training engines, 22 held-out engines, scored on all 4,747 held-out cycles):

| model | RMSE | MAE | NASA score |
|---|---|---|---|
| linear regression (baseline) | 19.77 | 15.02 | 51,792 |
| random forest | 17.40 | 11.98 | 34,098 |
| **XGBoost (selected, v1)** | **17.16** | **11.80** | **31,208** |

**Official test sets**, used only for reporting: one prediction per engine at its last cycle, compared with NASA's
published true RUL.

| model | trained on | FD001 RMSE / MAE / NASA | FD002 RMSE / MAE / NASA |
|---|---|---|---|
| v1 | FD001 | 18.62 / 13.52 / 621.6 | 48.64 / 40.80 / 95,898 |
| v2 | FD001 + 100 finished FD002 engines from live traffic | 18.04 / 13.48 / 573.8 | 29.61 / 21.32 / 12,950 |

The test truth is used uncapped, which is the stricter choice. The model is trained to predict at most 125 cycles,
and 57 of the 259 FD002 test engines (11 of 100 in FD001) have a true RUL above 125. With the truth also capped at
125, v2 scores 16.89 on FD001 and 17.87 on FD002, close to its validation scores.

**Drift demo.** The FD001 model is shown FD002 engines. FD002 flies in six operating conditions while FD001 has one,
so the sensor levels mean something different.

| current batch vs FD001 reference | inputs drifting (of 24) | prediction drift | live RMSE on finished engines |
|---|---|---|---|
| FD001, 22 held-out engines (control) | 0 | no | 17.16 (4,747 predictions) |
| FD002, first 100 engines | 24 | yes (Wasserstein 0.599) | 35.38 (20,210 predictions) |

**Retraining, approval and rollback.** Drift share 1.0 (threshold 0.3) triggered retraining with the 100 finished
FD002 engines. Both models scored on the same held-out engines:

| held-out engines | champion v1 | challenger v2 |
|---|---|---|
| FD001 (22) | 17.16 | 17.04 |
| FD002 (21) | 35.19 | 17.55 |
| all | 27.19 | 17.28 |

v2 was promoted after manual approval. Then the rollback was shown through the running API, with 855 requests over
the 21 held-out FD002 engines (every 5th cycle):

| step | command | API serves | RMSE through the API |
|---|---|---|---|
| after approval | `rul.registry approve` | v2 | 17.32 |
| rollback | `rul.registry rollback` | v1 | 34.98 |
| restore | `rul.registry rollback` again | v2 | 17.32 |

The API picked up each alias change within its 30-second check interval, with no restart.

## Screenshots to capture

1. **MLflow, experiment `rul`:** the six runs side by side, sorted by `val_rmse`, with the `selected` tag.
2. **MLflow, model `rul-model`:** versions 1 and 2 with their aliases and tags (`eligible`, per-subset `val_rmse_*`).
3. **Evidently report** `reports/drift_fd002-live.html`: the drift summary and one sensor distribution (for example
   `s_2`) for FD001 against FD002.
4. **Grafana dashboard "RUL API"** while `rul.replay` runs: request rate, latency, risk-level mix. Take a second shot
   of the "Predictions by model version" panel after `approve` and `rollback`.
5. **FastAPI docs** at http://localhost:8000/docs with a `/predict` response showing `model_version`.
6. **Terminal:** `rul.retrain` printing the champion and challenger scores and "waiting for approval".
7. **GitHub Actions:** a green run of the `ci` workflow (after you push the repository).

## Project layout

```
config.yaml                 all settings: RUL cap, window, split, models, margin, thresholds
src/rul/data.py             load C-MAPSS files, Pandera schema
src/rul/features.py         RUL labels, engine split, leakage-safe rolling features
src/rul/train.py            model pipeline, predictions, test-set report
src/rul/experiments.py      train candidates and log them to MLflow
src/rul/pipeline.py         Prefect flow: ingest > validate > features > train > evaluate > register
src/rul/registry.py         champion / challenger / previous aliases; approve, rollback, status
src/rul/api.py              FastAPI service
src/rul/replay.py           simulated live traffic
src/rul/store.py            SQLite store for replayed inputs, predictions, failures
src/rul/monitor.py          Evidently drift and live accuracy
src/rul/retrain.py          drift check, then retraining
monitoring/                 Prometheus config, Grafana data source and dashboard
tests/                      schema, features + leakage, API, monitoring, full-flow smoke tests
.github/workflows/ci.yml    lint, tests, Docker build
```

## Limitations

- **Simulated data and simulated time.** C-MAPSS comes from an engine simulator, and the replay invents time by
  stepping through cycles. Real fleets have gaps, sensor faults, maintenance events and calendar time.
- **Labels arrive only at failure.** Live accuracy and new training data exist only for engines that have failed.
  In a real fleet that can take months, and engines repaired before failure never give a label.
- **RUL is capped at 125 cycles.** The model cannot say "more than 125 cycles left" with any precision. This is why the
  uncapped FD002 test RMSE (29.61) is much higher than the capped one (17.87).
- **Validation uses every cycle of 20-odd held-out engines.** That is about 4,700 points but only 22 independent
  engines per subset, so differences of a few tenths of RMSE are not meaningful. The 2% promotion margin exists for
  that reason.
- **No tuning, and operating conditions are not normalised.** The hyperparameters are fixed. Published FD002 results
  normalise sensors per operating condition; this project lets XGBoost learn it from the settings instead.
- **The drift threshold (0.3) is a judgment call,** not calibrated against false alarms.
- **Small-scale serving.** A single API process handled about 48 requests per second, with p95 latency of about 240 ms
  under 8 concurrent clients. MLflow uses SQLite, MLflow and Grafana have no authentication, and the Docker image is
  2.7 GB because it installs the whole stack. All of this is fine for a laptop demo and not for production.
- **CI has not run on GitHub yet.** There is no remote. The same steps pass on Linux in the project's Docker image,
  and `actionlint` reports no problems with the workflow file.
- **Pinned versions because of Windows.** scikit-learn 1.8.0, SQLAlchemy 2.0.59 and statsmodels 0.14.6 are pinned
  because Windows Smart App Control blocks the newer compiled builds on the development laptop. pandas is 2.3.3
  because Evidently 0.7.23 does not import with pandas 3.
