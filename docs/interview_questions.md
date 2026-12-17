# Likely interview questions

Answers refer to this repository's code and to results from its own runs.

**1. Why cap the RUL label at 125?**
In early life the sensors show no wear, so the data cannot separate "250 cycles left" from "150 cycles left". The cap
turns that period into one "healthy" value, so the model spends its effort on the degradation phase that matters for
maintenance. The cost is that the model never predicts more than 125. On the FD002 test set 57 of 259 engines have a
true RUL above 125, which is most of the gap between the uncapped test RMSE (29.61) and the capped one (17.87).
Code: `add_rul` in `src/rul/features.py`; `features.rul_cap` in `config.yaml`.

**2. How do you prevent data leakage?**
In three places. (a) The split is by engine, never by row: rows of one engine are highly correlated, so a row split
would put cycle 50 in training and cycle 51 in validation. (b) The rolling features for a row use only that cycle and
earlier ones of the same engine. `test_no_feature_leakage` deletes each engine's future cycles and checks that the
features of the remaining rows do not change; making the window `center=True` makes that test fail. (c) Constant
sensors and the scaler are fitted inside the scikit-learn pipeline, so they only ever see training engines.

**3. Why put feature engineering inside the model pipeline?**
So that training and serving run the same code with the same fitted state. The saved pipeline carries the list of kept
sensors and the scaler; the API just calls `predict`. A test checks that an API prediction from the last 30 cycles
equals the prediction on the engine's full history, and the running container gave the same numbers as the host
(for example 5.64 and 5.64 for `FD001/test/34`).

**4. Why the NASA score as well as RMSE?**
RMSE treats early and late predictions the same. For maintenance a late prediction (the engine fails before you
expected) is worse than an early one (you service it slightly too soon). The PHM08 score grows as `exp(d/10)` for late
and `exp(-d/13)` for early errors. Example: on the FD002 test set v1 was late on 143 of 259 engines and 74% of its
NASA score (95,898) came from those late predictions; v2 leans early (mean error -8.7 cycles), late predictions are
7% of its score, and the total drops to 12,950.

**5. How do you choose the model, and why not on the test set?**
On validation RMSE over held-out training engines (`rul.pipeline`, `evaluate` step). The official test set is scored
once, by the chosen model, only for the report. Choosing on the test set would make the test score optimistic, because
it would have helped pick the winner.

**6. How does promotion work?**
MLflow registry aliases. `champion` is served, `challenger` is the newest candidate, `previous` is the rollback
target. A challenger is eligible only if its RMSE is at least 2% lower than the champion's on the same held-out
engines (`registry.promotion_margin`). Eligible is not promoted: a person runs `python -m rul.registry approve`. The
margin stops two equally good models swapping because of noise; the approval step exists because a model can win
overall and still be worse on one fleet. That is why the scores are reported per subset.

**7. How do you keep the comparison fair when the training data grows?**
An engine is held out when a hash of its key falls in the bottom 20% (`is_holdout`). Adding FD002 data does not move
any FD001 engine across the split, so the champion and challenger are scored on exactly the same engines. A random
shuffle would reshuffle every engine whenever data is added.

**8. You only know the true RUL when an engine fails. How do you monitor accuracy?**
Two ways. Input drift is available immediately: Evidently compares the latest inputs and predictions with a reference
batch. Accuracy is computed only for engines that have failed (`live_accuracy` in `src/rul/monitor.py`); running
engines are counted but not scored. Drift is the early warning and accuracy is the confirmation. In the demo, FD002
traffic drifted on all 24 inputs, and live RMSE went from 17.16 to 35.38.

**9. Why Wasserstein distance and not a statistical test for drift?**
With thousands of rows, a test such as Kolmogorov-Smirnov finds a "significant" difference for any tiny shift, so it
would alarm all the time. Evidently switches to the normalised Wasserstein distance for large samples; it measures
how far the distribution moved, and 0.1 counts as drift. FD001 against itself scored 0.0 on every column.

**10. What triggers retraining, and what data does it use?**
`python -m rul.retrain` retrains when at least 30% of the monitored inputs drift. It adds every cycle of the live
engines that have failed, because only those have labels, to the original FD001 training files. The result still
waits for approval. In the demo it trained on 200 engines and improved held-out FD002 RMSE from 35.19 to 17.55,
while FD001 stayed level (17.16 to 17.04).

**11. How do you roll back, and how fast does it take effect?**
`python -m rul.registry rollback` swaps the `champion` and `previous` aliases; running it again undoes it. The API
checks the champion alias every 30 seconds and loads the new version without restarting. In the demo the switch was
visible in `/health`, in each response's `model_version`, and in the Grafana "by model version" panel. RMSE through
the API on held-out FD002 engines went 17.32 (v2), 34.98 (v1), 17.32 (v2).

**12. What happens when the API gets bad input?**
Pydantic rejects missing sensors, NaN or infinite values, non-numbers, empty or oversized histories and cycles that
do not increase, with a 422. FastAPI's default error response echoes the input back, and a NaN cannot be written as
JSON, so a bad request turned into a 500; a custom handler now returns only the field location and message. A test
covers each case.

**13. What would you change for production?**
A real database for MLflow and the prediction store (PostgreSQL), object storage for artifacts, authentication on
MLflow, Grafana and the API, a smaller serving-only image, several API workers behind a load balancer, drift scores
exported to Prometheus with alerts, per-operating-condition sensor normalisation, and a shadow or canary period before
a new champion takes all traffic.

**14. What was the hardest practical problem?**
The environment, not the model. Windows Smart App Control blocked compiled files in the newest scikit-learn and
SQLAlchemy, so the venv was scanned for blocked `.pyd` files and those packages pinned to versions that load. Evidently
0.7.23 does not import with pandas 3 even though pip installs them together. MLflow 3 saves scikit-learn models with
skops, which refuses unknown classes, so the project's own classes are listed as trusted. Each is recorded in
`docs/decisions.md`.
