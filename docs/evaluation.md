# Load forecasting on unseen synthetic sites

The experiment asks how well a four-hour forecast transfers to new facilities. It requires no device, personal data or commercial service. It exercises time-series decoding, partitioning and a supervised numeric learner independently of the action-regression showcase.

```sh
python3 -m robotics_teacher evaluate
python3 -m robotics_teacher evaluate --output private/load-a
python3 -m robotics_teacher evaluate --test-seed 11 --output private/load-b
python3 -m robotics_teacher compare private/load-a/bundle private/load-b/bundle
```

Every preserved run contains `sources/release.json`, 44 raw CSV files, `bundle/index.json`, the forecast tables, `weights.json` and `evaluation.json`. Use a new destination. The source manifest and the resulting index bind the fixture files and placement decisions. The implementation and generation rules live in [evaluation.py](../robotics_teacher/evaluation.py).

## Protocol

1. Generate hourly load with a daily cycle, facility-specific base, amplitude, phase, correlated variation and sensor noise. Split by facility before extracting windows. No window crosses a facility or overlaps another window.
2. Each of 44 facilities contributes 336 hourly readings, split into 12 windows. Use 24 preceding readings to estimate four later values. Timestamps, identifiers and future event text stay out of the model inputs.
3. Fit four regularized linear outputs to 360 windows from 30 sites. Use recent values, selected older lags, the four same-hour readings from the previous day and the mean of the input window.
4. Choose the coefficient penalty from 0.01, 1 and 100 using mean absolute error across 72 windows from six validation sites. The intercept is unpenalized. The small solver uses pivoted elimination on the regularized normal equations.
5. Freeze coefficients before scoring 96 windows from eight unseen sites. Report errors on 384 target values, all in kW. For the baselines, use the training-target mean, the most recent reading, and each target hour’s value from the preceding day.

## Results

Python 3.12.16 on Apple Silicon, default test seed 271828. The selected penalty was 0.01. The validation mean absolute error was 0.1933 kW.

| Estimator | Test MAE, kW | Test RMSE, kW |
|---|---:|---:|
| Training mean | 1.9691 | 2.4186 |
| Persistence | 0.8712 | 1.1131 |
| Same hour yesterday | 0.3474 | 0.4305 |
| Ridge regression | 0.2042 | 0.2582 |

Ridge produced a lower MAE than the daily baseline on eight of eight held-out facilities. Individual site scores are reported in the JSON output. Repeating the benchmark with seed 11 changed only test groups, preserving the coefficient digest and validation score. Repeating the same seed regenerated the same index and scores in this environment.

The data generator favors daily signals and correlated fluctuations. The model was designed for this structure. Hours within a site are dependent and only eight independent sites are in the test split. The evaluation establishes reproducibility and the behavior of this controlled task. It cannot establish real utility forecasting accuracy, public benchmark rankings or generalization to arbitrary time series.

## Comparing releases

`compare` verifies both bundles and reports added and removed IDs, changed metadata fields, per-table row differences and potential partition drift. Pass `--previous-pin` and `--current-pin` for independently retained index digests. Shared identifiers, groups, episode or source references, assets, matching normalized prompts, demonstration projections and matching windows that move between partitions produce a failure status, even if the files have been renamed. Apply the command to each retained historical release. The comparison does not scan a remote registry or detect paraphrases.
