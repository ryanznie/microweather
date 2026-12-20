# Software validation — 20 December 2026

**Historical four-sensor prototype.** These results predate the Mega 2560 /
three-sensor update and do not describe the current configuration. See
[VALIDATION_MEGA.md](VALIDATION_MEGA.md) for the current verification record.

All results on this page come from generated data. No physical chamber readings
have been collected, and sim-to-real transfer remains untested.

## Verification performed

- `uv sync`: reproducible Python 3.12 environment and dependency lock.
- `uv run --extra neural pytest -q`: **57 passed**.
- Mock collection CLI: CSV observations, metadata and source events written.
- Serial collector: exercised with a fake connection including malformed and
  partial frames, missing probes, duplicate times and a device reset.
- Dashboard: real browser source-add/advance flow; automated mock/recorded mode,
  persistence, ridge, CNN and calibrated-physics inference checks.
- Default mock training and evaluation commands completed.
- Synthetic field generation and three-epoch CPU CNN training completed.
- Train-only physics calibration completed and saved a provenance report.

Tests cover conservation and numerical stability, nonmutating forecasts,
held-out sensor exclusion, missing observations, millisecond timestamp jitter,
future-information exclusion, geometry mismatches and experiment split checks.
No tests establish hardware electrical compatibility or measured accuracy.

## Mock sensor forecast comparison

Seed 42, twelve independent 360-second experiments: eight train, two validation,
two test. Ridge uses 1,096 training windows. The two mock test configurations are
cold-left/warm-right and a warm center source. Each table entry uses 224 held-out
sensor predictions per horizon; validation is reported separately in the CSV.

| Model | 10 s test MAE | 30 s test MAE | 60 s test MAE |
| --- | ---: | ---: | ---: |
| Persistence | 0.064°C | 0.186°C | 0.364°C |
| Configured numerical physics | 0.088°C | 0.244°C | 0.419°C |
| Ridge | 0.029°C | 0.058°C | 0.109°C |

Ridge improves on persistence on this small synthetic benchmark. The configured
physics baseline is worse: sparse interpolation loses field gradients and its
configured rates differ from the randomized generating parameters. These
results must not be presented as physical forecast performance.

Generated reports: `artifacts/metrics.csv`, `predictions.csv`, `forecast.html`,
and `reconstruction.csv`. Reconstruction error is computed after excluding the
target sensor; interpolated fields are never evaluation ground truth.

## Optional field surrogate

Default generator: 12 independent 121-frame trajectories on a 32 × 32 grid,
split eight/two/two by trajectory. Three training epochs with the default small
CNN produced these held-out **simulated-field** MAEs:

| Model | 10 s | 30 s | 60 s |
| --- | ---: | ---: | ---: |
| Field persistence | 0.109°C | 0.315°C | 0.625°C |
| CNN | 0.107°C | 0.315°C | 0.634°C |

The short run does not establish an improvement over persistence. Its target is
a full simulated field, which is different from the sensor task above. Pairs
crossing future source interventions are excluded. The checkpoint is selected
on validation trajectories before test evaluation.

## Calibration and remaining physical work

An example fit using the first 120 seconds of two mock training experiments
converged. Training sensor RMSE changed from 0.175°C to 0.170°C. This is a
training fit, not a held-out score; effective rates may be weakly identifiable.

Next: identify the sensor model, implement its actual Arduino driver, co-locate
and calibrate the probes, verify a measurable thermal response, and collect the
E01–E10 experiments. Only then evaluate forecast accuracy and transfer on measured
held-out observations.
