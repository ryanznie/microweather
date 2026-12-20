# MicroWeather implementation plan

## First deliverable

Run the complete pipeline without hardware: configurable heat simulation → noisy
mock sensor readings → append-only CSV collection and intervention logging →
causal forecasting → a live dashboard and experiment-level evaluation.

## Shared contracts

- Coordinates use centimeters, origin at the bottom left; arrays use `[y, x]`.
- Fields have shape `(environment.ny, environment.nx)` and temperatures in °C.
- Sensor timestamps and intervention timestamps are integer milliseconds elapsed
  since the experiment began. `start_time` is a UTC ISO-8601 string.
- `observations.csv`: `experiment_id,timestamp_ms,sensor_id,temperature_c,valid`.
- `interventions.csv`: `experiment_id,timestamp_ms,event,source_id,x_cm,y_cm,source_temp_c`.
- `experiments.csv`: `experiment_id,start_time,ambient_temp_c,sampling_interval_s,water_volume_ml,configuration,split`.
- `configuration` is JSON, including `data_origin` (`mock` or `measured`), sensor
  geometry, and initial source configuration. Simulation output is never labeled
  a physical experiment. Split and provenance are retained in evaluation.
- Arduino serial: one JSON object per line at 115200 baud, e.g.
  `{"timestamp_ms":2000,"readings":{"S1":22.1,"S2":22.0,"S3":21.9,"S4":22.0}}`.
  Missing/invalid readings are recorded as invalid; no invented measurements.
- Shared configuration and dataclasses live in `core/`; `Source` uses
  `source_id,x_cm,y_cm,temperature_c,radius_cm,strength,active`.
- `HeatSimulator(env, initial_temperature=None)` exposes `.field`, `.time_s`,
  `.sources`, `add_source(Source)`, `remove_source(source_id)`, `step(seconds)`,
  `sample(sensors) -> dict[str,float]`, and `forecast(horizons_s)` without mutating
  the current state. Sources are fixed-temperature relaxation regions.
- `idw_reconstruct(readings, sensors, environment, exclude_ids=())` interpolates
  input sensors; it produces an estimate, never measured field ground truth.
- Forecast model contract: `fit(observations, interventions, experiments)` and
  `predict(history, interventions, horizons_s)` return sensor predictions. Each
  training sample and forecast stays within one experiment; history and events
  after forecast time are excluded unless explicitly planned.

## Incremental milestones

1. **Foundation:** configuration, stable finite differences, mock/serial readers,
   validated CSV persistence, intervention logging, hardware protocol notes.
2. **Working demo:** Streamlit dashboard with timed mock updates, replay of CSV
   readings, sensor charts, field reconstruction and simulated field forecasts.
3. **Forecasting:** persistence and ridge, causal feature extraction, reproducible
   mock experiments, train/validation/test splits by experiment, 10/30/60 s errors.
4. **Optional research:** synthetic field datasets, a CNN surrogate and train-only
   physics calibration; clearly identify what is implemented versus validated.
5. **Verification:** stability/conservation, serial validation, causal feature and
   split checks, a real CLI smoke run, dashboard smoke test, setup documentation.

## Physical work that requires the user

Identify the sensor model before wiring or firmware; co-locate sensors for relative
offset calibration; collect the brief's E01–E10 experiments. Do not claim physical
accuracy or sim-to-real transfer until held-out measured data have been evaluated.

The 2D diffusion model omits convection and buoyancy. Sparse sensor readings cannot
establish a real temperature field. Counterfactual forecasts remain simulation
scenarios until tested against measured interventions.

## Implemented software

Milestones 1–3 are implemented and run with mock data. Milestone 4 includes
trajectory-split field generation, optional CNN training/inference, and bounded
train-only physics calibration. The dashboard supports all four model choices,
held-out interpolation, recorded/live CSV data, intervention logs, and hypothetical
physics scenarios. Sensor firmware awaits the sensor model. A learned physics
residual, FNO, uncertainty estimation, and autonomous experiment selection remain
future work. No measured sim-to-real result exists yet.
