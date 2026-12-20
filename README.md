# MicroWeather

A miniature temperature chamber laboratory with a stable 2D heat simulator,
validated sensor collection, a live dashboard, and experiment-level forecasting.
Everything runs with mock sensors while the physical chamber is being assembled.

## Start here

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root.

```bash
uv sync
uv run streamlit run app.py
```

Open the local URL printed by Streamlit. Choose **Mock chamber**, click **Add
source**, and turn on automatic updates. **Advance 60 simulated seconds** speeds
up the demonstration. Change the forecast horizon, select a model, or withhold a
sensor from reconstruction. To replay a dashboard demo, use **Recorded / live
CSV** and select `data/synthetic/dashboard/` as the collection folder.

Train and evaluate the sensor forecast models:

```bash
uv run python train.py --mock
uv run python evaluate.py
```

The first command creates 12 independent simulated experiments and fits ridge
only on training experiments. The second compares ridge, numerical physics and
persistence forecasts with held-out sensor values at 10, 30 and 60 seconds. Reports are written to
`artifacts/metrics.csv`, `artifacts/predictions.csv`, and `artifacts/forecast.html`.
`artifacts/reconstruction.csv` reports sensor reconstruction error with each
target excluded from interpolation.
Validation and test experiments remain separate in the reports. Mock results
test the software pipeline; they do not establish physical accuracy or sim-to-real
transfer.

## Run on the Arduino Mega

The physical setup uses a Grove DHT11 on D2, a Grove analog thermistor on A0,
and a red analog temperature module on A1. The [hardware guide](hardware/README.md)
covers uploading the sketch, configuring conversions, and recording the
10-minute co-location run. Both analog channels retain raw ADC counts until
their Celsius conversions are configured.

Build the 40 × 30 × 20 cm chamber and mount the three probes 10 cm above the
floor. After co-location calibration, enter their measured coordinates in the
generated sensor profile and start the first ambient run:

```powershell
$ambientC = Read-Host "Measured ambient temperature in Celsius"
uv run python -m collection.serial_reader --port COM6 --experiment-id E01 --duration 600 --split calibration --ambient-temp-c $ambientC --sensors config/sensors.calibrated.yaml
```

Open **Recorded / live CSV** in the dashboard and select E01. For later runs,
record interventions as you add or remove each sealed bottle. Record its initial
temperature, placement, and water volume. Use the E01–E10 schedule in the
[original project brief](PROJECT_BRIEF.md) with the current three-sensor
layout. Reserve E09 and E10 for held-out evaluation.

## Collect or generate data without the dashboard

```bash
# Fast, deterministic mock acquisition; add --realtime for wall-clock pacing.
uv run python -m collection.mock_sensor \
  --experiment-id MOCK01 --duration 300 --output data/synthetic/acquisition

# Generate fields for neural surrogate training, with trajectory-level splits.
uv run python -m simulation.generate_data \
  --trajectories 12 --steps 120 --output data/synthetic/fields.npz

# Fit and evaluate on your own CSV collection, honoring experiments.csv splits.
uv run python train.py --data-dir data/raw
uv run python evaluate.py --data-dir data/raw

# Run verification.
uv run pytest -q
```

Run each command with `--help` for additional settings. Source location,
diffusivity, ambient loss, sensor geometry, history length and forecast horizons
are configured in `config/`. Collected data, virtual environments and generated
model artifacts are excluded from Git.

## Optional neural model and physics calibration

```bash
# Train on simulated field ground truth; generate fields.npz first (above).
uv sync --extra neural
uv run --extra neural python train_cnn.py --epochs 3

# Fit effective physics rates using two training experiments, with runtime caps.
uv run python -m models.calibration --data-dir data/synthetic/mock \
  --max-experiments 2 --max-duration 120 --max-samples 16 --max-nfev 20

# Include optional neural checks when running the test suite.
uv run --extra neural pytest -q
```

The CNN saves `artifacts/cnn.pt` and `artifacts/cnn.metrics.json`. Its report uses
independent trajectory splits and evaluates against simulated future fields,
including a persistence comparison. Pairs crossing an unknown future intervention
are excluded. Three epochs are a smoke run and may not improve on persistence.
Select **CNN surrogate** in the dashboard after training.

Calibration saves `artifacts/calibration.json`, including the training experiment
IDs, provenance, fitted parameters and assumptions. Check **Use fitted physics
parameters** in the dashboard to use it. A training fit error is not held-out
accuracy. Refit on measured training experiments before assessing sim-to-real
transfer; calibration explicitly refuses validation and test experiments.

## Data and model contracts

Three append-only tables share experiment-relative timestamps:

```text
observations.csv: experiment_id,timestamp_ms,sensor_id,raw_value,temperature_c,valid
interventions.csv: experiment_id,timestamp_ms,event,source_id,x_cm,y_cm,initial_source_temp_c
experiments.csv: experiment_id,start_time,ambient_temp_c,sampling_interval_s,water_volume_ml,configuration,split
```

`configuration` is JSON containing `data_origin` (`mock` or `measured`), sensor
positions, types, conversion profiles, offsets, and any initial sources.
`start_time` is UTC. Row timestamps are elapsed integer milliseconds. The raw
value for a physical analog sensor is an ADC count.
Invalid or missing temperatures remain invalid. A device
reset stops collection so two clock epochs cannot silently become one experiment.

Arrays are indexed `[y, x]`, physical coordinates are centimeters from the lower
left, and all temperatures are Celsius. The simulator uses no-flux walls,
ambient heat loss and circular source relaxation. It rejects unstable steps.

Ridge predicts changes relative to current measurements using 15 historical
snapshots, temporal statistics, sensor geometry, ambient conditions and source
events known at prediction time. Preprocessing is fitted on training experiments
only. Missing history produces an explicit unavailable forecast.

## Scientific limits

- A 2D diffusion model omits convection, buoyancy, vertical gradients and cooling
  of the source bottles. Its parameters are effective approximations.
- Spatial heatmaps are interpolated estimates, not physical ground truth. A
  withheld sensor is excluded from interpolation before checking its error.
- Numerical and hypothetical forecasts assume the stated source configuration;
  an unannounced future intervention cannot be predicted from past readings.
- Neural models trained on simulated fields require measured held-out sensor
  evaluation before any real-world performance claim.
- No physical experiments have been performed by this repository. Identify the
  sensors, collect calibrated measurements, and then assess transfer.

The full supplied brief is preserved in [PROJECT_BRIEF.md](PROJECT_BRIEF.md).
The incremental plan and shared interfaces are in
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).
Executed checks and explicitly synthetic benchmark results are recorded in
[VALIDATION.md](VALIDATION.md).
