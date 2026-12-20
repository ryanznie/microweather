# MicroWeather

A miniature temperature chamber laboratory with raw sensor collection, a stable
2D simulator, interchangeable forecasts, and a live dashboard. The current setup
is an **Arduino Mega 2560 with three different sensors**. The physical chamber
has not been built yet; software and bench acquisition can proceed independently.

## Run the simulation now

```bash
cd /Users/ryanznie/Desktop/work/microweather
uv sync
uv run streamlit run app.py
```

Choose **Mock chamber**, click **Add source**, then enable automatic updates or
**Advance 60 simulated seconds**. No hardware is needed. The three displayed
sensor positions are examples, not measured positions. Mock runs are explicitly
labeled and do not invent hardware ADC readings.

## Hardware configuration

| Sensor ID | Connected module | Mega input | Native reading |
| --- | --- | --- | --- |
| S1 | Grove DHT11 (photo module 4) | D2 | DHT temperature in °C |
| S2 | Grove analog temperature / NTC (photo module 3) | A0 | ADC count |
| S3 | Keyes thermistor board, AO output (photo module 2) | A1 | ADC count |

The photo's separate three-pin DHT11 (module 1) is currently unused. Hardware
configuration is stored in `config/hardware.yaml`; sensor types, pins, conversion
parameters, offsets and positions are in `config/sensors.yaml`.

The Grove analog revision and Keyes thermistor/divider constants are still
unconfirmed. Their raw counts are collected, but Celsius stays **invalid/NaN**
until a verified formula is configured. A plausible guessed temperature is not a
measurement. See [sensor specifications](docs/SENSOR_SPECIFICATIONS.md) and
[firmware/setup instructions](hardware/README.md).

## Start on the bench before building the chamber

1. Keep the three connected probes together in stable room air, away from the
   board's heat. Leave them unmounted while checking the feed.
2. Upload `hardware/sensors.ino` using the Mega 2560 target and the documented DHT
   library. Firmware sends actual DHT readings and A0/A1 ADC counts every two
   seconds at 115200 baud. It does not guess analog Celsius conversions.
3. Find the USB port, then record a short bench run:

```bash
uv run python -m serial.tools.list_ports
uv run python -m collection.serial_reader \
  --port /dev/cu.usbmodemXXXX --experiment-id BENCH01 --duration 60
```

New files go to `data/raw/mega2560`. Select **Recorded / live CSV** in the dashboard
to view raw and converted values. Raw values remain visible even when conversion
or sensor geometry is pending. This development session has not connected to or
captured measurements from the Mega.

## Confirm conversions and calibrate relative offsets

Identify the Grove board revision and the Keyes module's thermistor parameters
before setting `conversion.confirmed: true`. Conversion supports an explicitly
configured NTC beta divider or linear voltage sensor; it never guesses a circuit
from board color. DHT11 is limited by its coarse resolution, approximately ±2°C
accuracy and response lag. Temperature offsets do not correct sensitivity or lag.

After both analog formulas are confirmed, start a **fresh** co-located run. Keep
all probes together for about ten minutes in stable room air:

```bash
uv run python -m collection.serial_reader \
  --port /dev/cu.usbmodemXXXX --experiment-id CAL01 \
  --duration 620 --split calibration --colocated

uv run python -m collection.calibrate_sensors \
  --experiment-id CAL01 --reference S1
```

The result is `artifacts/sensor_calibration.yaml`, with relative offsets, sample
counts, coverage and provenance. To apply a measured report to the matching YAML:

```bash
uv run python -m collection.calibrate_sensors \
  --experiment-id CAL01 --reference S1 --apply-to config/sensors.yaml
```

The original CSV values and per-run configuration remain unchanged. Offsets are
applied once: `temperature_c = convert(raw_value) + offset_c`. Calibration refuses
validation/test runs, unknown analog formulas, short or sparse data, and mock
reports when applying offsets to hardware configuration.

## Build and record the chamber

Use a 40 × 30 × 20 cm box, or record the actual dimensions if different. Mount
all three sensors at 10 cm height in a non-collinear arrangement. Measure each
x/y coordinate in cm from the lower-left corner, enter it in `config/sensors.yaml`,
and set that sensor's `coordinates_confirmed: true`. The current coordinates are
mock placeholders and must not be described as actual placement.
Record the footprint in `config/environment.yaml` and chamber details in
`config/hardware.yaml`; update the chamber status after construction.

Use sealed warm and cold bottles. Record each source's position and initial
measured temperature when adding it. Verify a measurable response before starting
long experiments; small temperature changes may be below the DHT11's resolution.
Create separate ambient, heating, cooling, source removal, moved-source and
simultaneous-source runs. Assign train/validation/test by experiment before fitting.

```bash
uv run python -m collection.serial_reader \
  --port /dev/cu.usbmodemXXXX --experiment-id E02 --duration 600 --split train

uv run python -m collection.intervention_logger add warm-left \
  --experiment-id E02 --x-cm 8 --y-cm 15 --initial-source-temp-c 42

uv run python -m collection.intervention_logger remove warm-left --experiment-id E02
```

The example source coordinates/temperature are command syntax, not measured
values. Use the dashboard buttons at the time of the actual physical action, or
run the logger in another terminal while collection continues. Measured field
reconstruction/training waits for confirmed sensor geometry; bench raw collection
and relative sensor calibration do not require the chamber.

## Train, evaluate and compare

```bash
# Reproducible three-sensor mock experiments; no physical performance claim.
uv run python train.py --mock
uv run python evaluate.py

# Once you have calibrated measured data with train/validation/test runs:
uv run python train.py --data-dir data/raw/mega2560
uv run python evaluate.py --data-dir data/raw/mega2560

# Effective physics rates fitted only on measured training runs.
uv run python -m models.calibration --data-dir data/raw/mega2560

# Functional verification, including optional CNN checks.
uv run --extra neural pytest -q
```

Ridge uses 15 snapshots × 3 sensors, rolling statistics/rates, geometry, ambient
conditions and known source events. It returns three sensor temperatures at each
of 10, 30 and 60 seconds. Persistence and numerical physics share the forecast
interface. Reports retain split/provenance in `artifacts/metrics.csv`,
`predictions.csv`, `reconstruction.csv`, and `forecast.html`. A previous four-sensor
ridge artifact must be retrained for the current three-sensor configuration.

Optional CNN field surrogate:

```bash
uv run python -m simulation.generate_data \
  --trajectories 12 --steps 120 --output data/synthetic/fields.npz
uv sync --extra neural
uv run --extra neural python train_cnn.py --epochs 3
uv run --extra neural streamlit run app.py
```

CNN training/evaluation uses simulated field truth and whole-trajectory splits.
Three epochs are a smoke run and may not beat persistence. Inference from a sparse
sensor reconstruction remains unvalidated on physical data.

## Version 2 data contract and compatibility

```text
observations.csv: experiment_id,timestamp_ms,sensor_id,raw_value,temperature_c,valid
interventions.csv: experiment_id,timestamp_ms,event,source_id,x_cm,y_cm,initial_source_temp_c
experiments.csv: experiment_id,start_time,ambient_temp_c,sampling_interval_s,water_volume_ml,configuration,split
```

`configuration` snapshots hardware, chamber geometry, sensor types/pins, formulas,
calibration offsets, coordinate status, initial sources, and `data_origin` (`mock`
or `measured`). Raw units are sensor-specific. `valid` describes converted Celsius;
a valid ADC count may be retained alongside invalid Celsius. UTC `start_time` and
elapsed integer milliseconds synchronize observations and interventions.

Legacy recordings under `data/raw` remain unchanged. Readers accept the old
`source_temp_c` name and missing raw column in memory; missing raw data stay
missing. To create an editable version-2 copy in a new directory:

```bash
uv run python -m collection.migrate_csv \
  --source data/raw --destination data/processed/legacy-v2
```

## Scientific limits

The diffusion model omits convection, buoyancy, vertical gradients and bottle
cooling. Heterogeneous probes have different resolution, bias and response time.
Withholding one of three sensors leaves only two to interpolate the field.
Interpolated heatmaps are estimates and never physical field ground truth.
Forecasts assume the current known source configuration unless a scenario is
explicitly supplied. No measured sim-to-real performance is claimed.

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the current parallel work
and phase plan. [PROJECT_BRIEF.md](PROJECT_BRIEF.md) preserves the original,
superseded four-sensor brief. [VALIDATION_MEGA.md](VALIDATION_MEGA.md) records current
verification; [VALIDATION.md](VALIDATION.md) records the historical prototype run.
