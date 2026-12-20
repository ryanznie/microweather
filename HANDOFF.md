# MicroWeather handoff

Updated December 20, 2026. Workspace `E:\wkspc\hackathon\microweather`.

## Goal and current state

Use a cardboard chamber, an Arduino Mega 2560, and sparse temperature readings
to predict how the air temperature will change 10, 30, and 60 seconds ahead.
First show that a forecast at one working sensor improves on persistence, which
predicts that the latest temperature will stay the same. With more working
sensors, estimate the spatial temperature field and compare predictions at
multiple positions.

The hardware-to-CSV-to-dashboard path works. We captured real cooling and
recovery at the Seeed Studio Grove DHT11 Temperature and Humidity Sensor.
The multi-sensor ridge model and `artifacts/metrics.csv` come from mock runs.
A first physical forecast now exists: [train_dht11.py](train_dht11.py) trains a
DHT11-only, temperature-history-only ridge model on one ice cycle and tests it
on another. See "Physical forecast results" below.

## Hardware and identification

The Arduino Mega 2560 was detected on **COM6**. The production sketch was
compiled and uploaded with four channels. It emits JSON every two seconds at
**115200 baud**. Use full sensor names and full Arduino pin names when talking
the team through wiring or placement.

| JSON ID | Module | Arduino Mega 2560 pin | Current status |
| --- | --- | --- | --- |
| S1 | Seeed Studio Grove DHT11 Temperature and Humidity Sensor v1.2, SKU 101020739, blue module with white four-pin plug | Digital pin 2 (D2) | Stable reported °C and the source of all measured temperatures below |
| S2 | Seeed Studio Grove Temperature Sensor v1.3 (GD), SKU 101020732, blue analog board | Analog input pin 0 (A0) | Raw ADC only. Readings swung widely earlier and frequently clipped at 1023 during the latest runs. |
| S3 | Red Keyes analog thermistor module, red board with blue adjustment screw | Analog input pin 1 (A1) | Raw ADC only. Readings stayed near full scale in recent runs. Exact module model and conversion are unconfirmed. |
| S4 | Three-pin DHT11 Temperature and Humidity Sensor, blue board with red LED | Digital pin 3 (D3) | Four-channel firmware sends `null` for D3. The team agreed to leave it unresolved for now. |

The S4 photo shows the orange wire on the module's middle DATA pin. The
Arduino end is out of frame. Check whether it actually reaches digital pin 3
if revisiting this channel. Hardware photos are in
`D:\Download\microweather`. The existing wiring image includes four channels.

The nominal chamber is 40 × 30 × 20 cm with sensors 10 cm above the floor.
Positions in [config/sensors.yaml](config/sensors.yaml) are provisional.
Actual mounted coordinates, source coordinates, and source temperature were
unconfirmed. During the latest cycle, the user reported separate plastic bags
for the ice and for the Arduino and sensor. The measured response therefore
describes the air at the sensor in that setup. Earlier we recommended leaving
the Arduino outside the box and separating the dry sensor from the ice.

## Entry points and local dashboards

| Purpose | Location |
| --- | --- |
| Arduino firmware currently uploaded, four channels | [hardware/sensors/sensors.ino](hardware/sensors/sensors.ino) |
| Main's three-channel firmware (`readings.Sx.raw_value` format; not uploaded) | [hardware/sensors.ino](hardware/sensors.ino) |
| Earlier diagnostic sketch | [hardware/sensor_bench/sensor_bench.ino](hardware/sensor_bench/sensor_bench.ino) |
| Collection and no-reset flag (accepts both firmware formats) | [collection/serial_reader.py](collection/serial_reader.py) |
| CSV persistence, sensor conversion, hardware config | [collection/storage.py](collection/storage.py), [collection/conversion.py](collection/conversion.py), [config/sensors.yaml](config/sensors.yaml), [config/hardware.yaml](config/hardware.yaml), [docs/SENSOR_SPECIFICATIONS.md](docs/SENSOR_SPECIFICATIONS.md) |
| Co-location offset helper | [collection/calibrate_sensors.py](collection/calibrate_sensors.py) |
| Source-event logging | [collection/intervention_logger.py](collection/intervention_logger.py) |
| Recorded data, mock mode, and model dashboard | [app.py](app.py), http://127.0.0.1:8501 |
| Browser dashboard for live serial | [serial-dashboard/index.html](serial-dashboard/index.html), http://127.0.0.1:8502 |
| Training and evaluation | [train.py](train.py), [evaluate.py](evaluate.py) |
| Stakeholder HTML report (self-contained; hardware photos, forecast vs actual, accuracy, model comparison, ablation, weights, runs) | [reports/dht11_forecast_report.html](reports/dht11_forecast_report.html), rebuilt by [report_dht11.py](report_dht11.py) from `data/raw` and `artifacts/ablation`; photos in `reports/img/` |
| DHT11 forecast results page (forecast vs actual, error by horizon, model comparison, ablation CIs) | [pages/1_Forecast_results.py](pages/1_Forecast_results.py), "Forecast results" in the Streamlit sidebar; model comparison and ablation charts need `ablation_dht11.py` to have been run |
| Project plan and hardware notes | [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), [hardware/README.md](hardware/README.md) |

Both dashboard servers responded when the handoff was written. No collection
was running after the last experiment completed. If the servers stop, run the
following from the workspace root in separate PowerShell terminals:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
.\.venv\Scripts\python.exe -m http.server 8502 --bind 127.0.0.1 --directory serial-dashboard
```

The browser dashboard uses Chrome or Edge Web Serial. Click **Connect Arduino**
and select COM6 with 115200 baud. It accepts the four-channel JSON and displays
two temperatures, two raw ADC counts, and the latest raw serial lines. Use
**Disconnect** before opening the Python collector or uploading firmware.
Arduino IDE Serial Monitor, Serial Plotter, the browser dashboard, and the
collector all compete for COM6. Access denied usually means the port is busy.
The Streamlit dashboard can stay open while the collector runs because it reads
CSV. Select **Recorded / live CSV**, choose the experiment, and enable auto update.

The repository has a locked Python environment and a working `.venv`.
Use `uv sync --locked` if recreating it. The Windows sandbox previously blocked
the default uv cache. Running `.\.venv\Scripts\python.exe` avoids that cache.
Firmware builds use Arduino AVR Boards and Adafruit DHT sensor library 1.4.7
with Adafruit Unified Sensor 1.1.15. The uploaded binary was built in
`%TEMP%\microweather-arduino-bench\sensors-four\sensors.ino.hex`. The firmware
source in the repo is the reproducible starting point if temp files disappear.

## Collect a run

```powershell
$cycleId = 'BOX_ICE_CYCLE_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
.\.venv\Scripts\python.exe -m collection.serial_reader --port COM6 --experiment-id $cycleId --duration 600 --split train --no-reset --output data/raw
```

Use a fresh experiment ID. `--no-reset` avoids asserting the serial reset lines.
`--output data/raw` keeps new runs next to the existing ones; without it the
collector writes to main's default `data/raw/mega2560`, and `train_dht11.py` /
`ablation_dht11.py` would then need `--data-dir data/raw/mega2560`.
Two captures without it had a device clock reset shortly after opening the port.
A malformed startup line was sometimes skipped. Check for valid frames before
starting the intervention timer. If no bytes arrive, distinguish an open but
silent port from an access-denied error. One hardware isolation check used
an A0-to-GND jumper and coincided with a silent stream. Remove that temporary
jumper before operating the sensors if it is still present.

The serial sketch emits `timestamp_ms`, `readings.S1`, `readings.S4`, and
`raw_readings.S1` through `S4`. The collector folds `raw_readings` into
per-sensor `raw_value` objects and saves only configured S1–S3.
The browser dashboard can display S4 directly. Serial capture currently stores
uncalibrated analog counts alongside invalid Celsius values. Both analog
conversion profiles remain unconfirmed in `config/sensors.yaml` (S2 `ntc_beta`
with null coefficients, S3 `unconfigured`); see `docs/SENSOR_SPECIFICATIONS.md`
for the conversion schema. Using S1 as a reference gives relative agreement rather than an
independent accuracy check. Do not calibrate from clipped ADC readings.

## Measured data

Local capture files are under [data/raw](data/raw). That folder is Git-ignored
apart from its placeholder. Copy observations, experiments, interventions,
and note JSON files when handing off to a different checkout or machine.

| Experiment ID | Recorded frames | Seeed Studio Grove DHT11 results and notes |
| --- | ---: | --- |
| `LIVE_01` | 0 | Empty attempted serial session. Exclude from analysis. |
| `ROOM_PILOT_20261220_151441`, `ROOM_PILOT_20261220_151451` | 1 each | Aborted at device clock reset. Exclude from analysis. |
| `ROOM_PILOT_20261220_151511` | 15 | 30-second open-room baseline, 25.0–25.1 °C, median 25.1 °C. S2 952–1023 counts, with nine clipped at 1023. S3 1020–1023, with two clipped. |
| `BOX_ICE_PILOT_20261220_152801` | 148 | Five-minute cooling pilot. 24.5 °C at start, 24.3 °C just before ice, and 19.2 °C at the end, a 5.1 °C drop from the pre-ice reading. Ice addition estimated at 120 seconds from the user's report. |
| `BOX_RECOVERY_20261220_153434` | 149 | Five-minute recovery continued from the preceding cooling cycle. Ice was already removed at recording start. 17.5 °C initially and 21.6 °C at the end, a 4.1 °C rise. Keep this and the preceding run in the same split. |
| `BOX_ICE_CYCLE_20261220_160411` | 295 | Continuous ten-minute capture, 24.2 °C initially, 23.6 °C minimum, 24.0 °C at the end. Ice was confirmed present. The removal cue went out around 298 seconds, and actual addition and removal times were unconfirmed. Ice and Arduino/sensor were in separate plastic bags. Marked train in the metadata but usable for intervention-aware training only after timing is resolved. |

The CSV schemas use `raw_value`, `temperature_c`, and `valid` on observations
and `initial_source_temp_c` on interventions. Currently `interventions.csv`
has only its header. Pilot timing lives in the accompanying `*.note.json`
files. Unknown actual event times and bottle temperatures were left unknown.
The collector's ambient default is marked as configuration metadata when an
ambient measurement was omitted.

### Later session, December 20, 2026 (16:35 onward)

| Experiment ID | Recorded frames | Seeed Studio Grove DHT11 results and notes |
| --- | ---: | --- |
| `ICE_CYCLE_A_20261220_163526` | 179 | **Exclude.** Ice was placed next to the Seeed Studio Grove Temperature Sensor v1.3 on analog pin A0 by mistake. The DHT11 stayed flat at 24.6 °C. Stopped at ~6 min. |
| `ICE_CYCLE_A2_20261220_164253` | 295 | **Good cycle.** Sensor unbagged, Arduino outside, ice in a sealed bag 3–5 cm from the DHT11, lid closed. Ice placed just before recording started (t≈0, no pre-ice baseline in-run). 24.4 °C → minimum 13.5 °C at ~346 s → 20.0 °C at 588 s. Removal estimated at ~340–350 s from the curve's turning point (cue at 237 s; user replied at 350 s). |

Timing details are in each run's `*.note.json`. `interventions.csv` is still
empty because `intervention_logger add` requires source x/y and source
temperature, which were not measured.

## Physical forecast results

`train_dht11.py` uses the last 30 s of DHT11 readings (relative to the current
reading) plus 10 s and 30 s slopes; no ice timing. It predicts the change at
10, 30 and 60 s. Splits are whole cycles. MAE in °C:

| Train → test | Horizon | Persistence | Linear trend (30 s) | Ridge DHT11 |
| --- | ---: | ---: | ---: | ---: |
| Pilot + recovery → A2 | 10 s | 0.294 | 0.069 | **0.062** |
| | 30 s | 0.864 | 0.189 | **0.194** |
| | 60 s | 1.648 | 0.513 | **0.524** |
| A2 → pilot + recovery | 10 s | 0.170 | 0.055 | **0.049** |
| | 30 s | 0.526 | 0.138 | **0.150** |
| | 60 s | 1.088 | 0.333 | **0.415** |

Ridge beats persistence by 62–79 % in both directions but only ties the
linear-trend extrapolation. One training cycle and one test cycle per side;
setups differ (ice distance, pilot timing approximate). The bagged-sensor cycle
`BOX_ICE_CYCLE_20261220_160411` responds too weakly (0.6 °C) and makes ridge
worse than persistence when used as the test set. Outputs are in
`artifacts/dht11_test_A2/` and `artifacts/dht11_test_pilot/` (ignored by Git).

## Ablation study and model comparison

[ablation_dht11.py](ablation_dht11.py) scores every variant on the same test
windows (60 s history available) in both cycle directions; stochastic models
use 5 seeds; neural models early-stop on a time-blocked validation slice; every
variant gets a 95 % moving-block-bootstrap CI against the linear trend and
persistence (`artifacts/ablation/comparisons.csv`). Mean MAE (°C) over both
directions and all horizons:

| Variant | MAE |
| --- | ---: |
| Persistence | 0.768 |
| Linear trend (28 s slope) | 0.225 |
| Ridge, current features | 0.247 |
| Ridge + absolute temperature | 0.220 |
| Ridge, 58 s history | 0.214 |
| Ridge + ice-present flag | 0.287 |
| MLP (16) / (64,64) / (64,64) blocked early-stop | 0.317 / 0.425 / 0.506 |
| kNN / random forest / gradient boosting / LSTM (32, blocked early-stop) | 0.49 / 0.56 / 0.55 / 0.56 |

Verdicts against the linear trend (per direction pilot→A2 / A2→pilot):
ridge tie / worse; ridge + absolute temp tie / tie; ridge 58 s history tie / tie;
every non-linear model worse in at least one direction. Every ridge variant is
significantly better than persistence in both directions.

Independent review (December 20, 2026) conclusions (addressed: wrong default
test run, final-model overwrite, leaky random early-stopping split, duplicate
10 s slope feature, missing confidence intervals):

- No train/test leakage; windows, offsets, slopes, scalers and baselines are correct.
- Ridge is statistically tied with the linear trend, not better. Plain ridge is
  significantly worse than the trend for A2 → pilot (+0.038 °C, block-bootstrap 95 % CI
  0.019–0.057). The +absolute-temp and 58 s variants have CIs that include zero
  and were chosen after seeing test scores.
- Non-linear models are not underfit (LSTM train MAE is below ridge's); they
  overfit ~200 overlapping windows and cannot extrapolate: 51 % of A2's 60 s
  changes lie outside the pilot training range.
- The ice flag is nearly a run identifier with one cycle per side.

Defensible claim: a single-DHT11 forecast beats persistence by about 3× at 10–60 s;
no learned model yet beats a linear-trend extrapolation.

## Physics-informed models (pinn_dht11.py)

Newton's law of cooling, dT/dt = -k (T - T_env), is the physics one sensor can
enforce. Same windows and cycle-level splits as train_dht11.py; neural models
averaged over 5 seeds. Mean MAE (°C) over both directions and horizons:

| Model | MAE | Note |
| --- | ---: | --- |
| Persistence | 0.765 | |
| Linear trend | 0.216 | |
| Ridge | 0.232 | |
| **Physics only** (one fitted k; T_env = T + slope/k; exponential forecast) | **0.201** | Beats the trend pilot→A2 (-0.029 °C, 95 % CI -0.046 to -0.015; at 60 s -0.077, CI -0.116 to -0.038); tie A2→pilot |
| PINN, lambda 0.1 (network curve + ODE residual loss) | 0.468 | Slightly better than the same network without physics (0.482) |
| PINN, lambda 1 | 0.525 | |
| Physics-structured network (net → T_env, exact solution) | 0.559 | |

Neural variants overfit the ~200 training windows like the other networks.
Whole-cycle fits: time constant 405 s (pilot) and 359 s (A2), about 6–7 min;
effective ice-side temperature 9.4 °C and 6.3 °C (the ice is bagged and the air
mixes, so not 0 °C). The A2 room value (27.1 °C) is poorly constrained because
the run ends mid-recovery. Outputs in `artifacts/pinn/`.

A spatial PINN (2-D heat equation) needs at least three or four working,
calibrated sensors at measured positions plus the ice position; see the next
work list.

## Next work

Updated priority after the A2 result: record one or two more cycles with the
A2 setup and confirmed add/remove times, then add an ice-present / time-since-event
feature to `train_dht11.py`. That is the most likely way to beat the linear trend.
The older list follows.

1. Confirm the real add and remove times from the last cycle if the user knows
   them. Capture fresh independent ice cycles with the same sensor position,
   each beginning near room temperature. Record one minute before adding ice,
   four minutes with ice, and five minutes after removal in a single run.
   Capture the actual event times and physical positions. Record source initial
   temperature only if it is measured. An ice-present flag and event age can
   support a DHT11-only model even when the exact ice temperature is unavailable.
2. Make an explicit single-input profile for the Seeed Studio Grove DHT11 on
   digital pin 2. Keep capturing analog raw data. Existing measured metadata
   marks all three configured channels as inputs, and the regular training
   windows require valid Celsius for all chosen channels. Use a profile for
   future runs or a derived training dataset for existing runs. Keep the
   original measurements and their metadata intact.
3. For a first physical forecast, use two independent cycles for training and
   a third for held-out evaluation. Compare 10-, 30-, and 60-second errors
   against persistence using MAE and RMSE. Keep all segments of any single ice
   cycle in the same split. If event timestamps remain unknown, train a
   temperature-history-only baseline and disclose that feature choice.
4. If the team wants spatial forecasting, first stabilize S2 and S3 and verify
   their conversions, or commission another working digital temperature channel.
   Use measured coordinates, and evaluate at held-out sensor locations rather
   than treating interpolated heatmaps as physical truth.

## Workspace and verification

Work is on branch `physical-dht11-forecast`, merged with `main` commit 2ab4a98
(repo owner's three-sensor Mega rewrite). Conflicting shared files use main's
version; this branch adds on top: Windows file locking in `collection/storage.py`
(main used Unix-only `fcntl`), the four-channel firmware format and `--no-reset`
in `collection/serial_reader.py` (with tests), plus the DHT11 forecast scripts,
browser dashboard and this handoff. Full suite: 108 tests pass on Windows.
Review `git status` before editing or staging. In a sandbox
that reports dubious Git ownership, use
`git -c safe.directory=E:/wkspc/hackathon/microweather status`.

The mock demo saved 12 simulated experiments (8 train, 2 validation, 2 test)
and trained ridge on 1,096 windows. [Forecast HTML](artifacts/forecast.html)
and [metrics](artifacts/metrics.csv) are local ignored artifacts. The mock
dashboard flow, CSV replay, held-out reconstruction display, and both JSON
and diagnostic CSV parsing for the browser dashboard were exercised. The
four-channel firmware was verified on hardware by inspecting real serial frames.
A full current test suite was not run.
