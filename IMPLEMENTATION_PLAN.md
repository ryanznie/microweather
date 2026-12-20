# MicroWeather — Mega 2560 / three-sensor implementation plan

## Current scope

Keep the working simulator, dashboard, forecasting interfaces and experiment-split
checks. Adapt acquisition to the user's assembled Arduino Mega 2560 and three
heterogeneous sensors: S1 Grove DHT11 on D2, S2 Grove analog temperature on A0,
S3 Keyes analog thermistor board on A1 (exact part/thermistor constants pending).
The user's photo shows an additional unused 3-pin DHT11; it is not a fourth input.
The chamber is not built yet; start with a bench check and co-located sensors.
Physical operation is user-reported;
no measurements have been captured or electrical validation claimed by this work.

## Shared contracts (schema version 2)

- `observations.csv`: `experiment_id,timestamp_ms,sensor_id,raw_value,temperature_c,valid`.
- `interventions.csv`: `experiment_id,timestamp_ms,event,source_id,x_cm,y_cm,initial_source_temp_c`.
- `experiments.csv` retains its existing columns. Its configuration JSON snapshots
  schema version, hardware, sensor types/pins, conversion parameters, additive
  calibration offsets, coordinates/status, chamber dimensions and provenance.
- Raw values are never overwritten by Celsius conversion or offset correction.
  DHT11 raw temperature is in Celsius; analog raw readings are ADC counts. Missing
  or unconvertible measurements keep their raw value and have invalid/NaN Celsius.
- Serial remains newline-delimited JSON at 115200 baud, every two seconds:
  `{"timestamp_ms":2000,"readings":{"S1":{"raw_value":22,"valid":true},"S2":{"raw_value":512},"S3":{"raw_value":498}}}`.
  Host conversion is authoritative for analog raw values. An unconfirmed analog
  formula must not produce a plausible-looking Celsius reading.
- `Sensor` retains old constructor fields and adds sensor_type, pin, z_cm,
  coordinates_confirmed, conversion (a mapping). Offset remains additive.
- `collection.conversion.convert_raw(sensor, raw_value)` returns uncorrected °C
  or raises ValueError for missing/unconfirmed/invalid conversion. Supported
  formulas: Celsius passthrough, configured NTC beta divider, configured linear
  voltage sensor. `offset_c` is applied once, in storage.
- Storage `append_observations` supports old Celsius scalar packets and explicit
  new raw packets, preserving missing raw as missing. Mock mode remains functional
  with explicitly simulated Celsius rather than guessed ADC hardware output.
- Storage `log_intervention(..., initial_source_temp_c=...)` is canonical; accept
  legacy `source_temp_c` as a backward-compatible keyword, reject disagreements.
- Legacy CSV readers normalize schemas in memory via core/schema.py. Never invent
  raw values for old files. New default collection goes to data/raw/mega2560;
  legacy data/raw files are left untouched. Explicit migration copies to a new
  directory and retains experiment provenance if needed.
- Coordinate convention stays cm from the lower-left, arrays [y,x], field 32×32,
  chamber footprint 40×30 cm, sensor height 10 cm. Current x/y positions are mock
  placeholders; physical field inference/training must require confirmed geometry.
- Source dataclass and HeatSimulator API stay unchanged; only event-table naming
  changes. Model sensor histories now have 15×3 inputs and 3×3 horizon outputs.

## Parallel work and incremental delivery

1. Acquisition: version-2 raw-preserving storage, serial validation/metadata,
   intervention logging, schema migration and compatibility tests.
2. Sensor calibration/hardware: verify manufacturer evidence, implement configured
   conversion functions, co-located relative offset calibration with YAML output,
   and Mega firmware emitting actual DHT11 temperature plus raw A0/A1 counts.
3. Physics/model integration: keep stable physical simulation, adapt schema readers,
   remove four-sensor assumptions, preserve experiment splits and causal features,
   and reject physical modeling with unconfirmed geometry.
4. Parent integration: config, dashboard provenance/raw display, stale model/session
   detection, updated setup instructions, end-to-end tests and smoke runs.

## Physical phases (user executes while software proceeds)

1. Environment (30 min): chamber, exact coordinates, sealed bottles, serial feed.
2. Calibration/pilot (30 min): confirm analog modules/formulas; co-locate all probes
   for 10 minutes, compute relative offsets, mount at 10 cm, verify a warm response.
3. Collection/modeling (150 min): independent ambient/heating/cooling/removal/moved
   and simultaneous-source runs. Assign train/validation/test by run before fitting.
4. Transfer (90 min): fit effective physics rates only on measured training runs;
   compare 10/30/60 s forecasts. Residual correction is optional.
5. Evaluation (90 min): measured held-out MAE/RMSE against persistence/physics;
   withhold one of the three sensors from spatial reconstruction.
6. Demo (60 min): repeatable physical intervention, forecasts, measured comparison,
   presentation with methodology and limits. These phases total 7.5 hours.

## Missing confirmations / deliberate limits

- Grove analog board revision and thermistor/divider constants.
- Exact red module part number and transfer function; color is insufficient.
- Measured x/y positions for all sensors and actual bottle positions.
- ADC reference voltage if a voltage-based analog model is selected; actual USB
  port and Arduino library installation are machine-specific.
- Hardware confirmation does not establish Celsius conversion or sensor accuracy.
  DHT11 resolution/lag differs from analog probes. Offsets correct relative bias,
  not sensitivity, response time or absolute accuracy. Three probes provide sparse
  coverage; interpolation is never physical field ground truth. The diffusion
  model omits convection, buoyancy, vertical gradients and source-bottle cooling.
