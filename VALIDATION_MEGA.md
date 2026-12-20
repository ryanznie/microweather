# Mega 2560 / three-sensor verification — 20 December 2026

The chamber has not been built. The user reports the Mega/breadboard assembled;
this session did not find a Mega USB serial port, did not flash firmware, and did
not collect physical measurements. Test fixtures and mock benchmarks below are
software checks, not evidence of hardware accuracy.

## Executed checks

- `uv run --extra neural pytest -q`: **105 passed**.
- Fake serial transport exercised the actual S1/D2, S2/A0, S3/A1 configuration.
  It verified v2 CSV rows, original raw values, confirmed DHT11 conversion,
  unconfirmed analog conversion remaining invalid, and immutable metadata.
- Invalid readings, partial frames, duplicate/device-reset timestamps, additive
  offsets applied exactly once, and source-temperature alias conflicts are tested.
- Calibration tests verify declared co-location, ten-minute paired coverage,
  calibration-only splits, raw conversion confirmation, relative offset math and
  rejection of stale/mismatched/mock reports when applying hardware offsets.
- Calibration CLI smoke used mock-origin fixtures and produced a YAML report;
  no physical sensor configuration was changed by that smoke run.
- Three-sensor mock acquisition, mock ridge training and evaluation completed.
- Dashboard tests exercise three sensors, interventions, forecasts, raw display
  while physical geometry is pending, and read-only legacy four-sensor playback.
- Legacy CSV readers and copy-migration preserve original source file bytes.
- Physics stability/conservation, nonmutating forecasts, causal feature windows,
  whole-experiment splits and held-out sensor exclusion remain tested.
- Existing CNN tests pass; the field surrogate's interface is unchanged. No new
  physical CNN performance or new chamber validation is claimed.

## Mock sensor benchmark

The default seed-42 generator ran 12 independent 360-second experiments with
three configured sensors: eight train, two validation, two test. Test rows below
contain 168 sensor predictions per model/horizon; all values are **mock**.

| Model | 10 s test MAE | 30 s test MAE | 60 s test MAE |
| --- | ---: | ---: | ---: |
| Persistence | 0.042°C | 0.096°C | 0.187°C |
| Configured physics | 0.051°C | 0.119°C | 0.191°C |
| Ridge | 0.033°C | 0.082°C | 0.159°C |

The historical four-sensor benchmark is preserved in `VALIDATION.md`. Neither
table establishes performance on heterogeneous physical probes.

## Hardware and scientific work still pending

- Identify the Grove analog revision and confirm its thermistor/divider values.
- Confirm the pictured Keyes board's exact thermistor and divider constants.
- Connect a USB data cable, select the actual Mega port, and compile/verify/upload
  `hardware/sensors.ino` in Arduino IDE with the documented Adafruit DHT library.
  No Arduino compiler was available in this session; firmware remains uncompiled
  and unflashed here.
- Check raw readings together on the bench. After confirming analog formulas,
  collect a fresh declared ten-minute co-located calibration run.
- Build the chamber, record actual dimensions/positions and confirm geometry in
  YAML; then perform the warm-source pilot and held-out physical experiments.
- Measure ADC reference voltage if selecting a voltage-based sensor conversion.

Physical modeling rejects explicitly unconfirmed sensor positions. Co-located
relative calibration can run before mounting because its purpose is sensor bias,
not spatial reconstruction. Three heterogeneous probes cannot establish a true
32×32 physical temperature field; interpolation is always an estimate.
