# Arduino Mega 2560 and three sensors

Open [sensors.ino](sensors/sensors.ino) in Arduino IDE. Select **Arduino Mega or
Mega 2560**, **ATmega2560**, and the board's serial port. Install **DHT sensor
library** by Adafruit and its **Adafruit Unified Sensor** dependency through
Library Manager. The assembled board was detected on **COM6** in Windows. Check
the assigned port after reconnecting it. Upload the sketch through the IDE and
close Serial Monitor before starting the Python collector.

| ID | Module | Signal | Raw value |
| --- | --- | --- | --- |
| S1 | Grove DHT11 | D2 | Uncorrected °C reported by the module |
| S2 | Grove analog temperature | A0 | ADC counts |
| S3 | Red analog temperature | A1 | ADC counts |

## Serial and conversion

The sketch sends one newline-delimited JSON object about every two seconds at
**115200 baud**. This example illustrates the format.

```json
{"timestamp_ms":2000,"readings":{"S1":22.0},"raw_readings":{"S1":22.0,"S2":500,"S3":615}}
```

The collector uses the sensor IDs in [sensors.yaml](../config/sensors.yaml).
For the DHT11 it takes the reported Celsius value. For analog modules it
converts the ADC count using the per-channel YAML thermistor configuration.
Each sensor's `offset_c` is added after conversion. The calibration reference is
a separate choice from conversion. ADC counts are retained when conversion is
pending or a temperature is invalid. A DHT11 read failure produces `null`.

For each thermistor, confirm the exact module model or revision, nominal NTC
resistance, beta coefficient, fixed series resistor, and which side of the
divider the NTC occupies. Populate `thermistor` with `beta_k`,
`nominal_resistance_ohm`, `series_resistance_ohm`, and `ntc_to_ground`.
Optional settings are `nominal_temp_c` (default 25 °C) and `adc_max` (default 1023).
Use `ntc_to_ground: true` when the NTC is connected to ground, or `false` when it
is connected to the supply. The conversion assumes the divider supply and ADC
reference use the same voltage. Both profiles start unset pending confirmation.

The collector anchors device uptime to the experiment clock on the first
frame. Observations and interventions use experiment-relative milliseconds.
A board reset ends the run. Use a fresh experiment ID when restarting.

### When the analog board specifications are unavailable

Use a reference thermometer and two stable air temperatures that bracket the
planned run. Keep the two analog modules next to the reference and collect several
samples at each plateau. Record the reference temperature and the median raw ADC
count for each module at each plateau.

In the sensor YAML, leave `thermistor` unset and add `adc_calibration` with keys
`adc_1`, `temperature_1_c`, `adc_2`, and `temperature_2_c`. Use each sensor's own
paired values. The collector interpolates between those points and retains raw
counts outside the calibrated range. This is a local approximation. A third
reference point inside the range can check its error.

## Co-location and first run

1. Co-locate the three probes for 10 minutes after filling in the conversion
   profiles. Record a calibration run with `--split calibration`. Enter the
   ambient temperature measured during the run.

   ```powershell
   $ambientC = Read-Host "Measured ambient temperature in Celsius"
   uv run python -m collection.serial_reader --port COM6 --experiment-id CAL01 --duration 600 --split calibration --ambient-temp-c $ambientC
   ```

2. Calculate relative offsets from the co-located run. S1 is a convenient relative
   reference after its readings are confirmed. For absolute calibration, use
   a reference thermometer.

   ```powershell
   uv run python -m collection.calibrate_sensors --experiment-id CAL01 --reference-sensor S1 --output config/sensors.calibrated.yaml
   ```

3. Build the **40 × 30 × 20 cm** chamber and mount the probes **10 cm** above
   the floor. In `config/sensors.calibrated.yaml`, enter each measured `x_cm`,
   `y_cm`, and `z_cm`. The defaults (8,24), (8,6), and (32,24) cm are provisional.
   Use the lower-left corner in the top view as the coordinate origin.
4. Collect E01 with a fresh ID and pass `--sensors config/sensors.calibrated.yaml`
   to the collector. For warm
   or cold runs, record the actual source locations, starting bottle temperatures,
   and water volume. The dashboard and the CLI both log interventions.

   ```powershell
   uv run python -m collection.intervention_logger add warm-left --experiment-id E02 --x-cm 8 --y-cm 15 --initial-source-temp-c 42
   uv run python -m collection.intervention_logger remove warm-left --experiment-id E02
   ```

   The coordinates and temperature in the CLI example are illustrative. Use your
   measured values and an experiment ID for an active run. For a removal-only
   run that starts with a source present, log the initial source with
   `--timestamp-ms 0`, then log the removal at the time it occurs.
   Use **Recorded / live CSV** in the dashboard to see the readings.
