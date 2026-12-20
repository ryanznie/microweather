# Arduino Mega 2560: bench check before chamber construction

The user reports the Mega and breadboard assembled. The chamber has not been
built yet. First inspect the serial feed on the bench; confirm the analog sensor
formulas before collecting a fresh co-located offset-calibration run. Current x/y
coordinates in YAML are mock placeholders, not measured placements.

## Sensor map

| ID | User's module | Mega signal | Raw value |
| --- | --- | --- | --- |
| S1 | Grove DHT11 temperature/humidity (photo #4) | D2 | Native DHT temperature, °C |
| S2 | Grove analog temperature thermistor (photo #3) | A0 | ADC count, 0–1023 |
| S3 | Red Keyes analog thermistor/comparator module (photo #2) | A1 from the module's **A0/AO** output | ADC count, 0–1023 |

The red module's D0/DO output is a comparator threshold, not an analog
temperature. It is not used. The separate three-pin DHT11 module in the photo
(#1) is a spare and is not a fourth configured sensor. This map records the
user's reported connections; this software has not electrically tested them.

Grove analog revision and the red board's thermistor/divider constants remain
unconfirmed. Raw acquisition works without those constants. Their Celsius
temperatures intentionally remain invalid until `config/sensors.yaml` contains
confirmed formulas. The manufacturer evidence and formulas are in
[SENSOR_SPECIFICATIONS.md](../docs/SENSOR_SPECIFICATIONS.md).

## Firmware

`hardware/sensors.ino` targets **Arduino Mega or Mega 2560 / ATmega2560**. It uses
the **DHT sensor library by Adafruit**, with its Library Manager dependencies,
and explicitly selects DHT11. It reads D2, A0 and A1 every two seconds and emits
NDJSON at 115200 baud. It does not convert the analog readings or apply offsets.

In Arduino IDE, create a sketch named **sensors**, paste the contents of
`hardware/sensors.ino`, install the Adafruit DHT library, select the Mega board
and actual USB port, and verify/compile before uploading. This repository's
firmware has not been compiled with an Arduino toolchain or flashed to hardware
in this session; `arduino-cli` was not installed on the host.

The Mega ADC is used in its default 10-bit mode. Do not add
`analogReadResolution()` calls intended for newer board families. The YAML
records a nominal 5 V board supply separately from the measured ADC reference;
do not use the nominal voltage as a measured reference for voltage conversions.

## Bench capture

Close Arduino Serial Monitor before starting Python, so only one application
owns the USB port. Discover the actual port:

```bash
uv run python -m serial.tools.list_ports
uv run python -m collection.serial_reader --port /dev/cu.usbmodemXXXX \
  --experiment-id BENCH01 --duration 60 --split calibration
```

The new default output folder is `data/raw/mega2560`. Existing legacy recordings
are left untouched. A protocol example, not a physical measurement:

```json
{"timestamp_ms":2000,"readings":{"S1":{"raw_value":22,"valid":true},"S2":{"raw_value":512,"valid":true},"S3":{"raw_value":498,"valid":true}}}
```

The firmware's `valid` flag describes whether a raw read succeeded. Python also
requires a confirmed conversion and an in-range Celsius value before the stored
observation is valid for temperature modeling. Thus an analog raw count can be
present while `temperature_c` is NaN and `valid` is false. Raw counts survive
conversion failures. DHT11 failed reads emit null rather than a substitute value.

The collector anchors device uptime to the experiment's UTC start. Intervention
timestamps use that same clock. Boot noise/partial lines are handled; a device
clock reset requires a new experiment ID. Hardware and conversion configuration
are snapshotted in experiment metadata and remain immutable.

## Ten-minute relative calibration

1. Confirm both analog formulas in YAML using the exact module revision/parts
   and divider arrangement. Confirm the ADC reference/supply relationship.
2. Co-locate all three sensors on the bench, away from bottles, direct touch and
   strong drafts. No chamber coordinates are needed for this step.
3. Start a **fresh** run after updating conversion configuration. Old run metadata
   retains its original unconfirmed formulas; this tool does not reinterpret it.
4. Collect slightly longer than ten minutes, explicitly declaring co-location:

```bash
uv run python -m collection.serial_reader --port /dev/cu.usbmodemXXXX \
  --experiment-id CAL01 --duration 620 --split calibration --colocated
uv run python -m collection.calibrate_sensors --experiment-id CAL01 --reference S1
```

The report is `artifacts/sensor_calibration.yaml`. It requires at least ten
minutes of common valid readings and 80% paired sample coverage. It accepts only
declared co-located experiments in the `calibration` split; validation/test runs
cannot fit offsets. It accounts for any offsets already applied during capture:

```text
recommended_offset = recorded_offset + mean(reference_corrected - sensor_corrected)
```

Review the report. To apply measured recommendations to a sensor YAML:

```bash
uv run python -m collection.calibrate_sensors --experiment-id CAL01 --reference S1 \
  --apply-to config/sensors.yaml
```

Application checks sensor identity, conversion parameters and the original
offsets, and refuses mock reports or implausibly large corrections. This is
relative alignment: the DHT11's published ±2°C accuracy and 1°C sensitivity do
not make it an absolute reference. Offsets do not correct response lag or slopes.

## Then build the chamber

Build the 40 × 30 × 20 cm chamber and mount all probes at 10 cm height. Measure
their x/y positions from the lower-left in top view, update YAML and set
`coordinates_confirmed: true`. Record actual bottle positions and initial source
temperatures. Verify a measurable warm response before the full experiment plan.
Three heterogeneous sensors provide sparse coverage; keep measured results
separate from mock/simulated data, and never label interpolated fields as truth.
