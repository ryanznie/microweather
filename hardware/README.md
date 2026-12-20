# Arduino acquisition: identify the sensor before wiring

The sensor model is currently unknown. Do not wire a guessed pinout or upload
model-specific firmware. DS18B20, DHT22, and analog thermistors require different
wiring, libraries and conversion procedures. `sensors.ino` will be added after the
part number, sensor count, supply voltage and connection type are confirmed.

## Shared serial contract

- Arduino Uno, USB serial, **115200 baud**, one UTF-8 JSON object per line.
- Emit a complete snapshot every **2 seconds**, after real conversions finish.
- Use `millis()` for `timestamp_ms` and keep it increasing during a run.
- IDs match `config/sensors.yaml`; omit a failed probe or emit `null`. Never
  substitute a temperature for a failed read. A healthy example frame is:

```json
{"timestamp_ms":2000,"readings":{"S1":22.1,"S2":22.0,"S3":21.9,"S4":22.0}}
```

The example describes the protocol; it is not a device measurement. Boot messages
and malformed frames are skipped with a warning. Partial lines are buffered.
Out-of-range, missing and non-finite probe readings are persisted as invalid NaNs.
Configured `offset_c` is an additive correction in °C; calibrate it as reference
temperature minus that probe's reading.

The collector anchors device uptime to the UTC experiment start clock when the
first valid frame arrives. Dashboard/CLI interventions use elapsed time from that
same start. A reset or wrapped device clock requires a new experiment ID; packets
with repeated or backwards timestamps are rejected. A run is much shorter than
the Uno's approximately 49-day `millis()` wrap period.

```bash
uv run python -m collection.serial_reader --port /dev/cu.usbmodem1101 \
  --experiment-id E01 --duration 600 --split calibration --output data/raw

uv run python -m collection.intervention_logger add warm-left \
  --experiment-id E02 --x-cm 8 --y-cm 15 --source-temp-c 42 --output data/raw

uv run python -m collection.intervention_logger remove warm-left \
  --experiment-id E02 --output data/raw
```

Select the actual port (e.g. with `uv run python -m serial.tools.list_ports`).
The collector closes the port on exit, and completed CSV rows remain on disk.
Choose a fresh experiment ID every time; metadata cannot be overwritten.

## Physical setup

1. Build the 40 × 30 × 20 cm chamber; seal bottles to contain water.
2. Co-locate the sensors for 10 minutes and estimate relative offsets before
   placing them at 10 cm height. Relative calibration does not establish absolute
   temperature accuracy.
3. Mount S1=(8,24), S2=(8,6), S3=(32,24), S4=(32,6) cm. The coordinate origin is
   the bottom left when viewing the chamber from above.
4. If available, enable S5=(20,15) as `validation` and S6 outside the chamber as
   `ambient`. Keep S5 excluded from reconstruction and parameter fitting.
5. Introduce a sealed warm bottle at (8,15) cm, then verify a measurable response
   before committing to the full experiment schedule. Record actual intervention
   time and source temperature. The bottles cool/warm over time; the simple
   simulator's fixed-temperature source is an approximation.

Use only measured experiments to make physical accuracy claims. Accelerated mock
data use a simulation clock and must not be mixed with wall-clock interventions.
