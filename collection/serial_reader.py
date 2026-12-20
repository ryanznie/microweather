"""Read newline-delimited sensor JSON; never substitute simulated values."""

import argparse
from dataclasses import asdict, replace
import json
import logging
import math
import time

import serial

from collection.storage import ExperimentStore, _timestamp
from core.config import load_environment, load_sensors

LOGGER = logging.getLogger(__name__)


def parse_serial_line(line):
    """Return (device uptime in ms, readings) or reject a malformed frame.

    Temperature validity is evaluated by ExperimentStore so failed probes still
    produce explicit invalid rows rather than disappearing from the dataset.
    """
    try:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        packet = json.loads(line)
    except (ValueError, UnicodeDecodeError, TypeError) as exc:
        raise ValueError("Expected one UTF-8 JSON object per line") from exc
    if not isinstance(packet, dict) or "timestamp_ms" not in packet or not isinstance(packet.get("readings"), dict):
        raise ValueError("Frame needs timestamp_ms and a readings object")
    readings = packet["readings"]
    raw_readings = packet.get("raw_readings", {})
    if not isinstance(raw_readings, dict):
        raise ValueError("raw_readings must be an object")
    for sensor_id, raw_value in raw_readings.items():
        value = readings.get(sensor_id)
        reading = value if isinstance(value, dict) else {"temperature_c": value}
        readings[sensor_id] = {**reading, "raw_value": raw_value}
    return _timestamp(packet["timestamp_ms"]), readings


def collect_serial(
    port, output, experiment_id, *, baud=115200, duration_s=None, split="train",
    environment=None, sensors=None, ambient_temp_c=None, water_volume_ml=None, reset_on_open=True,
):
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s <= 0):
        raise ValueError("duration_s must be positive and finite")
    environment = environment or load_environment()
    ambient_source = "configuration_default" if ambient_temp_c is None else "provided"
    if ambient_temp_c is not None:
        environment = replace(environment, ambient_temp_c=ambient_temp_c)
    sensors = sensors if sensors is not None else load_sensors()
    store = ExperimentStore(output, sensors)
    unconverted = [
        sensor.sensor_id
        for sensor in store.sensors
        if sensor.sensor_type == "analog_ntc" and sensor.analog_conversion is None
    ]
    if unconverted:
        LOGGER.warning("ADC readings will be saved without Celsius conversion for %s", ", ".join(unconverted))
    first_device_ms = None
    first_elapsed_ms = 0
    previous_device_ms = None
    pending = b""
    discarding = False
    frames = 0
    connection = serial.Serial(port=port if reset_on_open else None, baudrate=baud, timeout=1.0)
    if not reset_on_open:
        connection.port = port
        connection.dtr = False
        connection.rts = False
    with connection:
        store.start_experiment(
            experiment_id,
            data_origin="measured",
            ambient_temp_c=environment.ambient_temp_c,
            sampling_interval_s=environment.sampling_interval_s,
            water_volume_ml=water_volume_ml,
            split=split,
            configuration={
                "environment": asdict(environment),
                "serial_port": port,
                "baud": baud,
                "ambient_temp_source": ambient_source,
            },
        )
        started = time.monotonic()
        while duration_s is None or time.monotonic() - started < duration_s:
            chunk = connection.read_until(b"\n", size=4096)
            if not chunk:
                continue
            if discarding:
                if chunk.endswith(b"\n"):
                    discarding = False
                continue
            pending += chunk
            if len(pending) > 8192:
                LOGGER.warning("Discarded an oversized serial frame")
                pending = b""
                discarding = not chunk.endswith(b"\n")
                continue
            if not pending.endswith(b"\n"):
                continue
            line, pending = pending, b""
            try:
                device_ms, readings = parse_serial_line(line)
                if previous_device_ms is not None and device_ms < previous_device_ms:
                    raise RuntimeError("Device clock reset; restart collection with a new experiment ID")
                if previous_device_ms is not None and device_ms == previous_device_ms:
                    raise ValueError("Duplicate device timestamp")
                if first_device_ms is None:
                    first_device_ms = device_ms
                    first_elapsed_ms = store.elapsed_timestamp_ms(experiment_id)
                experiment_ms = first_elapsed_ms + device_ms - first_device_ms
                store.append_observations(experiment_id, experiment_ms, readings)
                previous_device_ms = device_ms
                frames += 1
            except ValueError as exc:
                LOGGER.warning("Skipped serial frame: %s", exc)
    if not frames:
        LOGGER.warning("No valid serial frames arrived on %s at %s baud", port, baud)
    return {"experiment_id": experiment_id, "frames": frames, "data_origin": "measured", "output": str(store.root)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="For example COM6 or /dev/cu.usbmodem1101")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--duration", type=float, default=None, help="Stop after this many seconds; otherwise Ctrl+C")
    parser.add_argument("--output", default="data/raw")
    parser.add_argument("--split", choices=["train", "validation", "test", "calibration"], default="train")
    parser.add_argument("--sensors", help="Path to the sensor geometry and calibration YAML")
    parser.add_argument("--environment", help="Path to the chamber environment YAML")
    parser.add_argument("--ambient-temp-c", type=float, help="Record the measured ambient temperature in Celsius")
    parser.add_argument("--water-volume-ml", type=float, help="Record the bottle's water volume")
    parser.add_argument("--no-reset", action="store_true", help="Open the port without asserting DTR or RTS")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        result = collect_serial(
            args.port, args.output, args.experiment_id,
            baud=args.baud, duration_s=args.duration, split=args.split,
            environment=load_environment(args.environment), sensors=load_sensors(args.sensors),
            ambient_temp_c=args.ambient_temp_c, water_volume_ml=args.water_volume_ml,
            reset_on_open=not args.no_reset,
        )
    except KeyboardInterrupt:
        print("Collection stopped; completed CSV rows are saved.")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
