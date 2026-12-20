"""Read newline-delimited sensor JSON; never substitute simulated values."""

import argparse
from dataclasses import asdict, replace
import json
import logging
import math
import time

import serial

from collection.storage import ExperimentStore, _timestamp
from core.config import load_environment, load_hardware_config, load_sensors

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
    return _timestamp(packet["timestamp_ms"]), packet["readings"]


def collect_serial(port, output, experiment_id, *, baud=None, duration_s=None, split="train",
                   environment=None, sensors=None, hardware=None, colocated=False):
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s <= 0):
        raise ValueError("duration_s must be positive and finite")
    hardware = hardware if hardware is not None else load_hardware_config()
    environment = environment or replace(load_environment(), sampling_interval_s=float(hardware["sampling_interval_s"]))
    sensors = sensors if sensors is not None else load_sensors()
    baud = hardware["serial_baud"] if baud is None else baud
    if isinstance(baud, bool) or not isinstance(baud, int) or baud <= 0:
        raise ValueError("baud must be a positive integer")
    if colocated and split != "calibration":
        raise ValueError("Co-located collection must use split='calibration'")
    store = ExperimentStore(output, sensors, hardware=hardware)
    store.start_experiment(
        experiment_id,
        data_origin="measured",
        ambient_temp_c=environment.ambient_temp_c,
        sampling_interval_s=environment.sampling_interval_s,
        split=split,
        configuration={"environment": asdict(environment), "serial_port": port, "baud": baud,
                       "sensors_colocated": bool(colocated)},
    )
    started = time.monotonic()
    first_device_ms = None
    first_elapsed_ms = 0
    previous_device_ms = None
    pending = b""
    discarding = False
    frames = 0
    with serial.Serial(port=port, baudrate=baud, timeout=1.0) as connection:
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
    return {"experiment_id": experiment_id, "frames": frames, "data_origin": "measured", "output": str(store.root)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="For example /dev/cu.usbmodem1101")
    parser.add_argument("--baud", type=int, default=None)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--duration", type=float, default=None, help="Stop after this many seconds; otherwise Ctrl+C")
    parser.add_argument("--output", default=None)
    parser.add_argument("--sensors-config", help="Sensor types, conversions, positions and offsets YAML")
    parser.add_argument("--hardware-config", help="Mega hardware/serial configuration YAML")
    parser.add_argument("--colocated", action="store_true", help="Declare probes co-located for relative calibration; requires --split calibration")
    parser.add_argument("--split", choices=["train", "validation", "test", "calibration"], default="train")
    args = parser.parse_args()
    hardware = load_hardware_config(args.hardware_config)
    sensors = load_sensors(args.sensors_config)
    baud = args.baud if args.baud is not None else int(hardware["serial_baud"])
    output = args.output or hardware["default_data_directory"]
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        result = collect_serial(args.port, output, args.experiment_id, baud=baud, duration_s=args.duration,
                                split=args.split, sensors=sensors, hardware=hardware, colocated=args.colocated)
    except KeyboardInterrupt:
        print("Collection stopped; completed CSV rows are saved.")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
