"""Estimate additive offsets from a measured co-location run."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import yaml

from core.config import ROOT, Sensor, load_sensors


def _number(value):
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def estimate_offsets(data_dir, experiment_id, sensors, reference_id):
    """Match each sensor to the reference at the same recorded timestamps."""
    data_dir = Path(data_dir)
    with (data_dir / "experiments.csv").open(encoding="utf-8", newline="") as handle:
        experiment = next((row for row in csv.DictReader(handle) if row["experiment_id"] == experiment_id), None)
    if experiment is None:
        raise ValueError(f"Unknown calibration experiment: {experiment_id}")
    metadata = json.loads(experiment["configuration"])
    if metadata["data_origin"] != "measured" or experiment["split"] != "calibration":
        raise ValueError("Choose a measured experiment collected with --split calibration")

    configured = {sensor.sensor_id: sensor for sensor in sensors if sensor.enabled}
    recorded = {item["sensor_id"]: Sensor(**item) for item in metadata["sensors"]}
    if reference_id not in configured or not configured.keys() <= recorded.keys():
        raise ValueError("The reference and configured sensors must belong to the calibration run")
    for sensor_id, sensor in configured.items():
        original = recorded[sensor_id]
        if original.pin is not None and (sensor.pin, sensor.sensor_type) != (original.pin, original.sensor_type):
            raise ValueError(f"The hardware configuration changed for {sensor_id}")
        if sensor.sensor_type == "analog_ntc" and sensor.analog_conversion is None:
            raise ValueError(f"Configure the analog conversion for {sensor_id} before calculating offsets")

    temperatures = {sensor_id: {} for sensor_id in configured}
    with (data_dir / "observations.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sensor_id = row["sensor_id"]
            if row["experiment_id"] != experiment_id or sensor_id not in configured:
                continue
            raw_value = _number(row.get("raw_value"))
            valid = row["valid"].lower() == "true"
            conversion = configured[sensor_id].analog_conversion
            if conversion is not None and raw_value is not None:
                temperature = conversion.temperature_from_adc(raw_value)
            elif valid:
                corrected = _number(row["temperature_c"])
                temperature = None if corrected is None else corrected - recorded[sensor_id].offset_c
            else:
                temperature = None
            if temperature is not None and -40.0 <= temperature <= 100.0:
                temperatures[sensor_id][int(row["timestamp_ms"])] = temperature

    reference = temperatures[reference_id]
    reference_offset = configured[reference_id].offset_c
    offsets = {}
    for sensor_id, samples in temperatures.items():
        differences = [
            reference[timestamp] + reference_offset - value
            for timestamp, value in samples.items()
            if timestamp in reference
        ]
        if not differences:
            raise ValueError(f"No valid readings for {sensor_id} paired with {reference_id}")
        offsets[sensor_id] = round(median(differences), 4)
    return offsets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--reference-sensor", required=True)
    parser.add_argument("--sensors", type=Path, default=ROOT / "config/sensors.yaml")
    parser.add_argument("--output", type=Path, help="Write a new sensor YAML file. Defaults to stdout.")
    args = parser.parse_args()
    try:
        offsets = estimate_offsets(args.data_dir, args.experiment_id, load_sensors(args.sensors), args.reference_sensor)
        configuration = yaml.safe_load(args.sensors.read_text(encoding="utf-8"))
        for row in configuration["sensors"]:
            if row["sensor_id"] in offsets:
                row["offset_c"] = offsets[row["sensor_id"]]
        result = yaml.safe_dump(configuration, sort_keys=False)
        if args.output is None:
            print(result, end="")
        else:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(result)
            print(f"Saved calibrated sensor configuration to {args.output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
