"""Estimate relative offsets from a declared co-located calibration experiment.

The CSV Celsius values already contain their recorded offsets. The recommendation
adds only the remaining relative bias to each original offset. This does not
establish absolute accuracy, sensitivity, or equal response times.
"""

import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import yaml

from collection.conversion import validate_conversion
from core.config import Sensor
from core.schema import normalize_observations


def _config(value):
    return json.loads(value) if isinstance(value, str) else value


def _identity(sensor):
    return {"sensor_type": sensor.sensor_type, "pin": sensor.pin, "conversion": sensor.conversion}


def calibrate_offsets(observations, experiments, experiment_id, *, reference_sensor_id=None,
                      min_duration_s=600.0, min_pairs=30):
    """Return a provenance-bearing YAML-ready relative calibration report.

    Only split='calibration' is accepted. Sensor positions need not be confirmed:
    this bench procedure must happen before mounting the probes in the chamber.
    The caller must explicitly record `sensors_colocated: true` in experiment
    configuration rather than infer co-location from matching temperatures.
    """
    if not math.isfinite(min_duration_s) or min_duration_s <= 0 or min_pairs < 2:
        raise ValueError("min_duration_s must be positive and min_pairs >= 2")
    selected = experiments.loc[experiments.experiment_id.astype(str) == str(experiment_id)]
    if len(selected) != 1:
        raise ValueError("Select one documented calibration experiment")
    metadata = selected.iloc[0]
    if metadata["split"] != "calibration":
        raise ValueError("Relative offsets require a calibration split, never train/validation/test")
    config = _config(metadata["configuration"])
    if not isinstance(config, dict) or config.get("data_origin") not in {"mock", "measured"}:
        raise ValueError("Calibration needs explicit mock/measured provenance")
    if config.get("sensors_colocated") is not True:
        raise ValueError("Experiment must explicitly declare sensors_colocated=true")
    sensors = [Sensor(**item) for item in config.get("sensors", [])]
    sensors = [sensor for sensor in sensors if sensor.enabled and sensor.role != "ambient"]
    if len(sensors) < 2 or len({sensor.sensor_id for sensor in sensors}) != len(sensors):
        raise ValueError("Calibration needs at least two uniquely identified co-located sensors")
    pending = []
    for sensor in sensors:
        try:
            validate_conversion(sensor)
        except ValueError as error:
            pending.append(f"{sensor.sensor_id} ({error})")
    if pending:
        raise ValueError(f"Confirm raw-to-Celsius conversion before calibration: {', '.join(pending)}")
    sensor_ids = [sensor.sensor_id for sensor in sensors]
    reference = reference_sensor_id or sensor_ids[0]
    if reference not in sensor_ids:
        raise ValueError("Reference must be one of the recorded co-located sensors")
    interval = float(metadata["sampling_interval_s"])
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Sampling interval must be positive")
    rows = normalize_observations(observations)
    rows = rows.loc[(rows.experiment_id.astype(str) == str(experiment_id)) & rows.sensor_id.isin(sensor_ids)].copy()
    if rows.empty or rows.duplicated(["timestamp_ms", "sensor_id"]).any():
        raise ValueError("Missing observations or duplicate sensor timestamps")
    rows["timestamp_ms"] = pd.to_numeric(rows.timestamp_ms, errors="coerce")
    if not np.isfinite(rows.timestamp_ms).all() or (rows.timestamp_ms < 0).any():
        raise ValueError("Calibration timestamps must be finite and nonnegative")
    rows["temperature_c"] = pd.to_numeric(rows.temperature_c, errors="coerce")
    valid = rows.valid.astype(str).str.lower().isin(["true", "1", "1.0"])
    rows.loc[~valid | ~np.isfinite(rows.temperature_c), "temperature_c"] = np.nan
    matrix = rows.pivot(index="timestamp_ms", columns="sensor_id", values="temperature_c").reindex(columns=sensor_ids).sort_index()
    paired = matrix.dropna()
    if len(paired) < min_pairs:
        raise ValueError(f"Need at least {min_pairs} common valid snapshots; found {len(paired)}")
    # N two-second samples represent N sampling periods; do not demand an extra
    # sample beyond the requested ten-minute acquisition duration.
    covered_s = (float(paired.index.max()) - float(paired.index.min())) / 1000 + interval
    if covered_s + 1e-9 < min_duration_s:
        raise ValueError(f"Need {min_duration_s:g} s of co-located data; found {covered_s:g} s")
    expected = max(1, round(covered_s / interval))
    fraction = len(paired) / expected
    if fraction < 0.8:
        raise ValueError("Fewer than 80% of sampling periods have common valid sensor readings")
    recommendations = {}
    for sensor in sensors:
        differences = paired[reference] - paired[sensor.sensor_id]
        delta = float(differences.mean())
        recommendations[sensor.sensor_id] = {
            "hardware_identity": _identity(sensor),
            "existing_offset_c": float(sensor.offset_c),
            "relative_adjustment_c": delta,
            "recommended_offset_c": float(sensor.offset_c + delta),
            "paired_difference_std_c": float(differences.std(ddof=1)),
            "samples": len(paired),
        }
    return {
        "schema_version": 2, "calibration_type": "relative_sensor_offset",
        "experiment_id": str(experiment_id), "split": "calibration",
        "data_origin": config["data_origin"], "reference_sensor_id": reference,
        "sensors_colocated": True, "covered_duration_s": covered_s,
        "first_timestamp_ms": int(paired.index.min()), "last_timestamp_ms": int(paired.index.max()),
        "common_valid_snapshots": len(paired), "valid_pair_fraction": min(1.0, fraction),
        "sensors": recommendations,
        "limitations": [
            "Offsets align the recorded probes to a relative reference; they do not establish absolute accuracy.",
            "DHT11 quantization and response lag differ from analog thermistors; offsets do not correct sensitivity or lag.",
            "Keep independent physical validation/test experiments out of calibration.",
        ],
    }


def apply_offsets(report, sensors_path):
    """Apply a measured report once after checking its original hardware/offsets."""
    if report.get("data_origin") != "measured" or report.get("split") != "calibration":
        raise ValueError("Only a measured calibration report may update hardware offsets")
    path = Path(sensors_path)
    configuration = yaml.safe_load(path.read_text())
    recorded = report["sensors"]
    by_id = {item["sensor_id"]: item for item in configuration["sensors"]}
    if not set(recorded).issubset(by_id):
        raise ValueError("Calibration sensors differ from the destination configuration")
    for sensor_id, calibration in recorded.items():
        sensor = Sensor(**by_id[sensor_id])
        if _identity(sensor) != calibration["hardware_identity"]:
            raise ValueError(f"Hardware/conversion changed for {sensor_id}; recollect calibration")
        if not math.isclose(sensor.offset_c, calibration["existing_offset_c"], abs_tol=1e-9):
            raise ValueError(f"Offset changed for {sensor_id}; report is stale or already applied")
        offset = float(calibration["recommended_offset_c"])
        if not math.isfinite(offset) or abs(offset) > 10:
            raise ValueError(f"Implausible offset for {sensor_id}; inspect wiring/conversion instead")
    for sensor_id, calibration in recorded.items():
        by_id[sensor_id]["offset_c"] = float(calibration["recommended_offset_c"])
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".sensor-calibration-", delete=False) as handle:
        yaml.safe_dump(configuration, handle, sort_keys=False)
        temporary = Path(handle.name)
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/mega2560"))
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--reference", default=None, help="Relative reference sensor ID; defaults to the first recorded sensor")
    parser.add_argument("--min-duration", type=float, default=600.0)
    parser.add_argument("--min-pairs", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("artifacts/sensor_calibration.yaml"))
    parser.add_argument("--apply-to", type=Path, help="Optionally apply measured offsets to this sensors YAML after validation")
    args = parser.parse_args(argv)
    observations = pd.read_csv(args.data_dir / "observations.csv", dtype={"experiment_id": str})
    experiments = pd.read_csv(args.data_dir / "experiments.csv", dtype={"experiment_id": str})
    report = calibrate_offsets(observations, experiments, args.experiment_id,
                               reference_sensor_id=args.reference,
                               min_duration_s=args.min_duration, min_pairs=args.min_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(report, sort_keys=False))
    if args.apply_to:
        apply_offsets(report, args.apply_to)
    print(yaml.safe_dump({"report": str(args.output), "data_origin": report["data_origin"],
                          "common_valid_snapshots": report["common_valid_snapshots"],
                          "covered_duration_s": report["covered_duration_s"],
                          "applied_to": str(args.apply_to) if args.apply_to else None}, sort_keys=False))


if __name__ == "__main__":
    main()
