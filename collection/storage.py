"""Append-only CSV storage using one elapsed clock per experiment.

Offsets are additive corrections: corrected = raw + sensor.offset_c. Invalid
or missing values remain invalid (NaN); collection never fills them with guesses.
"""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import json
import math
from numbers import Real
from pathlib import Path
from typing import Mapping

import fcntl

from core.config import Sensor, load_sensors
from core.contracts import EXPERIMENT_COLUMNS, INTERVENTION_COLUMNS, OBSERVATION_COLUMNS


def _timestamp(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("timestamp_ms must be a nonnegative integer")
    return value


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _utc_start_time(value=None):
    if value is None:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("start_time must be a timezone-aware ISO datetime")
    return value.astimezone(timezone.utc).isoformat()


class ExperimentStore:
    """A directory of CSV tables; files can be shared by collector and dashboard.

    A short POSIX advisory lock serializes metadata/row appends between processes.
    This targets the project's macOS/Linux environment. Do not edit the CSV files
    manually while collection is running.
    """

    def __init__(self, root, sensors: list[Sensor] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sensors = [sensor for sensor in (sensors if sensors is not None else load_sensors()) if sensor.enabled]
        if not self.sensors or len({s.sensor_id for s in self.sensors}) != len(self.sensors):
            raise ValueError("At least one sensor and unique sensor IDs are required")
        self._schemas = {
            "observations.csv": OBSERVATION_COLUMNS,
            "interventions.csv": INTERVENTION_COLUMNS,
            "experiments.csv": EXPERIMENT_COLUMNS,
        }
        with self._locked():
            for name, columns in self._schemas.items():
                path = self.root / name
                if not path.exists() or path.stat().st_size == 0:
                    with path.open("w", newline="") as handle:
                        csv.writer(handle).writerow(columns)
                else:
                    with path.open(newline="") as handle:
                        if next(csv.reader(handle), None) != columns:
                            raise ValueError(f"Unexpected CSV schema: {path}")

    @contextmanager
    def _locked(self):
        with (self.root / ".collection.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self, name):
        with (self.root / name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    def _append(self, name, rows):
        with (self.root / name).open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._schemas[name])
            writer.writerows(rows)
            handle.flush()

    def _experiment(self, experiment_id):
        for row in self._read("experiments.csv"):
            if row["experiment_id"] == experiment_id:
                return row
        raise ValueError(f"Unknown experiment: {experiment_id}")

    def get_experiment(self, experiment_id):
        """Return recorded metadata, with configuration decoded into a dict."""
        with self._locked():
            row = self._experiment(experiment_id)
        row["configuration"] = json.loads(row["configuration"])
        return row

    def start_experiment(
        self,
        experiment_id,
        *,
        data_origin,
        ambient_temp_c=22.0,
        sampling_interval_s=2.0,
        water_volume_ml=None,
        configuration=None,
        split="train",
        start_time=None,
    ):
        if not isinstance(experiment_id, str) or not experiment_id.strip() or any(c in experiment_id for c in "\n\r"):
            raise ValueError("experiment_id must be a nonempty single-line string")
        if data_origin not in {"mock", "measured"}:
            raise ValueError("data_origin must be mock or measured")
        if split not in {"train", "validation", "test", "calibration"}:
            raise ValueError("split must be train, validation, test or calibration")
        ambient = _finite(ambient_temp_c, "ambient_temp_c")
        interval = _finite(sampling_interval_s, "sampling_interval_s")
        if interval <= 0:
            raise ValueError("sampling_interval_s must be positive")
        volume = "" if water_volume_ml is None else _finite(water_volume_ml, "water_volume_ml")
        if volume != "" and volume <= 0:
            raise ValueError("water_volume_ml must be positive")
        config = dict(configuration or {})
        if "data_origin" in config and config["data_origin"] != data_origin:
            raise ValueError("Configuration provenance conflicts with data_origin")
        config["data_origin"] = data_origin
        config["sensors"] = [asdict(s) for s in self.sensors]
        config.setdefault("initial_sources", [])
        row = {
            "experiment_id": experiment_id,
            "start_time": _utc_start_time(start_time),
            "ambient_temp_c": ambient,
            "sampling_interval_s": interval,
            "water_volume_ml": volume,
            "configuration": json.dumps(config, sort_keys=True, allow_nan=False),
            "split": split,
        }
        with self._locked():
            if any(item["experiment_id"] == experiment_id for item in self._read("experiments.csv")):
                raise ValueError(f"Experiment already exists: {experiment_id}; choose a new ID")
            self._append("experiments.csv", [row])
        return experiment_id

    def append_observations(self, experiment_id, timestamp_ms, readings: Mapping):
        timestamp_ms = _timestamp(timestamp_ms)
        if not isinstance(readings, Mapping):
            raise ValueError("readings must map sensor IDs to temperatures")
        with self._locked():
            experiment = self._experiment(experiment_id)
            # Use original geometry/offsets even if config files changed mid-run.
            sensors = [Sensor(**row) for row in json.loads(experiment["configuration"])["sensors"]]
            previous = [int(row["timestamp_ms"]) for row in self._read("observations.csv") if row["experiment_id"] == experiment_id]
            if previous and timestamp_ms <= max(previous):
                raise ValueError("Observation timestamps must increase within an experiment")
            rows = []
            for sensor in sensors:
                value = readings.get(sensor.sensor_id)
                explicitly_valid = True
                if isinstance(value, Mapping):
                    explicitly_valid = value.get("valid", True) is True
                    value = value.get("temperature_c")
                valid = explicitly_valid and isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
                corrected = float(value) + sensor.offset_c if valid else math.nan
                valid = bool(valid and -40.0 <= corrected <= 100.0)
                rows.append({
                    "experiment_id": experiment_id,
                    "timestamp_ms": timestamp_ms,
                    "sensor_id": sensor.sensor_id,
                    "temperature_c": corrected if valid else math.nan,
                    "valid": valid,
                })
            self._append("observations.csv", rows)
        return rows

    def log_intervention(self, experiment_id, timestamp_ms, event, source_id, x_cm=None, y_cm=None, source_temp_c=None):
        timestamp_ms = _timestamp(timestamp_ms)
        if event not in {"add", "remove"}:
            raise ValueError("event must be add or remove")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("A source_id is required")
        if event == "add" and any(v is None for v in (x_cm, y_cm, source_temp_c)):
            raise ValueError("Adding a source requires x_cm, y_cm and source_temp_c")
        values = ["" if v is None else _finite(v, name) for v, name in zip((x_cm, y_cm, source_temp_c), ("x_cm", "y_cm", "source_temp_c"))]
        row = dict(zip(INTERVENTION_COLUMNS, (experiment_id, timestamp_ms, event, source_id, *values)))
        with self._locked():
            self._experiment(experiment_id)
            previous = [int(item["timestamp_ms"]) for item in self._read("interventions.csv") if item["experiment_id"] == experiment_id]
            if previous and timestamp_ms < max(previous):
                raise ValueError("Intervention timestamps cannot move backwards")
            self._append("interventions.csv", [row])
        return row

    def elapsed_timestamp_ms(self, experiment_id):
        """Wall-clock event time on the experiment's recorded UTC clock."""
        started = datetime.fromisoformat(self.get_experiment(experiment_id)["start_time"])
        return max(0, round((datetime.now(timezone.utc) - started).total_seconds() * 1000))
