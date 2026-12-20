"""Append-only CSV storage using one elapsed clock per experiment.

Offsets are additive corrections applied after conversion to Celsius. Raw values
are stored in the original units and unavailable temperatures remain invalid.
"""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import json
import math
from numbers import Real
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Mapping

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from core.config import Sensor, load_sensors
from core.contracts import (
    EXPERIMENT_COLUMNS,
    INTERVENTION_COLUMNS,
    LEGACY_INTERVENTION_COLUMNS,
    LEGACY_OBSERVATION_COLUMNS,
    OBSERVATION_COLUMNS,
)


def _timestamp(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("timestamp_ms must be a nonnegative integer")
    return value


def _is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _finite(value, name):
    if not _is_finite_number(value):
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

    A file lock serializes metadata and row appends between processes.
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
                    with path.open("w", encoding="utf-8", newline="") as handle:
                        csv.writer(handle).writerow(columns)
                else:
                    self._upgrade_schema(path, columns)

    @staticmethod
    def _upgrade_schema(path, columns):
        with path.open(encoding="utf-8", newline="") as handle:
            existing = next(csv.reader(handle), None)
        if existing == columns:
            return

        legacy = {
            "observations.csv": LEGACY_OBSERVATION_COLUMNS,
            "interventions.csv": LEGACY_INTERVENTION_COLUMNS,
        }
        if path.name not in legacy or existing != legacy[path.name]:
            raise ValueError(f"Unexpected CSV schema: {path}")
        temporary = None
        try:
            with path.open(encoding="utf-8", newline="") as source, NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
            ) as target:
                temporary = Path(target.name)
                writer = csv.DictWriter(target, fieldnames=columns)
                writer.writeheader()
                for row in csv.DictReader(source):
                    if "source_temp_c" in row:
                        row["initial_source_temp_c"] = row.pop("source_temp_c")
                    writer.writerow(row)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @contextmanager
    def _locked(self):
        with (self.root / ".collection.lock").open("a+b") as lock:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self, name):
        with (self.root / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _append(self, name, rows):
        with (self.root / name).open("a", encoding="utf-8", newline="") as handle:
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
        config["raw_value_units"] = {
            sensor.sensor_id: (
                "adc_counts" if data_origin == "measured" and sensor.sensor_type == "analog_ntc" else "celsius"
            )
            for sensor in self.sensors
        }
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
            raise ValueError("readings must map sensor IDs to Celsius temperatures or raw-value records")
        with self._locked():
            experiment = self._experiment(experiment_id)
            # Use original geometry/offsets even if config files changed mid-run.
            config = json.loads(experiment["configuration"])
            sensors = [Sensor(**row) for row in config["sensors"]]
            previous = [int(row["timestamp_ms"]) for row in self._read("observations.csv") if row["experiment_id"] == experiment_id]
            if previous and timestamp_ms <= max(previous):
                raise ValueError("Observation timestamps must increase within an experiment")
            rows = []
            for sensor in sensors:
                reading = readings.get(sensor.sensor_id)
                temperature = reading
                explicitly_valid = True
                measured_analog = config["data_origin"] == "measured" and sensor.sensor_type == "analog_ntc"
                raw_value = None if measured_analog else reading
                if isinstance(reading, Mapping):
                    explicitly_valid = reading.get("valid", True) is True
                    temperature = reading.get("temperature_c")
                    raw_value = reading.get("raw_value", None if measured_analog else temperature)
                if explicitly_valid and measured_analog and temperature is None and sensor.analog_conversion is not None:
                    temperature = sensor.analog_conversion.temperature_from_adc(raw_value)
                valid = explicitly_valid and _is_finite_number(temperature)
                corrected = float(temperature) + sensor.offset_c if valid else math.nan
                valid = bool(valid and -40.0 <= corrected <= 100.0)
                rows.append({
                    "experiment_id": experiment_id,
                    "timestamp_ms": timestamp_ms,
                    "sensor_id": sensor.sensor_id,
                    "raw_value": raw_value if _is_finite_number(raw_value) else None,
                    "temperature_c": corrected if valid else math.nan,
                    "valid": valid,
                })
            self._append("observations.csv", rows)
        return rows

    def log_intervention(
        self, experiment_id, timestamp_ms, event, source_id, x_cm=None, y_cm=None,
        source_temp_c=None, *, initial_source_temp_c=None,
    ):
        timestamp_ms = _timestamp(timestamp_ms)
        if event not in {"add", "remove"}:
            raise ValueError("event must be add or remove")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("A source_id is required")
        if source_temp_c is not None and initial_source_temp_c is not None:
            raise ValueError("Supply one initial source temperature")
        if initial_source_temp_c is None:
            initial_source_temp_c = source_temp_c
        parameters = (x_cm, y_cm, initial_source_temp_c)
        if event == "add" and any(value is None for value in parameters):
            raise ValueError("Adding a source requires x_cm, y_cm and initial_source_temp_c")
        values = [
            "" if value is None else _finite(value, name)
            for value, name in zip(parameters, ("x_cm", "y_cm", "initial_source_temp_c"))
        ]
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
