"""Data shared by simulation, acquisition and model code."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    source_id: str
    x_cm: float
    y_cm: float
    temperature_c: float
    radius_cm: float = 3.0
    strength: float = 1.0
    active: bool = True


SCHEMA_VERSION = 2
LEGACY_OBSERVATION_COLUMNS = ["experiment_id", "timestamp_ms", "sensor_id", "temperature_c", "valid"]
LEGACY_INTERVENTION_COLUMNS = ["experiment_id", "timestamp_ms", "event", "source_id", "x_cm", "y_cm", "source_temp_c"]
OBSERVATION_COLUMNS = ["experiment_id", "timestamp_ms", "sensor_id", "raw_value", "temperature_c", "valid"]
INTERVENTION_COLUMNS = ["experiment_id", "timestamp_ms", "event", "source_id", "x_cm", "y_cm", "initial_source_temp_c"]
EXPERIMENT_COLUMNS = ["experiment_id", "start_time", "ambient_temp_c", "sampling_interval_s", "water_volume_ml", "configuration", "split"]
