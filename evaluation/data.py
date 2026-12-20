"""Load the three CSV tables and require explicit experiment provenance."""

import json
from pathlib import Path

import pandas as pd

from core.contracts import (
    EXPERIMENT_COLUMNS,
    INTERVENTION_COLUMNS,
    LEGACY_OBSERVATION_COLUMNS,
    OBSERVATION_COLUMNS,
)


def load_dataset(directory):
    directory = Path(directory)
    frames = []
    for name, columns in [
        ("observations", OBSERVATION_COLUMNS),
        ("interventions", INTERVENTION_COLUMNS),
        ("experiments", EXPERIMENT_COLUMNS),
    ]:
        path = directory / f"{name}.csv"
        if not path.exists():
            raise ValueError(f"Missing {path}")
        frame = pd.read_csv(path, dtype={"experiment_id": str})
        if (
            name == "observations"
            and "raw_value" not in frame
            and set(LEGACY_OBSERVATION_COLUMNS).issubset(frame.columns)
        ):
            frame.insert(OBSERVATION_COLUMNS.index("raw_value"), "raw_value", float("nan"))
        if name == "interventions" and "initial_source_temp_c" not in frame:
            frame = frame.rename(columns={"source_temp_c": "initial_source_temp_c"})
        if not set(columns).issubset(frame.columns):
            raise ValueError(f"{path} must contain {columns}")
        frames.append(frame)
    observations, interventions, experiments = frames
    if experiments["experiment_id"].duplicated().any():
        raise ValueError("Duplicate experiment metadata")
    if not experiments["split"].isin({"train", "validation", "test", "calibration"}).all():
        raise ValueError("Every experiment needs a train/validation/test/calibration split")
    origins = []
    for configuration in experiments["configuration"]:
        parsed = json.loads(configuration)
        origin = parsed.get("data_origin")
        if origin not in {"mock", "measured"}:
            raise ValueError("Each experiment configuration must explicitly declare data_origin mock or measured")
        origins.append(origin)
    experiments["data_origin"] = origins
    ids = set(experiments["experiment_id"])
    for frame in (observations, interventions):
        if not set(frame["experiment_id"]).issubset(ids):
            raise ValueError("Every observation and intervention must belong to a documented experiment")
        if (frame["timestamp_ms"] < 0).any():
            raise ValueError("Experiment timestamps cannot be negative")
    return observations, interventions, experiments
