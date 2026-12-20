"""Source and geometric features available at the forecast origin."""

import json

import numpy as np
import pandas as pd


def with_initial_sources(interventions, metadata, experiment_id):
    """Treat documented starting sources as known events at experiment time zero."""
    raw = metadata.get("configuration", {})
    configuration = json.loads(raw) if isinstance(raw, str) else raw
    initial = configuration.get("initial_sources", [])
    events = interventions.copy() if interventions is not None else pd.DataFrame()
    temperature_column = "initial_source_temp_c"
    if "source_temp_c" in events and temperature_column not in events:
        temperature_column = "source_temp_c"
    starting = []
    for source in initial:
        source_id = str(source["source_id"])
        existing = (not events.empty and ((events["experiment_id"].astype(str) == str(experiment_id))
                    & (events["timestamp_ms"] == 0) & (events["source_id"].astype(str) == source_id)).any())
        if not source.get("active", True) or existing:
            continue
        temperature = source.get("temperature_c", source.get("initial_source_temp_c", source.get("source_temp_c")))
        starting.append({"experiment_id": str(experiment_id), "timestamp_ms": 0, "event": "add",
                         "source_id": source_id, "x_cm": source["x_cm"], "y_cm": source["y_cm"],
                         temperature_column: temperature})
    if starting:
        events = pd.concat([pd.DataFrame(starting), events], ignore_index=True)
    return events


def active_sources(interventions: pd.DataFrame | None, experiment_id: str, at_ms: int) -> tuple[dict, float]:
    active = {}
    if interventions is None or interventions.empty:
        return active, 0.0
    events = interventions[
        (interventions["experiment_id"].astype(str) == str(experiment_id))
        & (interventions["timestamp_ms"] <= at_ms)
    ].sort_values("timestamp_ms", kind="stable")
    last_event = 0
    for row in events.itertuples(index=False):
        event = str(row.event).lower()
        if event in {"remove", "source_removed", "remove_source"}:
            active.pop(str(row.source_id), None)
            last_event = int(row.timestamp_ms)
        elif event in {"add", "source_added", "add_source", "update"}:
            temperature = getattr(row, "initial_source_temp_c", getattr(row, "source_temp_c", None))
            values = np.asarray([row.x_cm, row.y_cm, temperature], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("Source-add events require finite coordinates and temperature")
            active[str(row.source_id)] = values
            last_event = int(row.timestamp_ms)
    return active, max(0.0, (at_ms - last_event) / 1000)


def spatial_features(current: np.ndarray, sensors, sources: dict, ambient_temp_c: float, age_s: float, environment) -> np.ndarray:
    result = [ambient_temp_c, age_s, len(sources), environment.alpha_cm2_s, environment.heat_loss_per_s]
    for index, sensor in enumerate(sensors):
        result.extend([sensor.x_cm / environment.width_cm, sensor.y_cm / environment.height_cm, current[index] - ambient_temp_c])
        if sources:
            values = np.stack(list(sources.values()))
            distances = np.hypot(values[:, 0] - sensor.x_cm, values[:, 1] - sensor.y_cm)
            relative = values[:, 2] - ambient_temp_c
            weights = 1 / np.maximum(distances, 1.0)
            result.extend([distances.min(), np.dot(weights, relative), relative.max(), relative.min()])
        else:
            result.extend([0.0, 0.0, 0.0, 0.0])
    result.extend(current[i] - current[j] for i in range(len(current)) for j in range(i))
    return np.asarray(result, dtype=float)
