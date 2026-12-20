"""Small, testable helpers for the chamber dashboard."""

import json
from dataclasses import fields

import numpy as np
import pandas as pd

from core.contracts import Source
from core.schema import normalize_interventions


def metadata_configuration(metadata) -> dict:
    value = metadata.get("configuration", "{}")
    if isinstance(value, dict):
        return value
    try:
        return json.loads(value) if isinstance(value, str) else {}
    except (ValueError, TypeError):
        return {}


def active_sources(interventions, timestamp_ms, initial_sources=()):
    """Replay only events known at this time, preserving source identity."""
    allowed = {field.name for field in fields(Source)}
    active = {}
    for item in initial_sources:
        source = item if isinstance(item, Source) else Source(**{k: v for k, v in item.items() if k in allowed})
        if source.active:
            active[source.source_id] = source
    if interventions is None or len(interventions) == 0:
        return active
    events = normalize_interventions(interventions if isinstance(interventions, pd.DataFrame) else pd.DataFrame(interventions))
    events = events.loc[pd.to_numeric(events.timestamp_ms) <= timestamp_ms].sort_values("timestamp_ms", kind="stable")
    for event in events.to_dict("records"):
        if event["event"] == "remove":
            active.pop(str(event["source_id"]), None)
        elif event["event"] == "add":
            values = [event.get(key) for key in ("x_cm", "y_cm", "initial_source_temp_c")]
            if all(value is not None and np.isfinite(float(value)) for value in values):
                source = Source(str(event["source_id"]), *map(float, values))
                active[source.source_id] = source
    return active


def latest_readings(observations: pd.DataFrame) -> tuple[int, dict[str, float]]:
    """Only use the latest snapshot, without silently carrying failed sensors."""
    if observations.empty:
        return 0, {}
    timestamp = int(observations.timestamp_ms.max())
    latest = observations.loc[observations.timestamp_ms == timestamp].copy()
    valid = latest.valid.astype(str).str.lower().isin(["true", "1", "1.0"])
    latest = latest.loc[valid]
    values = pd.to_numeric(latest.temperature_c, errors="coerce")
    return timestamp, {str(sensor_id): float(value) for sensor_id, value in zip(latest.sensor_id, values) if np.isfinite(value)}


def realized_forecasts(forecasts, observations, sampling_interval_s):
    """Match arrived measurements within bounded clock jitter, never across gaps."""
    if forecasts.empty or observations.empty:
        return pd.DataFrame()
    valid = observations.valid.astype(str).str.lower().isin(["true", "1", "1.0"])
    actual = observations.loc[valid, ["sensor_id", "timestamp_ms", "temperature_c"]].copy()
    actual = actual.rename(columns={"timestamp_ms": "actual_timestamp_ms", "temperature_c": "actual_c"})
    actual = actual.loc[np.isfinite(pd.to_numeric(actual.actual_c, errors="coerce"))]
    available = forecasts.loc[forecasts.target_time_ms <= observations.timestamp_ms.max()].copy()
    if actual.empty or available.empty:
        return pd.DataFrame()
    actual["target_time_ms"] = actual.actual_timestamp_ms.astype("int64")
    available["target_time_ms"] = available.target_time_ms.astype("int64")
    matched = pd.merge_asof(
        available.sort_values("target_time_ms"), actual.sort_values("target_time_ms"),
        on="target_time_ms", by="sensor_id", direction="nearest",
        tolerance=round(sampling_interval_s * 1000 * 0.2),
    )
    return matched.dropna(subset=["actual_c"])
