"""Spatial estimates from sparse observations; these are not field ground truth."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from core.config import Environment, Sensor


def idw_reconstruct(
    readings: Mapping[str, float],
    sensors: Iterable[Sensor],
    environment: Environment,
    exclude_ids: Iterable[str] = (),
) -> np.ndarray:
    """Inverse-square interpolation, excluding validation and ambient sensors.

    Pass explicit exclusion IDs to run missing-input-sensor evaluation. Missing
    and nonfinite temperatures are ignored. At least one usable input is needed.
    Readings are assumed to have been offset-corrected by ingestion already.
    """
    excluded = set(exclude_ids)
    selected = []
    for sensor in sensors:
        if not sensor.enabled or sensor.role != "input" or sensor.sensor_id in excluded:
            continue
        value = readings.get(sensor.sensor_id)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        if not (0 <= sensor.x_cm <= environment.width_cm and 0 <= sensor.y_cm <= environment.height_cm):
            raise ValueError(f"Sensor {sensor.sensor_id} is outside the chamber")
        selected.append((sensor, value))
    if not selected:
        raise ValueError("Reconstruction needs at least one valid input sensor")
    x, y = np.meshgrid(
        np.linspace(0, environment.width_cm, environment.nx),
        np.linspace(0, environment.height_cm, environment.ny),
    )
    numerator = np.zeros_like(x)
    denominator = np.zeros_like(x)
    exact_values = np.zeros_like(x)
    exact_count = np.zeros_like(x)
    for sensor, value in selected:
        distance2 = (x - sensor.x_cm) ** 2 + (y - sensor.y_cm) ** 2
        weights = 1 / np.maximum(distance2, 1e-12)
        numerator += weights * value
        denominator += weights
        exact = distance2 <= 1e-20
        exact_values += exact * value
        exact_count += exact
    reconstructed = numerator / denominator
    np.divide(exact_values, exact_count, out=reconstructed, where=exact_count > 0)
    return reconstructed
