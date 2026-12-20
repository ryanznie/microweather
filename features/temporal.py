"""Prepare regular windows without filling missing or future measurements."""

import numpy as np
import pandas as pd


def valid_mask(values: pd.Series) -> pd.Series:
    """Accept canonical booleans and their CSV representations."""
    return values.astype(str).str.lower().isin({"true", "1", "1.0"})


def observation_matrix(observations: pd.DataFrame, sensor_ids: list[str]) -> pd.DataFrame:
    if observations.empty:
        raise ValueError("No observations available")
    if observations["experiment_id"].nunique() != 1:
        raise ValueError("A forecast window must belong to one experiment")
    selected = observations[observations["sensor_id"].isin(sensor_ids)].copy()
    if selected.duplicated(["timestamp_ms", "sensor_id"]).any():
        raise ValueError("Duplicate observations for a sensor timestamp")
    selected["temperature_c"] = pd.to_numeric(selected["temperature_c"], errors="coerce")
    selected.loc[~valid_mask(selected["valid"]), "temperature_c"] = np.nan
    selected.loc[~np.isfinite(selected["temperature_c"]), "temperature_c"] = np.nan
    return selected.pivot(index="timestamp_ms", columns="sensor_id", values="temperature_c").reindex(columns=sensor_ids).sort_index()


def regular_window(matrix: pd.DataFrame, at_ms: int, history_snapshots: int, sampling_interval_s: float) -> np.ndarray:
    interval_ms = int(round(sampling_interval_s * 1000))
    if history_snapshots < 2 or interval_ms < 1:
        raise ValueError("History length must be >=2 and sampling interval must be positive")
    times = at_ms - np.arange(history_snapshots - 1, -1, -1) * interval_ms
    # USB/Arduino clocks jitter by a few milliseconds. Bound nearest alignment to
    # 20% of an interval and remove future rows before searching. This tolerates
    # clock jitter without filling a missing two-second sensor snapshot.
    available = matrix[matrix.index <= at_ms]
    window = available.reindex(times, method="nearest", tolerance=interval_ms * 0.2).to_numpy(dtype=float)
    if not np.isfinite(window).all():
        raise ValueError(f"Need {history_snapshots} complete regularly spaced snapshots; missing values are not imputed")
    return window


def aligned_targets(matrix: pd.DataFrame, at_ms: int, horizons_s, sampling_interval_s: float):
    """Find measured labels close to each horizon and retain their actual times."""
    times = at_ms + np.asarray(horizons_s) * 1000
    tolerance = sampling_interval_s * 1000 * 0.2
    positions = matrix.index.get_indexer(times, method="nearest", tolerance=tolerance)
    if (positions < 0).any():
        raise ValueError("No measurement close enough to the requested forecast target")
    actual = matrix.iloc[positions]
    values = actual.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Invalid or missing forecast target measurement")
    return values, actual.index.to_numpy(dtype=int)


def temporal_features(window: np.ndarray, sampling_interval_s: float) -> np.ndarray:
    return np.concatenate([
        window.ravel(),
        window.mean(axis=0),
        window.std(axis=0),
        (window[-1] - window[-2]) / sampling_interval_s,
        (window[-1] - window[0]) / ((len(window) - 1) * sampling_interval_s),
    ])
