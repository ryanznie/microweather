"""A fixed-size feature vector, computed using data at or before prediction time."""

import numpy as np

from features.spatial import active_sources, spatial_features
from features.temporal import observation_matrix, regular_window, temporal_features


def build_feature_vector(history, interventions, sensors, environment, history_snapshots=15,
                         sampling_interval_s=2.0, ambient_temp_c=None, at_ms=None):
    if history.empty or history["experiment_id"].nunique() != 1:
        raise ValueError("Provide observations for exactly one experiment")
    experiment_id = str(history["experiment_id"].iloc[0])
    cutoff = int(history["timestamp_ms"].max()) if at_ms is None else int(at_ms)
    available = history[history["timestamp_ms"] <= cutoff]
    sensor_ids = [s.sensor_id for s in sensors]
    matrix = observation_matrix(available, sensor_ids)
    window = regular_window(matrix, cutoff, history_snapshots, sampling_interval_s)
    sources, age_s = active_sources(interventions, experiment_id, cutoff)
    ambient = environment.ambient_temp_c if ambient_temp_c is None else float(ambient_temp_c)
    return np.concatenate([
        temporal_features(window, sampling_interval_s),
        spatial_features(window[-1], sensors, sources, ambient, age_s, environment),
    ])
