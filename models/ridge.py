"""Direct multi-horizon ridge regression with train-only preprocessing."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.config import load_environment, load_sensors
from features.geometry import validate_geometry
from features.preprocessing import build_feature_vector
from features.spatial import with_initial_sources
from features.temporal import aligned_targets, observation_matrix, regular_window
from models.base import ForecastModel


class RidgeModel(ForecastModel):
    def __init__(self, sensors=None, environment=None, horizons_s=(10, 30, 60), history_snapshots=15, alpha=10.0):
        self.sensors = [s for s in (sensors or load_sensors()) if s.role == "input" and s.enabled]
        self.sensor_ids = [s.sensor_id for s in self.sensors]
        self.environment = environment or load_environment()
        self.horizons_s = tuple(float(h) for h in horizons_s)
        if not self.sensor_ids or not self.horizons_s or any(not np.isfinite(h) or h <= 0 for h in self.horizons_s):
            raise ValueError("At least one input sensor and positive forecast horizon are required")
        self.history_snapshots = history_snapshots
        self.alpha = alpha
        self.pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        self.training_experiment_ids = []
        self.experiment_metadata = {}
        self.sampling_interval_s = self.environment.sampling_interval_s

    def _metadata(self, experiment_id):
        return self.experiment_metadata.get(str(experiment_id), {})

    def _features(self, history, interventions, at_ms=None):
        experiment_id = str(history["experiment_id"].iloc[0])
        metadata = self._metadata(experiment_id)
        validate_geometry(metadata, self.sensors, self.environment)
        events = with_initial_sources(interventions, metadata, experiment_id)
        return build_feature_vector(
            history, events, self.sensors, self.environment,
            self.history_snapshots, self.sampling_interval_s,
            metadata.get("ambient_temp_c", self.environment.ambient_temp_c), at_ms,
        )

    def fit(self, observations, interventions=None, experiments=None):
        if experiments is None or experiments.empty:
            raise ValueError("Experiment metadata with explicit train/validation/test splits is required")
        if experiments["experiment_id"].duplicated().any():
            raise ValueError("Experiment IDs must be unique in metadata")
        self.experiment_metadata = {
            str(row["experiment_id"]): row for row in experiments.to_dict("records")
        }
        unknown = set(observations["experiment_id"].astype(str)) - set(self.experiment_metadata)
        if unknown:
            raise ValueError(f"Observations missing metadata: {sorted(unknown)}")
        training = experiments[experiments["split"] == "train"]
        if training.empty:
            raise ValueError("No experiments labeled train")
        intervals = training["sampling_interval_s"].astype(float).unique()
        if len(intervals) != 1 or not np.isfinite(intervals[0]) or intervals[0] <= 0:
            raise ValueError("Training experiments must use one positive sampling interval")
        self.sampling_interval_s = float(intervals[0])
        step_ms = int(round(self.sampling_interval_s * 1000))
        horizons_ms = np.asarray(self.horizons_s) * 1000
        if not np.allclose(horizons_ms % step_ms, 0):
            raise ValueError("Forecast horizons must align with the sampling interval")
        inputs, targets, used = [], [], []
        for experiment_id in training["experiment_id"].astype(str):
            rows = observations[observations["experiment_id"].astype(str) == experiment_id]
            if rows.empty:
                continue
            matrix = observation_matrix(rows, self.sensor_ids)
            before = len(inputs)
            for at_ms in matrix.index:
                if at_ms + horizons_ms.max() > matrix.index.max():
                    continue
                try:
                    window = regular_window(matrix, int(at_ms), self.history_snapshots, self.sampling_interval_s)
                    future, _ = aligned_targets(matrix, int(at_ms), self.horizons_s, self.sampling_interval_s)
                    features = self._features(rows, interventions, int(at_ms))
                except ValueError as error:
                    if any(message in str(error) for message in ("complete regularly spaced", "forecast target")):
                        continue
                    raise
                # Predict a change from the current observation, keeping persistence
                # as the natural zero-output baseline for weak or short histories.
                inputs.append(features)
                targets.append((future - window[-1]).ravel())
            if len(inputs) > before:
                used.append(experiment_id)
        if len(inputs) < 2:
            raise ValueError("Not enough complete training windows for all forecast horizons")
        self.pipeline.fit(np.stack(inputs), np.stack(targets))
        self.training_experiment_ids = used
        self.training_samples = len(inputs)
        self.is_fitted_ = True
        return self

    def predict(self, history, interventions=None, horizons_s=(10, 30, 60)):
        if not getattr(self, "is_fitted_", False):
            raise ValueError("Fit or load a trained ridge model first")
        requested = tuple(float(h) for h in horizons_s)
        if any(h not in self.horizons_s for h in requested):
            raise ValueError(f"This model supports horizons {self.horizons_s}")
        features = self._features(history, interventions)
        matrix = observation_matrix(history, self.sensor_ids)
        current = regular_window(matrix, int(matrix.index.max()), self.history_snapshots, self.sampling_interval_s)[-1]
        deltas = self.pipeline.predict(features.reshape(1, -1))[0].reshape(len(self.horizons_s), len(self.sensor_ids))
        predictions = deltas + current
        return pd.DataFrame([
            {"sensor_id": sensor_id, "horizon_s": horizon, "temperature_c": float(predictions[self.horizons_s.index(horizon), index])}
            for horizon in requested for index, sensor_id in enumerate(self.sensor_ids)
        ])
