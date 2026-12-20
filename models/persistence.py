"""Persistence keeps each sensor's most recent valid temperature constant."""

import numpy as np
import pandas as pd

from features.temporal import observation_matrix
from models.base import ForecastModel


class PersistenceModel(ForecastModel):
    def __init__(self, sensor_ids=None):
        self.sensor_ids = list(sensor_ids) if sensor_ids is not None else None

    def fit(self, observations, interventions=None, experiments=None):
        if self.sensor_ids is None:
            self.sensor_ids = sorted(observations["sensor_id"].unique())
        return self

    def predict(self, history, interventions=None, horizons_s=(10, 30, 60)):
        ids = self.sensor_ids or sorted(history["sensor_id"].unique())
        matrix = observation_matrix(history, ids)
        values = {}
        for sensor_id in ids:
            finite = matrix[sensor_id].dropna()
            if finite.empty:
                raise ValueError(f"No valid observation for {sensor_id}")
            values[sensor_id] = float(finite.iloc[-1])
        if any(not np.isfinite(h) or h <= 0 for h in horizons_s):
            raise ValueError("Forecast horizons must be finite and positive")
        return pd.DataFrame([
            {"sensor_id": sensor_id, "horizon_s": float(h), "temperature_c": value}
            for h in horizons_s for sensor_id, value in values.items()
        ])
