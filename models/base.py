"""Forecast interface shared by baselines and learned models."""

from abc import ABC, abstractmethod


class ForecastModel(ABC):
    @abstractmethod
    def fit(self, observations, interventions=None, experiments=None):
        """Fit using training experiments only and return self."""

    @abstractmethod
    def predict(self, history, interventions=None, horizons_s=(10, 30, 60)):
        """Return sensor_id, horizon_s and temperature_c columns."""
