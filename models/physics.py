"""A configured physics baseline initialized from sparse sensor interpolation.

It uses only current observations, known active sources and ambient metadata.
Simulator parameters are the configured defaults, not hidden synthetic truth.
"""

from dataclasses import replace

import pandas as pd

from core.config import load_environment, load_sensors
from core.contracts import Source
from features.geometry import validate_geometry
from features.spatial import active_sources, with_initial_sources
from features.temporal import observation_matrix
from models.base import ForecastModel
from simulation.heat_equation import HeatSimulator
from simulation.reconstruction import idw_reconstruct


class PhysicsModel(ForecastModel):
    def __init__(self, sensors=None, environment=None):
        self.sensors = [s for s in (sensors or load_sensors()) if s.role == "input" and s.enabled]
        self.sensor_ids = [s.sensor_id for s in self.sensors]
        self.environment = environment or load_environment()
        self.experiment_metadata = {}

    def fit(self, observations, interventions=None, experiments=None):
        # No parameters are estimated by this baseline. Calibration is separate.
        if experiments is not None:
            self.experiment_metadata = {str(row["experiment_id"]): row for row in experiments.to_dict("records")}
        return self

    def predict(self, history, interventions=None, horizons_s=(10, 30, 60)):
        matrix = observation_matrix(history, self.sensor_ids)
        experiment_id = str(history["experiment_id"].iloc[0])
        metadata = self.experiment_metadata.get(experiment_id, {})
        validate_geometry(metadata, self.sensors, self.environment)
        environment = replace(self.environment, ambient_temp_c=float(metadata.get("ambient_temp_c", self.environment.ambient_temp_c)))
        readings = matrix.iloc[-1].dropna().to_dict()
        reconstructed = idw_reconstruct(readings, self.sensors, environment)
        simulator = HeatSimulator(environment, reconstructed)
        known = with_initial_sources(interventions, metadata, experiment_id)
        sources, _ = active_sources(known, experiment_id, int(matrix.index.max()))
        for source_id, (x_cm, y_cm, temperature_c) in sources.items():
            simulator.add_source(Source(source_id, float(x_cm), float(y_cm), float(temperature_c)))
        result = []
        for horizon, field in simulator.forecast(horizons_s).items():
            samples = HeatSimulator(environment, field).sample(self.sensors)
            result.extend({"sensor_id": sensor_id, "horizon_s": horizon, "temperature_c": value}
                          for sensor_id, value in samples.items())
        return pd.DataFrame(result)
