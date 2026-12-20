"""Reject model/data geometry mismatches instead of silently changing coordinates."""

import json

import numpy as np


def validate_geometry(metadata, sensors, environment):
    configuration = metadata.get("configuration", {})
    configuration = json.loads(configuration) if isinstance(configuration, str) else configuration
    recorded = configuration.get("sensors")
    if recorded is not None:
        by_id = {item["sensor_id"]: item for item in recorded}
        for sensor in sensors:
            candidate = by_id.get(sensor.sensor_id)
            if candidate is None or not np.allclose(
                [sensor.x_cm, sensor.y_cm], [candidate["x_cm"], candidate["y_cm"]], atol=1e-6, rtol=0
            ) or candidate.get("role", "input") != sensor.role:
                raise ValueError(f"Sensor geometry mismatch for {sensor.sensor_id}; use the experiment's sensor configuration and retrain")
            recorded_height = candidate.get("z_cm")
            if recorded_height is not None and sensor.z_cm is not None and not np.isclose(
                sensor.z_cm, recorded_height, atol=1e-6, rtol=0
            ):
                raise ValueError(f"Sensor height mismatch for {sensor.sensor_id}; use the experiment's sensor configuration and retrain")
    recorded_environment = configuration.get("environment", {})
    for dimension in ("width_cm", "height_cm", "depth_cm", "nx", "ny"):
        if dimension in recorded_environment and not np.isclose(recorded_environment[dimension], getattr(environment, dimension)):
            raise ValueError(f"Chamber geometry mismatch for {dimension}; use the experiment's environment configuration and retrain")
