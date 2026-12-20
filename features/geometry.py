"""Reject model/data geometry mismatches instead of silently changing coordinates."""

import json

import numpy as np


def validate_geometry(metadata, sensors, environment):
    configuration = metadata.get("configuration", {})
    configuration = json.loads(configuration) if isinstance(configuration, str) else configuration
    recorded = configuration.get("sensors")
    measured = configuration.get("data_origin", metadata.get("data_origin")) == "measured"
    if measured:
        confirmation = recorded if recorded is not None else [vars(sensor) for sensor in sensors]
        pending = [item["sensor_id"] for item in confirmation
                   if item.get("enabled", True) and item.get("role", "input") != "ambient"
                   and item.get("coordinates_confirmed", True) is not True]
        if pending:
            raise ValueError(f"Physical sensor coordinates are unconfirmed for {', '.join(pending)}; measure positions before physical modeling")
    if recorded is not None:
        by_id = {item["sensor_id"]: item for item in recorded}
        for sensor in sensors:
            candidate = by_id.get(sensor.sensor_id)
            if candidate is None or not np.allclose(
                [sensor.x_cm, sensor.y_cm], [candidate["x_cm"], candidate["y_cm"]], atol=1e-6, rtol=0
            ) or candidate.get("role", "input") != sensor.role:
                raise ValueError(f"Sensor geometry mismatch for {sensor.sensor_id}; use the experiment's sensor configuration and retrain")
            if measured:
                for attribute in ("sensor_type", "pin", "conversion"):
                    if attribute in candidate and candidate[attribute] != getattr(sensor, attribute):
                        raise ValueError(f"Sensor hardware/conversion mismatch for {sensor.sensor_id} ({attribute}); use the recorded sensor configuration and retrain")
    recorded_environment = configuration.get("environment", {})
    for dimension in ("width_cm", "height_cm", "nx", "ny"):
        if dimension in recorded_environment and not np.isclose(recorded_environment[dimension], getattr(environment, dimension)):
            raise ValueError(f"Chamber geometry mismatch for {dimension}; use the experiment's environment configuration and retrain")
