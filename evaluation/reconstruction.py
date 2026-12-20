"""Score IDW only at sensor locations that were withheld from interpolation."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd

from core.config import Sensor, load_environment, load_sensors
from features.geometry import validate_geometry
from features.temporal import valid_mask
from simulation.heat_equation import HeatSimulator
from simulation.reconstruction import idw_reconstruct


def reconstruction_metrics(observations, experiments, stride=5):
    rows = []
    base = load_environment()
    for metadata in experiments.to_dict("records"):
        config = metadata.get("configuration", {})
        config = json.loads(config) if isinstance(config, str) else config
        sensors = [Sensor(**item) for item in config.get("sensors", [])] or load_sensors()
        recorded = config.get("environment", {})
        geometry = {key: recorded[key] for key in ("width_cm", "height_cm", "nx", "ny") if key in recorded}
        environment = replace(base, **geometry)
        validate_geometry(metadata, sensors, environment)
        experiment = observations.loc[observations.experiment_id == metadata["experiment_id"]]
        valid = valid_mask(experiment.valid)
        experiment = experiment.loc[valid & np.isfinite(pd.to_numeric(experiment.temperature_c, errors="coerce"))]
        for _, snapshot in list(experiment.groupby("timestamp_ms"))[::stride]:
            readings = dict(zip(snapshot.sensor_id, snapshot.temperature_c))
            for target in sensors:
                if target.role == "ambient" or not target.enabled or target.sensor_id not in readings:
                    continue
                try:
                    field = idw_reconstruct(readings, sensors, environment, exclude_ids=(target.sensor_id,))
                except ValueError:
                    continue
                prediction = HeatSimulator(environment, field).sample([target])[target.sensor_id]
                rows.append({
                    "split": metadata["split"], "data_origin": config["data_origin"],
                    "sensor_id": target.sensor_id,
                    "validation_type": "independent_sensor" if target.role == "validation" else "leave_one_input_out",
                    "error_c": prediction - float(readings[target.sensor_id]),
                })
    if not rows:
        return pd.DataFrame()
    errors = pd.DataFrame(rows)
    groups = ["split", "data_origin", "sensor_id", "validation_type"]
    return errors.groupby(groups).error_c.agg(
        mae_c=lambda values: np.abs(values).mean(),
        rmse_c=lambda values: np.sqrt(np.square(values).mean()),
        observations="size",
    ).reset_index()
