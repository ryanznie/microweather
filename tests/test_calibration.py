from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest

from core.config import Environment, Sensor
from core.contracts import INTERVENTION_COLUMNS
from models.calibration import calibrate_physics
from simulation.heat_equation import HeatSimulator


def cooling_experiment(split="train", heldout_temperature=9999):
    env = Environment(nx=5, ny=5, ambient_temp_c=20, heat_loss_per_s=0.02)
    sensors = [Sensor("input", 20, 15), Sensor("heldout", 10, 10, role="validation")]
    sim = HeatSimulator(env, 30)
    rows = []
    for index in range(31):
        values = sim.sample(sensors)
        rows.extend([
            ["cooling", index * 2000, "input", values["input"], True],
            ["cooling", index * 2000, "heldout", heldout_temperature, True],
        ])
        sim.step(2)
    observations = pd.DataFrame(rows, columns=["experiment_id", "timestamp_ms", "sensor_id", "temperature_c", "valid"])
    experiments = pd.DataFrame([{
        "experiment_id": "cooling", "split": split, "ambient_temp_c": 20,
        "configuration": json.dumps({"data_origin": "mock", "sensors": [asdict(s) for s in sensors], "environment": asdict(env)}),
    }])
    return env, observations, pd.DataFrame(columns=INTERVENTION_COLUMNS), experiments


def test_calibration_recovers_cooling_rate_from_observed_sensor_signal():
    env, observations, interventions, experiments = cooling_experiment()
    initial_env = Environment(nx=5, ny=5, ambient_temp_c=20, heat_loss_per_s=0.003)
    result = calibrate_physics(observations, interventions, experiments, environment=initial_env)
    assert result["parameters"]["heat_loss_per_s"] == pytest.approx(env.heat_loss_per_s, abs=1e-6)
    assert result["training_rmse_c"] < 1e-5
    assert result["training_rmse_c"] < result["initial_training_rmse_c"]
    assert result["fit_experiment_ids"] == ["cooling"]
    assert result["data_origin"] == "mock"
    assert result["input_sensor_ids"]["cooling"] == ["input"]
    assert result["excluded_sensor_ids"]["cooling"] == ["heldout"]
    assert result["sensor_targets"] == 24


@pytest.mark.parametrize("split", ["validation", "test", "calibration"])
def test_calibration_refuses_held_out_experiments(split):
    env, observations, interventions, experiments = cooling_experiment(split)
    with pytest.raises(ValueError, match="training experiments only"):
        calibrate_physics(observations, interventions, experiments, environment=env)


def test_changing_validation_sensor_cannot_change_fit():
    env, observations, interventions, experiments = cooling_experiment(heldout_temperature=9999)
    first = calibrate_physics(observations, interventions, experiments, environment=env)
    observations.loc[observations["sensor_id"] == "heldout", "temperature_c"] = -12345
    second = calibrate_physics(observations, interventions, experiments, environment=env)
    assert first["parameters"] == second["parameters"]
    assert first["training_rmse_c"] == second["training_rmse_c"]


def test_calibration_requires_provenance_and_unknown_ids_are_refused():
    env, observations, interventions, experiments = cooling_experiment()
    with pytest.raises(ValueError, match="metadata"):
        calibrate_physics(observations, interventions, experiments, environment=env, experiment_ids=["unknown"])
    experiments["configuration"] = "{}"
    with pytest.raises(ValueError, match="data_origin"):
        calibrate_physics(observations, interventions, experiments, environment=env)


def test_physics_calibration_refuses_unconfirmed_physical_coordinates():
    env, observations, interventions, experiments = cooling_experiment()
    config = json.loads(experiments.loc[0, "configuration"])
    config["data_origin"] = "measured"
    config["sensors"][0]["coordinates_confirmed"] = False
    experiments.loc[0, "configuration"] = json.dumps(config)
    with pytest.raises(ValueError, match="coordinates are unconfirmed"):
        calibrate_physics(observations, interventions, experiments, environment=env)
