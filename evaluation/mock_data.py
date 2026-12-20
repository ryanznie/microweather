"""Reproducible mock experiments, explicitly distinct from physical observations."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import load_environment, load_sensors
from core.contracts import EXPERIMENT_COLUMNS, INTERVENTION_COLUMNS, OBSERVATION_COLUMNS, Source


def generate_mock_experiments(directory, experiments=12, duration_s=360, seed=42):
    from simulation.heat_equation import HeatSimulator

    if experiments < 6 or duration_s < 120:
        raise ValueError("Use at least 6 experiments and 120 seconds for train/validation/test windows")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    existing = directory / "experiments.csv"
    if existing.exists():
        metadata = pd.read_csv(existing)
        if any(json.loads(config).get("data_origin") != "mock" for config in metadata["configuration"]):
            raise ValueError("Refusing to overwrite non-mock experiments")
    elif any((directory / f"{name}.csv").exists() for name in ("observations", "interventions")):
        raise ValueError("Refusing to overwrite observations without provenance metadata")
    base = load_environment()
    sensors = [s for s in load_sensors() if s.role == "input"]
    rng = np.random.default_rng(seed)
    observations, interventions, metadata = [], [], []
    for index in range(experiments):
        experiment_id = f"MOCK_{seed}_{index + 1:02d}"
        split = "train" if index < experiments - 4 else "validation" if index < experiments - 2 else "test"
        environment = replace(base, ambient_temp_c=float(rng.uniform(20.0, 24.0)),
                              alpha_cm2_s=float(rng.uniform(0.08, 0.22)),
                              heat_loss_per_s=float(rng.uniform(0.0005, 0.002)))
        initial = environment.ambient_temp_c + float(rng.uniform(-0.3, 0.3))
        simulator = HeatSimulator(environment, initial_temperature=initial)
        warm = float(rng.uniform(36, 48))
        cold = float(rng.uniform(8, 15))
        radius = float(rng.uniform(3, 4.5))
        if index == experiments - 1:
            # A held-out spatial placement that is absent from the training data.
            sources = [Source("center", 20, 15, warm, radius_cm=radius)]
            scenario = "unseen_warm_center"
        elif index == experiments - 2:
            sources = [Source("left", 8, 15, cold, radius_cm=radius),
                       Source("right", 32, 15, warm, radius_cm=radius)]
            scenario = "unseen_cold_left_warm_right"
        else:
            scenario = ("warm_left", "warm_right", "cold_left", "cold_right", "warm_left_cold_right")[index % 5]
            if scenario == "warm_left_cold_right":
                sources = [Source("left", 8, 15, warm, radius_cm=radius),
                           Source("right", 32, 15, cold, radius_cm=radius)]
            else:
                side = "left" if scenario.endswith("left") else "right"
                sources = [Source(side, 8 if side == "left" else 32, 15,
                                  warm if scenario.startswith("warm") else cold, radius_cm=radius)]
        for source in sources:
            simulator.add_source(source)
            interventions.append([experiment_id, 0, "add", source.source_id, source.x_cm, source.y_cm, source.temperature_c])
        removal_step = int(duration_s * 0.65 / environment.sampling_interval_s)
        for step in range(int(duration_s / environment.sampling_interval_s) + 1):
            time_ms = int(round(step * environment.sampling_interval_s * 1000))
            if step == removal_step:
                simulator.remove_source(sources[0].source_id)
                interventions.append([experiment_id, time_ms, "remove", sources[0].source_id, "", "", ""])
            sampled = simulator.sample(sensors)
            for sensor in sensors:
                observations.append([experiment_id, time_ms, sensor.sensor_id,
                                     np.nan, float(sampled[sensor.sensor_id] + rng.normal(0, 0.025)), True])
            if step < int(duration_s / environment.sampling_interval_s):
                simulator.step(environment.sampling_interval_s)
        configuration = {
            "data_origin": "mock", "seed": seed, "scenario": scenario,
            "environment": asdict(environment), "sensors": [asdict(s) for s in sensors],
            "noise_std_c": 0.025,
            "schema_version": 2, "raw_value_note": "No hardware ADC is simulated; raw values are unavailable",
            "coordinates_status": "mock_placeholders" if any(not s.coordinates_confirmed for s in sensors) else "configured",
            "limitations": "Diffusion-only synthetic chamber; not physical measurements",
        }
        # Fixed start_time makes regenerated datasets reproducible byte-for-byte.
        metadata.append([experiment_id, "2026-01-01T00:00:00+00:00", environment.ambient_temp_c,
                         environment.sampling_interval_s, "", json.dumps(configuration, sort_keys=True), split])
    for name, rows, columns in [("observations", observations, OBSERVATION_COLUMNS),
                                ("interventions", interventions, INTERVENTION_COLUMNS),
                                ("experiments", metadata, EXPERIMENT_COLUMNS)]:
        pd.DataFrame(rows, columns=columns).to_csv(directory / f"{name}.csv", index=False)
    return directory
