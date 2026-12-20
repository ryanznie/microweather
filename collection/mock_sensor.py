"""Collect simulated sensor data with explicit mock provenance."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import time

import numpy as np

from collection.storage import ExperimentStore
from core.config import load_environment, load_hardware_config, load_sensors
from core.contracts import Source


def generate_mock_experiment(
    output,
    experiment_id="MOCK01",
    duration_s=300,
    seed=42,
    split="train",
    realtime=False,
    environment=None,
    sensors=None,
    hardware=None,
):
    """Write a repeatable warm/remove/cold experiment, returning its directory.

    Simulation time advances immediately unless realtime=True. CSV start_time
    records generation time; elapsed timestamps record simulation time.
    """
    from simulation.heat_equation import HeatSimulator

    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive and finite")
    environment = environment or load_environment()
    sensors = sensors if sensors is not None else load_sensors()
    store = ExperimentStore(output, sensors, hardware=hardware)
    store.start_experiment(
        experiment_id,
        data_origin="mock",
        ambient_temp_c=environment.ambient_temp_c,
        sampling_interval_s=environment.sampling_interval_s,
        split=split,
        configuration={"environment": asdict(environment), "seed": seed, "noise_std_c": 0.03, "elapsed_clock": "simulation"},
    )
    simulator = HeatSimulator(environment)
    rng = np.random.default_rng(seed)
    warm = Source("warm-left", environment.width_cm * 0.2, environment.height_cm / 2, 42.0)
    cold = Source("cold-right", environment.width_cm * 0.8, environment.height_cm / 2, 8.0)
    schedule = [(0.0, "add", warm), (duration_s / 2, "remove", warm), (duration_s * 2 / 3, "add", cold)]
    next_event = 0
    steps = int(math.floor(duration_s / environment.sampling_interval_s)) + 1
    target_wall = time.monotonic()
    for step in range(steps):
        target_s = step * environment.sampling_interval_s
        while next_event < len(schedule) and schedule[next_event][0] <= target_s:
            event_s, event, source = schedule[next_event]
            if event_s > simulator.time_s:
                simulator.step(event_s - simulator.time_s)
            if event == "add":
                simulator.add_source(source)
            else:
                simulator.remove_source(source.source_id)
            store.log_intervention(experiment_id, round(event_s * 1000), event, source.source_id, source.x_cm, source.y_cm, source.temperature_c)
            next_event += 1
        if target_s > simulator.time_s:
            simulator.step(target_s - simulator.time_s)
        sampled = simulator.sample(sensors)
        readings = {sensor.sensor_id: float(sampled[sensor.sensor_id] + rng.normal(0, 0.03) - sensor.offset_c)
                    for sensor in sensors if sensor.enabled}
        store.append_observations(experiment_id, round(target_s * 1000), readings)
        if realtime and step + 1 < steps:
            target_wall += environment.sampling_interval_s
            time.sleep(max(0, target_wall - time.monotonic()))
    return Path(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", default="MOCK01")
    parser.add_argument("--duration", type=float, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    parser.add_argument("--sensors-config")
    parser.add_argument("--hardware-config")
    parser.add_argument("--split", choices=["train", "validation", "test", "calibration"], default="train")
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    hardware = load_hardware_config(args.hardware_config)
    path = generate_mock_experiment(args.output or hardware["default_data_directory"], args.experiment_id,
                                    args.duration, args.seed, args.split, args.realtime,
                                    sensors=load_sensors(args.sensors_config), hardware=hardware)
    print(f"Saved MOCK data to {path}; these are simulated readings, not physical measurements.")


if __name__ == "__main__":
    main()
