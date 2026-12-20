"""Reproducible synthetic fields with trajectory splits and supervised pair indices.

Run `uv run python -m simulation.generate_data --trajectories 12 --steps 120`.
The NPZ contains simulation truth only. It never contains physical measurements.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields, replace
import json
from pathlib import Path

import numpy as np

from core.config import Environment, load_environment
from core.contracts import Source
from simulation.heat_equation import HeatSimulator


def generate_dataset(
    trajectories: int = 12,
    steps: int = 120,
    seed: int = 42,
    environment: Environment | None = None,
    horizons_s=(10, 30, 60),
) -> dict[str, np.ndarray]:
    """Return field trajectories and compact supervised-pair indices.

    Splits belong to entire trajectories. Source changes and physical parameters
    are stored in JSON metadata, allowing causal source-map reconstruction. Pair
    indices reference `fields[trajectory, time, y, x]`; they do not duplicate it.
    """
    if trajectories < 3 or steps < 1:
        raise ValueError("Use at least three trajectories and one time step")
    env = environment or load_environment()
    horizons = np.asarray(horizons_s, dtype=float)
    if horizons.size == 0 or not np.isfinite(horizons).all() or np.any(horizons <= 0):
        raise ValueError("Forecast horizons must be finite and positive")
    horizon_steps = horizons / env.sampling_interval_s
    if not np.allclose(horizon_steps, np.round(horizon_steps)):
        raise ValueError("Forecast horizons must be multiples of the sampling interval")
    if np.max(horizon_steps) > steps:
        raise ValueError("Trajectory duration must cover the longest forecast horizon")
    rng = np.random.default_rng(seed)
    shape = (trajectories, steps + 1, env.ny, env.nx)
    temperature_fields = np.empty(shape, dtype=np.float32)
    initial_gains = np.empty((trajectories, env.ny, env.nx), dtype=np.float32)
    initial_targets = np.empty_like(initial_gains)
    parameter_names = [f.name for f in fields(Environment)]
    parameters, configurations = [], []
    x, y = np.meshgrid(
        np.linspace(0, env.width_cm, env.nx), np.linspace(0, env.height_cm, env.ny)
    )
    for trajectory in range(trajectories):
        alpha = rng.uniform(0.04, 0.4)
        loss = rng.uniform(0.0002, 0.006)
        coupling = rng.uniform(0.01, 0.05)
        dx, dy = env.width_cm / (env.nx - 1), env.height_cm / (env.ny - 1)
        conservative_limit = 1 / (2 * alpha * (1 / dx**2 + 1 / dy**2) + loss + 4 * coupling)
        randomized = replace(
            env,
            alpha_cm2_s=float(alpha),
            heat_loss_per_s=float(loss),
            source_coupling_per_s=float(coupling),
            ambient_temp_c=float(rng.uniform(18, 27)),
            dt_s=min(env.dt_s, 0.25, conservative_limit * 0.9),
        )
        initial_field = (
            randomized.ambient_temp_c
            + rng.uniform(-1.5, 1.5)
            + rng.uniform(-1, 1) * (x / env.width_cm - 0.5)
            + rng.uniform(-1, 1) * (y / env.height_cm - 0.5)
        )
        sim = HeatSimulator(randomized, initial_field)

        def random_source(source_id, sign):
            return Source(
                source_id=source_id,
                x_cm=float(rng.uniform(0.1, 0.9) * env.width_cm),
                y_cm=float(rng.uniform(0.1, 0.9) * env.height_cm),
                temperature_c=float(randomized.ambient_temp_c + sign * rng.uniform(4, 25)),
                radius_cm=float(rng.uniform(2, 5)),
                strength=float(rng.uniform(0.5, 1.5)),
            )

        first = random_source("source-0", 1 if trajectory % 2 == 0 else -1)
        second = random_source("source-1", -1 if trajectory % 2 == 0 else 1)
        sim.add_source(first)
        sim.add_source(second)
        initial_sources = [asdict(first), asdict(second)]
        initial_gains[trajectory], initial_targets[trajectory] = sim.source_maps()
        changes = []
        temperature_fields[trajectory, 0] = sim.field
        for index in range(1, steps + 1):
            sim.step(env.sampling_interval_s)
            if index == max(1, steps // 2):
                sim.remove_source(first.source_id)
                changes.append({"timestamp_s": sim.time_s, "event": "remove", "source_id": first.source_id})
            if index == max(2, 3 * steps // 4):
                replacement = random_source("source-2", 1 if trajectory % 2 == 0 else -1)
                sim.add_source(replacement)
                changes.append({"timestamp_s": sim.time_s, "event": "add", "source": asdict(replacement)})
            temperature_fields[trajectory, index] = sim.field
        parameters.append([getattr(randomized, name) for name in parameter_names])
        configurations.append(json.dumps({
            "data_origin": "simulation",
            "initial_sources": initial_sources,
            "interventions": changes,
            "parameters": asdict(randomized),
        }, sort_keys=True))

    permutation = rng.permutation(trajectories)
    validation_count = max(1, trajectories // 5)
    test_count = max(1, trajectories // 5)
    splits = np.full(trajectories, "train", dtype="U10")
    splits[permutation[:validation_count]] = "validation"
    splits[permutation[validation_count:validation_count + test_count]] = "test"
    pair_trajectory, pair_start, pair_target, pair_horizon = [], [], [], []
    for trajectory in range(trajectories):
        for horizon, offset in zip(horizons, np.round(horizon_steps).astype(int)):
            for start in range(steps + 1 - offset):
                pair_trajectory.append(trajectory)
                pair_start.append(start)
                pair_target.append(start + offset)
                pair_horizon.append(horizon)
    return {
        "fields": temperature_fields,
        "time_s": np.arange(steps + 1) * env.sampling_interval_s,
        "trajectory_ids": np.array([f"SIM-{i:05d}" for i in range(trajectories)]),
        "splits": splits,
        "parameters": np.asarray(parameters, dtype=float),
        "parameter_names": np.array(parameter_names),
        "configurations_json": np.array(configurations),
        "initial_source_gain": initial_gains,
        "initial_source_target_c": initial_targets,
        "horizons_s": horizons,
        "pair_trajectory_index": np.asarray(pair_trajectory, dtype=np.int32),
        "pair_start_index": np.asarray(pair_start, dtype=np.int32),
        "pair_target_index": np.asarray(pair_target, dtype=np.int32),
        "pair_horizon_s": np.asarray(pair_horizon, dtype=float),
        "data_origin": np.array("simulation"),
        "seed": np.array(seed),
        "boundary_condition": np.array("zero_normal_flux"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=int, default=12)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic/fields.npz"))
    args = parser.parse_args(argv)
    if args.output.suffix != ".npz":
        parser.error("--output must be an .npz file")
    dataset = generate_dataset(args.trajectories, args.steps, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **dataset)
    counts = {split: int(np.count_nonzero(dataset["splits"] == split)) for split in ("train", "validation", "test")}
    print(json.dumps({
        "output": str(args.output),
        "data_origin": "simulation",
        "field_shape": list(dataset["fields"].shape),
        "trajectory_splits": counts,
        "supervised_pairs": int(len(dataset["pair_start_index"])),
    }, indent=2))


if __name__ == "__main__":
    main()
