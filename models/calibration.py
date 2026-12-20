"""Fit effective physics rates using training-experiment sensor observations only.

This is parameter fitting, not evidence of real-world predictive accuracy. The
initial field is estimated by IDW from the first available input-sensor snapshot;
interpolated temperatures are never targets in the optimization objective.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from core.config import Environment, Sensor, load_environment, load_sensors
from core.contracts import Source
from core.schema import normalize_interventions
from features.geometry import validate_geometry
from simulation.heat_equation import HeatSimulator
from simulation.reconstruction import idw_reconstruct

PARAMETER_NAMES = ["alpha_cm2_s", "heat_loss_per_s", "source_coupling_per_s"]
LOWER_BOUNDS = np.array([0.0001, 0.0, 0.0])
UPPER_BOUNDS = np.array([2.0, 0.05, 0.2])


@dataclass
class _Experiment:
    experiment_id: str
    data_origin: str
    environment: Environment
    sensors: list[Sensor]
    excluded_sensor_ids: list[str]
    initial_field: np.ndarray
    initial_time_ms: float
    initial_sources: list[Source]
    events: list[tuple[float, str, Source | str]]
    targets: list[tuple[float, dict[str, float]]]


def _configuration(value):
    config = json.loads(value) if isinstance(value, str) else value
    if not isinstance(config, dict) or config.get("data_origin") not in {"mock", "measured"}:
        raise ValueError("Every calibration experiment must declare mock or measured data_origin")
    return config


def _source(value, default_radius=3.0):
    source = Source(
        source_id=str(value["source_id"]),
        x_cm=float(value["x_cm"]),
        y_cm=float(value["y_cm"]),
        temperature_c=float(value.get("temperature_c", value.get("initial_source_temp_c", value.get("source_temp_c")))),
        radius_cm=float(value.get("radius_cm", default_radius)),
        strength=float(value.get("strength", 1.0)),
        active=bool(value.get("active", True)),
    )
    if not all(math.isfinite(v) for v in (
        source.x_cm, source.y_cm, source.temperature_c, source.radius_cm, source.strength
    )) or source.radius_cm <= 0 or source.strength < 0:
        raise ValueError("Invalid source parameters in experiment metadata")
    return source


def _prepare(observations, interventions, metadata, base_environment, fallback_sensors, max_samples, max_duration_s):
    prepared = []
    for row in metadata.itertuples(index=False):
        config = _configuration(row.configuration)
        sensor_list = [Sensor(**item) for item in config.get("sensors", [])] or fallback_sensors
        sensors = [s for s in sensor_list if s.enabled and s.role == "input"]
        if not sensors or len({s.sensor_id for s in sensors}) != len(sensors):
            raise ValueError("Calibration needs input sensors with unique IDs")
        excluded = [s.sensor_id for s in sensor_list if s.role != "input" or not s.enabled]
        # Metadata rates are deliberately replaced during fitting. Geometry,
        # ambient conditions and collection timing belong to each experiment.
        experiment_env = Environment(**{
            **asdict(base_environment),
            **config.get("environment", {}),
            "ambient_temp_c": float(row.ambient_temp_c),
        })
        validate_geometry({"configuration": config}, sensors, experiment_env)
        sensor_ids = [s.sensor_id for s in sensors]
        frame = observations[
            (observations["experiment_id"] == row.experiment_id)
            & observations["sensor_id"].isin(sensor_ids)
        ].copy()
        valid = frame["valid"].astype(str).str.lower().isin(["true", "1"])
        frame["temperature_c"] = pd.to_numeric(frame["temperature_c"], errors="coerce")
        frame["timestamp_ms"] = pd.to_numeric(frame["timestamp_ms"], errors="coerce")
        if not np.isfinite(frame["timestamp_ms"]).all() or (frame["timestamp_ms"] < 0).any():
            raise ValueError("Observation timestamps must be finite and nonnegative")
        frame = frame[valid & np.isfinite(frame["temperature_c"])].sort_values("timestamp_ms")
        if frame.duplicated(["timestamp_ms", "sensor_id"]).any():
            raise ValueError("Duplicate sensor readings at a calibration timestamp")
        if frame.empty:
            raise ValueError(f"No usable input readings in {row.experiment_id}")
        start_ms = float(frame["timestamp_ms"].min())
        if max_duration_s is not None:
            frame = frame[frame["timestamp_ms"] <= start_ms + max_duration_s * 1000]
        snapshots = frame.pivot(index="timestamp_ms", columns="sensor_id", values="temperature_c")
        if len(snapshots) < 3:
            raise ValueError("Each calibration experiment needs at least three observed timestamps")
        first = snapshots.iloc[0].dropna().to_dict()
        initial_field = idw_reconstruct(first, sensors, experiment_env)
        indices = np.unique(np.linspace(0, len(snapshots) - 1, min(max_samples, len(snapshots))).astype(int))
        targets = [(float(timestamp), sample.dropna().to_dict()) for timestamp, sample in snapshots.iloc[indices].iterrows()]
        initial_sources = [_source(source) for source in config.get("initial_sources", [])]
        radius = float(config.get("source_radius_cm", 3.0))
        events = []
        event_frame = interventions[interventions["experiment_id"] == row.experiment_id].sort_values("timestamp_ms", kind="stable")
        for event in event_frame.itertuples(index=False):
            timestamp = float(event.timestamp_ms)
            if not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError("Intervention timestamps must be finite and nonnegative")
            if timestamp > targets[-1][0]:
                continue
            if event.event == "add":
                source = _source({
                    "source_id": event.source_id, "x_cm": event.x_cm, "y_cm": event.y_cm,
                    "initial_source_temp_c": event.initial_source_temp_c,
                }, radius)
                events.append((timestamp, "add", source))
            elif event.event == "remove":
                events.append((timestamp, "remove", str(event.source_id)))
            else:
                raise ValueError(f"Unknown intervention event: {event.event}")
        prepared.append(_Experiment(
            experiment_id=str(row.experiment_id), data_origin=config["data_origin"],
            environment=experiment_env, sensors=sensors, excluded_sensor_ids=excluded,
            initial_field=initial_field, initial_time_ms=start_ms, initial_sources=initial_sources,
            events=events, targets=targets,
        ))
    return prepared


def _stable_environment(base, parameters, all_sources):
    values = dict(zip(PARAMETER_NAMES, map(float, parameters)))
    dx, dy = base.width_cm / (base.nx - 1), base.height_cm / (base.ny - 1)
    # Summing all declared strengths overbounds every overlap, including sources
    # that are removed before another is added. Substeps stay stable throughout
    # optimization even when a candidate rate is near an upper bound.
    maximum_gain = values["source_coupling_per_s"] * sum(s.strength for s in all_sources if s.active)
    rate = 2 * values["alpha_cm2_s"] * (1 / dx**2 + 1 / dy**2) + values["heat_loss_per_s"] + maximum_gain
    dt = min(base.dt_s, 0.9 / rate) if rate > 0 else base.dt_s
    return replace(base, **values, dt_s=dt)


def _residuals(parameters, experiments):
    residuals = []
    for experiment in experiments:
        sources = experiment.initial_sources + [event[2] for event in experiment.events if event[1] == "add"]
        env = _stable_environment(experiment.environment, parameters, sources)
        sim = HeatSimulator(env, experiment.initial_field)
        for source in experiment.initial_sources:
            sim.add_source(source)
        event_index = 0
        current_ms = experiment.initial_time_ms
        for target_ms, measured in experiment.targets:
            while event_index < len(experiment.events) and experiment.events[event_index][0] <= target_ms:
                timestamp, action, source = experiment.events[event_index]
                if timestamp > current_ms:
                    sim.step((timestamp - current_ms) / 1000)
                    current_ms = timestamp
                if action == "add":
                    sim.add_source(source)
                else:
                    sim.remove_source(source)
                event_index += 1
            if target_ms > current_ms:
                sim.step((target_ms - current_ms) / 1000)
                current_ms = target_ms
            predicted = sim.sample(experiment.sensors)
            residuals.extend(predicted[sensor_id] - value for sensor_id, value in measured.items())
    return np.asarray(residuals)


def calibrate_physics(
    observations,
    interventions,
    experiments,
    *,
    environment=None,
    sensors=None,
    experiment_ids=None,
    max_samples=24,
    max_nfev=30,
    max_duration_s=None,
):
    """Fit three nonnegative effective rates and return a JSON-serializable report.

    Without experiment_ids, every observation's experiment is selected and must
    have split='train'. Explicit IDs select a subset; validation, test and sensor
    calibration splits are always refused. Validation-role readings are excluded
    from initialization and residuals even if present in observations.
    """
    if max_samples < 3 or max_nfev < 1:
        raise ValueError("max_samples must be >= 3 and max_nfev >= 1")
    if max_duration_s is not None and (not math.isfinite(max_duration_s) or max_duration_s <= 0):
        raise ValueError("max_duration_s must be finite and positive")
    env = environment or load_environment()
    sensor_list = list(sensors if sensors is not None else load_sensors())
    interventions = normalize_interventions(interventions)
    for frame, columns in (
        (observations, {"experiment_id", "timestamp_ms", "sensor_id", "temperature_c", "valid"}),
        (interventions, {"experiment_id", "timestamp_ms", "event", "source_id", "x_cm", "y_cm", "initial_source_temp_c"}),
        (experiments, {"experiment_id", "split", "configuration", "ambient_temp_c"}),
    ):
        if not columns.issubset(frame.columns):
            raise ValueError(f"Missing calibration columns: {sorted(columns - set(frame.columns))}")
    if experiments["experiment_id"].duplicated().any():
        raise ValueError("Duplicate experiment metadata")
    selected = list(dict.fromkeys(experiment_ids if experiment_ids is not None else observations["experiment_id"].unique()))
    if not selected:
        raise ValueError("Select at least one training experiment")
    metadata = experiments[experiments["experiment_id"].isin(selected)]
    if set(selected) != set(metadata["experiment_id"]):
        raise ValueError("Every selected observation experiment needs metadata")
    if not (metadata["split"] == "train").all():
        raise ValueError("Physics calibration accepts training experiments only; held-out splits are forbidden")
    prepared = _prepare(observations, interventions, metadata, env, sensor_list, max_samples, max_duration_s)
    initial = np.clip([getattr(env, name) for name in PARAMETER_NAMES], LOWER_BOUNDS + 1e-10, UPPER_BOUNDS - 1e-10)
    initial_residuals = _residuals(initial, prepared)
    result = least_squares(
        _residuals, initial, args=(prepared,), bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
        x_scale=np.array([0.12, 0.003, 0.03]), loss="soft_l1", f_scale=0.1,
        max_nfev=max_nfev,
    )
    residuals = _residuals(result.x, prepared)
    all_sources = [s for experiment in prepared for s in (
        experiment.initial_sources + [event[2] for event in experiment.events if event[1] == "add"]
    )]
    fitted_env = _stable_environment(env, result.x, all_sources)
    origins = sorted({experiment.data_origin for experiment in prepared})
    return {
        "environment": asdict(fitted_env),
        "fit_experiment_ids": [experiment.experiment_id for experiment in prepared],
        "data_origin": origins[0] if len(origins) == 1 else "mixed",
        "data_origins": origins,
        "fit_split": "train",
        "parameters": dict(zip(PARAMETER_NAMES, map(float, result.x))),
        "parameter_bounds": {name: [float(lower), float(upper)] for name, lower, upper in zip(PARAMETER_NAMES, LOWER_BOUNDS, UPPER_BOUNDS)},
        "converged": bool(result.success),
        "optimizer_message": str(result.message),
        "function_evaluations": int(result.nfev),
        "robust_cost": float(result.cost),
        "training_rmse_c": float(np.sqrt(np.mean(residuals**2))),
        "initial_training_rmse_c": float(np.sqrt(np.mean(initial_residuals**2))),
        "sensor_targets": int(len(residuals)),
        "timepoints_by_experiment": {experiment.experiment_id: len(experiment.targets) for experiment in prepared},
        "input_sensor_ids": {experiment.experiment_id: [s.sensor_id for s in experiment.sensors] for experiment in prepared},
        "excluded_sensor_ids": {experiment.experiment_id: experiment.excluded_sensor_ids for experiment in prepared},
        "initial_state_assumption": "IDW from first available input-sensor snapshot; not measured field ground truth",
        "source_assumption": "Logged source temperatures remain fixed while active; event radius defaults to configuration source_radius_cm or 3 cm",
        "limitations": [
            "Training fit error is not a held-out forecast accuracy estimate",
            "Effective rates may be weakly identifiable from sparse observations",
            "The diffusion-only model omits convection, buoyancy and bottle cooling",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/calibration.json"))
    parser.add_argument("--experiment-id", action="append", dest="experiment_ids")
    parser.add_argument("--max-experiments", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=24)
    parser.add_argument("--max-nfev", type=int, default=30)
    parser.add_argument("--max-duration", type=float, default=None, help="Seconds used from each experiment's initial observation")
    args = parser.parse_args(argv)
    from evaluation.data import load_dataset

    observations, interventions, experiments = load_dataset(args.data_dir)
    if args.max_experiments < 1:
        parser.error("--max-experiments must be positive")
    selected = args.experiment_ids
    if selected is None:
        selected = experiments.loc[experiments["split"] == "train", "experiment_id"].iloc[:args.max_experiments].tolist()
    result = calibrate_physics(
        observations, interventions, experiments, experiment_ids=selected,
        max_samples=args.max_samples, max_nfev=args.max_nfev, max_duration_s=args.max_duration,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "data_origin": result["data_origin"],
                      "fit_experiment_ids": result["fit_experiment_ids"], "converged": result["converged"],
                      "training_rmse_c": result["training_rmse_c"]}, indent=2))


if __name__ == "__main__":
    main()
