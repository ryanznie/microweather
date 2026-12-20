"""Evaluate held-out experiments against actual sensor rows, retaining provenance."""

import argparse
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import pandas as pd
import plotly.express as px

from core.config import ROOT
from evaluation.data import load_dataset
from evaluation.metrics import comparison_metrics
from evaluation.reconstruction import reconstruction_metrics
from features.geometry import validate_geometry
from features.temporal import aligned_targets, observation_matrix, regular_window
from models.persistence import PersistenceModel
from models.physics import PhysicsModel


def evaluate_models(model, observations, interventions, experiments, split="all", stride=5):
    if stride < 1:
        raise ValueError("Stride must be >=1")
    selected = experiments[experiments["split"].isin(["validation", "test"] if split == "all" else [split])]
    if selected.empty:
        raise ValueError("No held-out experiments for the selected split")
    overlaps = set(selected["experiment_id"].astype(str)) & set(model.training_experiment_ids)
    if overlaps:
        raise ValueError(f"Held-out experiment IDs overlap model training: {sorted(overlaps)}")
    baseline = PersistenceModel(model.sensor_ids)
    physics = PhysicsModel(model.sensors, model.environment).fit(observations, interventions, experiments)
    results = []
    # Held-out ambient conditions are known covariates, never fitted statistics.
    model.experiment_metadata.update({str(r["experiment_id"]): r for r in selected.to_dict("records")})
    for metadata in selected.to_dict("records"):
        experiment_id = str(metadata["experiment_id"])
        if not np.isclose(float(metadata["sampling_interval_s"]), model.sampling_interval_s):
            raise ValueError("Evaluation sampling interval differs from training")
        validate_geometry(metadata, model.sensors, model.environment)
        rows = observations[observations["experiment_id"].astype(str) == experiment_id]
        if rows.empty:
            continue
        matrix = observation_matrix(rows, model.sensor_ids)
        for at_ms in matrix.index[::stride]:
            target_times = np.asarray(model.horizons_s) * 1000 + at_ms
            if target_times.max() > matrix.index.max():
                continue
            try:
                regular_window(matrix, int(at_ms), model.history_snapshots, model.sampling_interval_s)
            except ValueError:
                continue
            try:
                truth, actual_target_times = aligned_targets(matrix, int(at_ms), model.horizons_s, model.sampling_interval_s)
            except ValueError:
                continue
            history = rows[rows["timestamp_ms"] <= at_ms]
            for model_name, forecaster in [("persistence", baseline), ("physics", physics), ("ridge", model)]:
                started = perf_counter()
                forecasts = forecaster.predict(history, interventions, model.horizons_s)
                inference_ms = (perf_counter() - started) * 1000
                for record in forecasts.to_dict("records"):
                    horizon_index = model.horizons_s.index(record["horizon_s"])
                    sensor_index = model.sensor_ids.index(record["sensor_id"])
                    results.append({
                        "experiment_id": experiment_id, "split": metadata["split"],
                        "data_origin": metadata["data_origin"], "model": model_name,
                        "timestamp_ms": int(at_ms), "target_timestamp_ms": int(actual_target_times[horizon_index]),
                        "requested_target_timestamp_ms": int(at_ms + record["horizon_s"] * 1000),
                        "horizon_s": record["horizon_s"], "sensor_id": record["sensor_id"],
                        "prediction_c": record["temperature_c"], "actual_c": float(truth[horizon_index, sensor_index]),
                        "inference_ms": inference_ms,
                    })
    if not results:
        raise ValueError("No complete held-out windows; collect longer experiments or inspect missing readings")
    predictions = pd.DataFrame(results)
    return predictions, comparison_metrics(predictions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/ridge.pkl")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/synthetic/mock")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--split", choices=["validation", "test", "all"], default="all")
    parser.add_argument("--stride", type=int, default=5, help="Evaluate every Nth snapshot, retaining chronological histories")
    args = parser.parse_args(argv)
    if not args.model.exists():
        parser.error("Model missing. Run uv run python train.py --mock first.")
    with args.model.open("rb") as handle:
        model = pickle.load(handle)
    observations, interventions, experiments = load_dataset(args.data_dir)
    predictions, metrics = evaluate_models(model, observations, interventions, experiments, args.split, args.stride)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    selected_splits = ["validation", "test"] if args.split == "all" else [args.split]
    reconstructed = reconstruction_metrics(observations, experiments[experiments["split"].isin(selected_splits)], args.stride)
    reconstructed.to_csv(args.output_dir / "reconstruction.csv", index=False)
    example_id = predictions["experiment_id"].iloc[0]
    example = predictions[(predictions["experiment_id"] == example_id)
                          & (predictions["sensor_id"] == model.sensor_ids[0])
                          & (predictions["horizon_s"] == max(model.horizons_s))].copy()
    example["target_time_s"] = example["target_timestamp_ms"] / 1000
    series = example.rename(columns={"prediction_c": "temperature_c", "model": "series"})
    actual = example.drop_duplicates("target_time_s").copy()
    actual["temperature_c"], actual["series"] = actual["actual_c"], "ground truth sensor value"
    plot_data = pd.concat([series, actual], ignore_index=True)
    origin = example["data_origin"].iloc[0]
    figure = px.line(plot_data, x="target_time_s", y="temperature_c", color="series",
                     title=f"{origin.upper()} · {example_id} · {model.sensor_ids[0]} · {max(model.horizons_s):g}s forecast",
                     labels={"temperature_c": "Temperature (°C)", "target_time_s": "Experiment time (s)"})
    figure.write_html(args.output_dir / "forecast.html", include_plotlyjs=True)
    print(metrics.to_string(index=False))
    print(f"\nSaved predictions.csv, metrics.csv, reconstruction.csv and forecast.html to {args.output_dir}")
    if "mock" in predictions["data_origin"].values:
        print("Mock results describe behavior under simulation. Physical accuracy requires measured held-out runs.")


if __name__ == "__main__":
    main()
