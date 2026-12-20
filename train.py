"""Train only on experiments labeled train; default data generation is explicit."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle

from core.config import ROOT, Sensor, load_environment, load_models_config
from evaluation.data import load_dataset
from evaluation.mock_data import generate_mock_experiments
from models.ridge import RidgeModel


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Generate reproducible mock experiments before training")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/synthetic/mock")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/ridge.pkl")
    parser.add_argument("--experiments", type=int, default=12)
    parser.add_argument("--duration", type=float, default=360, help="Simulated seconds per mock experiment")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.mock:
        generate_mock_experiments(args.data_dir, args.experiments, args.duration, args.seed)
    observations, interventions, experiments = load_dataset(args.data_dir)
    training = experiments.loc[experiments["split"] == "train"]
    if training.empty:
        parser.error("No experiments labeled train")
    first_run = training.iloc[0]
    recorded = json.loads(first_run.configuration)
    sensors = [Sensor(**item) for item in recorded["sensors"]] if recorded.get("sensors") else None
    recorded_environment = recorded.get("environment", {})
    dimensions = {key: recorded_environment[key] for key in ("width_cm", "height_cm", "depth_cm", "nx", "ny")
                  if key in recorded_environment}
    environment = replace(load_environment(), **dimensions, sampling_interval_s=float(first_run.sampling_interval_s))

    config = load_models_config()
    model = RidgeModel(sensors=sensors, environment=environment, horizons_s=config["horizons_s"],
                       history_snapshots=config["history_snapshots"], alpha=config["ridge_alpha"])
    model.fit(observations, interventions, experiments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(model, handle)
    audit = {
        "model": "ridge", "data_directory": str(args.data_dir.resolve()),
        "training_experiment_ids": model.training_experiment_ids,
        "training_samples": model.training_samples, "horizons_s": model.horizons_s,
        "data_origins": sorted(training.loc[training["experiment_id"].isin(model.training_experiment_ids), "data_origin"].unique()),
        "note": "Preprocessing and model fitted only on training experiments; no physical accuracy claim for mock data",
    }
    args.output.with_name("training.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({**audit, "artifact": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
