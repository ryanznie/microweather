"""Train and evaluate the optional CNN on simulated field truth only.

uv run python -m simulation.generate_data --trajectories 12 --steps 120
uv run --extra neural python train_cnn.py --epochs 3
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from models.cnn import CNNFieldSurrogate, SyntheticFieldDataset, TEMPERATURE_SCALE_C, load_synthetic_fields, torch
from torch import nn
from torch.utils.data import DataLoader


def field_metrics(model, dataset, batch_size=32):
    """Compare predictions and persistence against simulated future fields."""
    totals = {}
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=batch_size):
            predictions = model(batch["inputs"])
            truth = batch["target"]
            for model_name, prediction in (("cnn", predictions), ("persistence", batch["inputs"][:, :1])):
                difference = (prediction - truth) * TEMPERATURE_SCALE_C
                for horizon in torch.unique(batch["horizon_s"]).tolist():
                    errors = difference[batch["horizon_s"] == horizon]
                    stats = totals.setdefault((model_name, float(horizon)), [0.0, 0.0, 0, 0])
                    stats[0] += errors.abs().sum().item()
                    stats[1] += (errors**2).sum().item()
                    stats[2] += errors.numel()
                    stats[3] += len(errors)
    return [{
        "model": name, "split": dataset.split, "horizon_s": horizon,
        "mae_c": absolute / count, "rmse_c": (squared / count) ** 0.5,
        "pairs": pairs, "field_values": count,
    } for (name, horizon), (absolute, squared, count, pairs) in sorted(totals.items())]


def train_field_cnn(dataset_path, output="artifacts/cnn.pt", epochs=3, batch_size=32, width=16, learning_rate=1e-3, seed=42, max_pairs_per_split=1000, threads=2):
    if epochs < 1 or batch_size < 1 or threads < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs, batch size, threads and learning rate must be positive")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    data = load_synthetic_fields(dataset_path)
    datasets = {split: SyntheticFieldDataset(data, split, max_pairs=max_pairs_per_split, seed=seed) for split in ("train", "validation", "test")}
    if any(datasets[a].trajectory_ids & datasets[b].trajectory_ids for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Trajectory leakage across splits")
    train_horizons = sorted({float(data["pair_horizon_s"][index]) for index in datasets["train"].pair_indices})
    for split, dataset in datasets.items():
        present = {float(data["pair_horizon_s"][index]) for index in dataset.pair_indices}
        if not present.issubset(train_horizons):
            raise ValueError(f"{split} contains an untrained forecast horizon")
    model = CNNFieldSurrogate(width, train_horizons)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    best_loss = float("inf")
    best_state = None
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total, examples = 0.0, 0
        for batch in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch["inputs"]), batch["target"])
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(batch["inputs"])
            examples += len(batch["inputs"])
        validation = [row for row in field_metrics(model, datasets["validation"], batch_size) if row["model"] == "cnn"]
        validation_mse = sum(row["rmse_c"] ** 2 * row["field_values"] for row in validation) / sum(row["field_values"] for row in validation)
        if validation_mse < best_loss:
            best_loss = validation_mse
            best_state = deepcopy(model.state_dict())
        history.append({"epoch": epoch, "train_mse_c2": loss_total / examples * TEMPERATURE_SCALE_C**2, "validation_mse_c2": validation_mse})
    model.load_state_dict(best_state)
    # Test trajectories are evaluated only after checkpoint selection on validation.
    metrics = [row for dataset in datasets.values() for row in field_metrics(model, dataset, batch_size)]
    report = {
        "data_origin": "simulation", "evaluation_target": "simulated future fields",
        "physical_validation": False,
        "source_assumption": "Current sources persist; pairs crossing future interventions are excluded.",
        "seed": seed, "epochs": epochs, "width": width, "horizons_s": train_horizons,
        "dataset": str(dataset_path), "training_seconds": time.perf_counter() - started,
        "splits": {split: {"trajectory_ids": sorted(dataset.trajectory_ids), "eligible_pairs": dataset.eligible_pair_count, "used_pairs": len(dataset)} for split, dataset in datasets.items()},
        "history": history, "metrics": metrics,
    }
    output = Path(output)
    model.save(output, metadata={"seed": seed, "epochs": epochs, "dataset": str(dataset_path), "physical_validation": False})
    report_path = output.with_suffix(".metrics.json")
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic/fields.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/cnn.pt"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pairs-per-split", type=int, default=1000, help="Deterministic sample cap; use a larger value for full training")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if not args.dataset.is_file():
        parser.error("Generate simulated fields first: uv run python -m simulation.generate_data --trajectories 12 --steps 120")
    report = train_field_cnn(args.dataset, args.output, args.epochs, args.batch_size, args.width, args.learning_rate, args.seed, args.max_pairs_per_split, args.threads)
    print(json.dumps({"checkpoint": str(args.output), "report": str(args.output.with_suffix('.metrics.json')), "data_origin": "simulation", "physical_validation": False, "test_metrics": [row for row in report["metrics"] if row["split"] == "test"]}, indent=2))


if __name__ == "__main__":
    main()
