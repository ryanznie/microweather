"""Optional CNN surrogate trained only on simulated temperature-field truth.

This is a field model, separate from the sparse-sensor forecasting interface.
It predicts a future field conditional on the current sources remaining active.
Interpolated measured sensor fields must never be used as training truth.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import Dataset
except ImportError as exc:
    raise ImportError("CNN support is optional. Install it with `uv sync --extra neural`.") from exc

from core.config import Environment
from core.contracts import Source
from simulation.heat_equation import HeatSimulator

TEMPERATURE_SCALE_C = 20.0
FEATURE_NAMES = (
    "temperature_anomaly", "source_gain", "source_forcing_anomaly", "ambient",
    "diffusivity", "heat_loss", "source_coupling", "horizon", "dx", "dy",
)
HORIZON_CHANNEL = FEATURE_NAMES.index("horizon")
FEATURE_VERSION = 1


def field_features(field, environment, source_gain, source_target_c, horizon_s):
    """Build fixed physical scalings; no statistics are fitted to held-out data."""
    field = np.asarray(field, dtype=np.float32)
    shape = (environment.ny, environment.nx)
    source_gain = np.asarray(source_gain, dtype=np.float32)
    source_target_c = np.asarray(source_target_c, dtype=np.float32)
    if any(array.shape != shape or not np.isfinite(array).all() for array in (field, source_gain, source_target_c)):
        raise ValueError(f"Field and source maps must be finite arrays of shape {shape}")
    if not math.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("horizon_s must be positive and finite")
    ambient = environment.ambient_temp_c
    constant = lambda value: np.full(shape, value, dtype=np.float32)
    return np.stack([
        (field - ambient) / TEMPERATURE_SCALE_C,
        source_gain / 0.05,
        source_gain * (source_target_c - ambient) / (0.05 * TEMPERATURE_SCALE_C),
        constant((ambient - 22) / 10),
        constant(environment.alpha_cm2_s / 0.4),
        constant(environment.heat_loss_per_s / 0.006),
        constant(environment.source_coupling_per_s / 0.05),
        constant(horizon_s / 60),
        constant(environment.width_cm / (environment.nx - 1) / 2),
        constant(environment.height_cm / (environment.ny - 1) / 2),
    ]).astype(np.float32)


def active_sources_at(configuration, timestamp_s):
    """Replay only interventions already observed at the forecast origin."""
    sources = {item["source_id"]: Source(**item) for item in configuration.get("initial_sources", [])}
    for event in sorted(configuration.get("interventions", []), key=lambda item: item["timestamp_s"]):
        if event["timestamp_s"] > timestamp_s + 1e-9:
            break
        if event["event"] == "remove":
            sources.pop(event["source_id"], None)
        elif event["event"] == "add":
            source = Source(**event["source"])
            sources[source.source_id] = source
        else:
            raise ValueError("Unknown synthetic intervention event")
    return list(sources.values())


def load_synthetic_fields(path_or_arrays):
    if isinstance(path_or_arrays, Mapping):
        data = dict(path_or_arrays)
    else:
        with np.load(path_or_arrays, allow_pickle=False) as archive:
            data = dict(archive)
    if str(np.asarray(data.get("data_origin", "")).item()) != "simulation":
        raise ValueError("CNN training accepts simulated field truth only")
    required = {
        "fields", "time_s", "trajectory_ids", "splits", "configurations_json",
        "pair_trajectory_index", "pair_start_index", "pair_target_index", "pair_horizon_s",
    }
    if not required.issubset(data):
        raise ValueError(f"Missing synthetic arrays: {sorted(required - data.keys())}")
    fields = data["fields"]
    if fields.ndim != 4 or not np.isfinite(fields).all():
        raise ValueError("Expected finite fields[trajectory,time,y,x]")
    trajectories, times, _, _ = fields.shape
    if any(len(data[name]) != trajectories for name in ("trajectory_ids", "splits", "configurations_json")):
        raise ValueError("Every trajectory needs an ID, split and configuration")
    if len(set(data["trajectory_ids"].tolist())) != trajectories:
        raise ValueError("Trajectory IDs must be unique")
    if set(data["splits"].tolist()) != {"train", "validation", "test"}:
        raise ValueError("Require separate train, validation and test trajectories")
    if len(data["time_s"]) != times or not np.all(np.diff(data["time_s"]) > 0):
        raise ValueError("time_s must strictly increase and match field snapshots")
    pair_names = ("pair_trajectory_index", "pair_start_index", "pair_target_index", "pair_horizon_s")
    if len({len(data[name]) for name in pair_names}) != 1:
        raise ValueError("Supervised pair indices have inconsistent lengths")
    trajectory, start, target = [np.asarray(data[name]) for name in pair_names[:3]]
    if any(not np.issubdtype(array.dtype, np.integer) for array in (trajectory, start, target)):
        raise ValueError("Supervised pair indices must be integers")
    if np.any(trajectory < 0) or np.any(trajectory >= trajectories) or np.any(start < 0) or np.any(target >= times) or np.any(target <= start):
        raise ValueError("Supervised pair indices are out of bounds")
    if not np.allclose(data["time_s"][target] - data["time_s"][start], data["pair_horizon_s"]):
        raise ValueError("Supervised pair horizons do not match snapshot times")
    return data


class SyntheticFieldDataset(Dataset):
    """Pairs from complete trajectories in exactly one split.

    A pair crossing an intervention after its start is excluded: that event is
    not known at prediction time. Source maps include events at/before the start.
    """

    def __init__(self, path_or_arrays, split, max_pairs=None, seed=42):
        self.data = load_synthetic_fields(path_or_arrays)
        if split not in {"train", "validation", "test"}:
            raise ValueError("Unknown trajectory split")
        if max_pairs is not None and max_pairs < 1:
            raise ValueError("max_pairs must be positive")
        self.split = split
        self.configurations = [json.loads(value) for value in self.data["configurations_json"]]
        if any(config.get("data_origin") != "simulation" for config in self.configurations):
            raise ValueError("Every trajectory must retain simulation provenance")
        self.environments = [Environment(**config["parameters"]) for config in self.configurations]
        if any((env.ny, env.nx) != self.data["fields"].shape[-2:] for env in self.environments):
            raise ValueError("Trajectory geometry does not match its fields")
        pair_trajectory = self.data["pair_trajectory_index"]
        candidates = np.flatnonzero(self.data["splits"][pair_trajectory] == split)
        eligible = []
        for index in candidates:
            trajectory = int(pair_trajectory[index])
            start_s = self.data["time_s"][self.data["pair_start_index"][index]]
            end_s = self.data["time_s"][self.data["pair_target_index"][index]]
            crossing = any(start_s < item["timestamp_s"] <= end_s for item in self.configurations[trajectory].get("interventions", []))
            if not crossing:
                eligible.append(index)
        self.eligible_pair_count = len(eligible)
        if max_pairs is not None and len(eligible) > max_pairs:
            eligible = np.random.default_rng(seed).choice(eligible, max_pairs, replace=False).tolist()
        self.pair_indices = np.asarray(sorted(eligible), dtype=int)
        if not len(self.pair_indices):
            raise ValueError(f"No causal field pairs in {split}; generate longer trajectories")
        self.trajectory_ids = set(self.data["trajectory_ids"][self.data["splits"] == split].tolist())
        self._source_map_cache = {}

    def __len__(self):
        return len(self.pair_indices)

    def __getitem__(self, item):
        index = self.pair_indices[item]
        trajectory = int(self.data["pair_trajectory_index"][index])
        start = int(self.data["pair_start_index"][index])
        target = int(self.data["pair_target_index"][index])
        start_s = float(self.data["time_s"][start])
        env = self.environments[trajectory]
        configuration = self.configurations[trajectory]
        state = sum(event["timestamp_s"] <= start_s for event in configuration.get("interventions", []))
        key = (trajectory, state)
        if key not in self._source_map_cache:
            simulator = HeatSimulator(env)
            for source in active_sources_at(configuration, start_s):
                simulator.add_source(source)
            self._source_map_cache[key] = simulator.source_maps()
        gain, target_c = self._source_map_cache[key]
        horizon = float(self.data["pair_horizon_s"][index])
        inputs = field_features(self.data["fields"][trajectory, start], env, gain, target_c, horizon)
        target_field = ((self.data["fields"][trajectory, target] - env.ambient_temp_c) / TEMPERATURE_SCALE_C)[None].astype(np.float32)
        return {"inputs": torch.from_numpy(inputs), "target": torch.from_numpy(target_field), "horizon_s": horizon, "trajectory_index": trajectory}


class CNNFieldSurrogate(nn.Module):
    """Small spatial residual CNN with horizon conditioning and CPU inference."""

    def __init__(self, width=16, horizons_s=(10, 30, 60)):
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        self.width = int(width)
        self.horizons_s = tuple(float(h) for h in horizons_s)
        if not self.horizons_s or any(not math.isfinite(h) or h <= 0 for h in self.horizons_s):
            raise ValueError("Supported horizons must be positive and finite")
        self.network = nn.Sequential(
            nn.Conv2d(len(FEATURE_NAMES), width, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(width, 1, 3, padding=1, padding_mode="replicate"),
        )
        # Start at persistence; training must justify any departure from it.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected [batch,{len(FEATURE_NAMES)},y,x] inputs")
        return inputs[:, :1] + inputs[:, HORIZON_CHANNEL:HORIZON_CHANNEL + 1] * self.network(inputs)

    def predict(self, field, environment, sources=(), horizons_s=(10, 30, 60)):
        """Forecast without modifying the input field, sources or training mode."""
        horizons = tuple(float(h) for h in horizons_s)
        if any(h not in self.horizons_s for h in horizons):
            raise ValueError(f"Checkpoint supports horizons {self.horizons_s}")
        if not horizons:
            return {}
        simulator = HeatSimulator(environment, field)
        for source in sources.values() if isinstance(sources, Mapping) else sources:
            simulator.add_source(source)
        gain, target = simulator.source_maps()
        inputs = np.stack([field_features(field, environment, gain, target, h) for h in horizons])
        device = next(self.parameters()).device
        was_training = self.training
        try:
            self.eval()
            with torch.no_grad():
                predictions = self(torch.from_numpy(inputs).to(device)).cpu().numpy()[:, 0]
        finally:
            self.train(was_training)
        return {h: predictions[i] * TEMPERATURE_SCALE_C + environment.ambient_temp_c for i, h in enumerate(horizons)}

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "feature_version": FEATURE_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "width": self.width,
            "horizons_s": list(self.horizons_s),
            "data_origin": "simulation",
            "state_dict": self.state_dict(),
            "metadata": dict(metadata or {}),
        }, path)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("feature_version") != FEATURE_VERSION or checkpoint.get("data_origin") != "simulation":
            raise ValueError("Unsupported CNN checkpoint feature version or provenance")
        if checkpoint.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError("CNN checkpoint feature channels do not match")
        model = cls(checkpoint["width"], checkpoint["horizons_s"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model
