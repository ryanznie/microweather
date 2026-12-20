from dataclasses import replace
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="Optional CNN needs uv sync --extra neural")

from core.config import Environment
from core.contracts import Source
from models.cnn import CNNFieldSurrogate, FEATURE_NAMES, SyntheticFieldDataset, field_features
from simulation.generate_data import generate_dataset
from simulation.heat_equation import HeatSimulator


@pytest.fixture(scope="module")
def synthetic_fields():
    return generate_dataset(trajectories=3, steps=90, seed=8, environment=Environment(nx=8, ny=6))


def test_synthetic_pairs_are_disjoint_and_do_not_cross_future_interventions(synthetic_fields):
    datasets = {split: SyntheticFieldDataset(synthetic_fields, split) for split in ("train", "validation", "test")}
    assert not datasets["train"].trajectory_ids & datasets["validation"].trajectory_ids
    assert not datasets["train"].trajectory_ids & datasets["test"].trajectory_ids
    assert not datasets["validation"].trajectory_ids & datasets["test"].trajectory_ids
    for dataset in datasets.values():
        for index in dataset.pair_indices:
            trajectory = synthetic_fields["pair_trajectory_index"][index]
            start = synthetic_fields["time_s"][synthetic_fields["pair_start_index"][index]]
            end = synthetic_fields["time_s"][synthetic_fields["pair_target_index"][index]]
            events = json.loads(synthetic_fields["configurations_json"][trajectory])["interventions"]
            assert not any(start < event["timestamp_s"] <= end for event in events)
        example = dataset[0]
        assert example["inputs"].shape == (len(FEATURE_NAMES), 6, 8)
        assert example["target"].shape == (1, 6, 8)


def test_rejects_measured_field_provenance(synthetic_fields):
    with pytest.raises(ValueError, match="simulated field truth only"):
        SyntheticFieldDataset({**synthetic_fields, "data_origin": np.array("measured")}, "train")


def test_inference_does_not_mutate_field_sources_or_model_mode(tmp_path):
    env = Environment(nx=8, ny=6)
    field = np.full((6, 8), 23.0)
    original = field.copy()
    sources = {"warm": Source("warm", 8, 15, 40)}
    model = CNNFieldSurrogate(width=4)
    model.train()
    prediction = model.predict(field, env, sources)
    assert model.training
    np.testing.assert_array_equal(field, original)
    assert sources == {"warm": Source("warm", 8, 15, 40)}
    assert set(prediction) == {10, 30, 60}
    for future in prediction.values():
        np.testing.assert_allclose(future, original)
    path = tmp_path / "cnn.pt"
    model.save(path)
    restored = CNNFieldSurrogate.load(path)
    assert not restored.training
    np.testing.assert_allclose(restored.predict(field, env, sources)[30], prediction[30])


def test_training_step_learns_a_field_change():
    torch.manual_seed(5)
    env = Environment(nx=8, ny=6)
    simulator = HeatSimulator(env)
    gain, target = simulator.source_maps()
    inputs = torch.from_numpy(field_features(simulator.field, env, gain, target, 30)[None])
    model = CNNFieldSurrogate(width=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    desired = torch.full((1, 1, 6, 8), 0.1)
    before = torch.nn.functional.mse_loss(model(inputs), desired).item()
    for _ in range(3):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(inputs), desired)
        loss.backward()
        optimizer.step()
    assert torch.nn.functional.mse_loss(model(inputs), desired).item() < before
