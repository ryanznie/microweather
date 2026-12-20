from dataclasses import replace

import numpy as np
import pytest

from core.config import Environment, Sensor
from core.contracts import Source
from simulation.heat_equation import HeatSimulator


def test_insulated_diffusion_conserves_heat_and_smooths():
    env = Environment(heat_loss_per_s=0)
    field = np.full((env.ny, env.nx), 20.0)
    field[0, 0] = 50
    field[15, 15] = 60
    sim = HeatSimulator(env, field)
    sim.step(100)
    assert np.mean(sim.field) == pytest.approx(np.mean(field), abs=1e-12)
    assert sim.field.min() >= 20
    assert sim.field.max() < field.max()
    assert sim.time_s == 100


def test_uniform_ambient_is_equilibrium():
    sim = HeatSimulator(Environment())
    sim.step(7.3)
    np.testing.assert_allclose(sim.field, 22)
    assert sim.time_s == pytest.approx(7.3)


def test_stability_rejects_bad_time_step_and_bad_source_without_mutation():
    with pytest.raises(ValueError, match="Unstable"):
        HeatSimulator(Environment(dt_s=100))
    sim = HeatSimulator(Environment())
    with pytest.raises(ValueError, match="Unstable"):
        sim.add_source(Source("too-strong", 20, 15, 50, strength=10000))
    assert sim.sources == {}


def test_sources_can_be_added_removed_and_forecast_is_pure():
    sim = HeatSimulator(Environment())
    sim.add_source(Source("warm", 8, 15, 50))
    original = sim.field.copy()
    forecasts = sim.forecast([60, 0, 10])
    assert forecasts[60].max() > forecasts[10].max() > 22
    np.testing.assert_array_equal(forecasts[0], original)
    np.testing.assert_array_equal(sim.field, original)
    assert sim.time_s == 0
    assert "warm" in sim.sources
    sim.step(60)
    np.testing.assert_allclose(sim.field, forecasts[60], atol=1e-12)
    before = sim.field.max()
    sim.remove_source("warm")
    sim.step(60)
    assert sim.field.max() < before


def test_bilinear_sampling_is_exact_for_linear_field_and_handles_edges():
    env = Environment()
    x, y = np.meshgrid(np.linspace(0, 40, 32), np.linspace(0, 30, 32))
    sim = HeatSimulator(env, 2 * x + y)
    sensors = [Sensor("inside", 8.3, 5.2), Sensor("edge", 40, 30)]
    assert sim.sample(sensors) == pytest.approx({"inside": 21.8, "edge": 110})


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf")])
def test_invalid_step_durations_rejected(seconds):
    with pytest.raises(ValueError):
        HeatSimulator(Environment()).step(seconds)


def test_constant_source_and_ambient_bound_temperature():
    sim = HeatSimulator(replace(Environment(), heat_loss_per_s=0.01))
    sim.add_source(Source("warm", 8, 15, 45))
    sim.add_source(Source("cold", 32, 15, 5))
    sim.step(300)
    assert 5 <= sim.field.min() < 22 < sim.field.max() <= 45


def test_synthetic_data_reproducible_and_split_by_trajectory():
    from simulation.generate_data import generate_dataset

    env = Environment(nx=8, ny=8, sampling_interval_s=2)
    first = generate_dataset(3, 5, 42, env, horizons_s=[2, 4])
    second = generate_dataset(3, 5, 42, env, horizons_s=[2, 4])
    np.testing.assert_array_equal(first["fields"], second["fields"])
    assert set(first["splits"]) == {"train", "validation", "test"}
    assert first["data_origin"].item() == "simulation"
    assert first["fields"].shape == (3, 6, 8, 8)
    np.testing.assert_array_equal(
        first["pair_target_index"] - first["pair_start_index"],
        first["pair_horizon_s"] / env.sampling_interval_s,
    )
