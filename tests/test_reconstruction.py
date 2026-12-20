import numpy as np
import pytest

from core.config import Environment, Sensor
from simulation.reconstruction import idw_reconstruct


def test_idw_reproduces_sensor_nodes_and_ignores_held_out_values():
    env = Environment(nx=5, ny=5)
    sensors = [
        Sensor("left", 0, 0),
        Sensor("right", 40, 30),
        Sensor("held", 20, 15, role="validation"),
        Sensor("ambient", 0, 0, role="ambient"),
    ]
    readings = {"left": 20, "right": 30, "held": 9999, "ambient": -9999}
    field = idw_reconstruct(readings, sensors, env)
    assert field[0, 0] == 20
    assert field[-1, -1] == 30
    assert 20 <= field.min() <= field.max() <= 30
    readings["held"] = -9999
    np.testing.assert_array_equal(idw_reconstruct(readings, sensors, env), field)


def test_explicit_exclusion_and_missing_inputs():
    sensors = [Sensor("a", 0, 0), Sensor("b", 40, 30)]
    env = Environment()
    np.testing.assert_allclose(idw_reconstruct({"a": 20, "b": 99}, sensors, env, ["b"]), 20)
    np.testing.assert_allclose(idw_reconstruct({"a": np.nan, "b": 23}, sensors, env), 23)
    with pytest.raises(ValueError, match="at least one"):
        idw_reconstruct({}, sensors, env)
