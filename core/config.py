"""Validated physical configuration, shared across all data modes."""

from dataclasses import dataclass, field, fields
from pathlib import Path
import math

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Environment:
    width_cm: float = 40.0
    height_cm: float = 30.0
    nx: int = 32
    ny: int = 32
    alpha_cm2_s: float = 0.12
    heat_loss_per_s: float = 0.001
    ambient_temp_c: float = 22.0
    dt_s: float = 0.5
    source_coupling_per_s: float = 0.025
    sampling_interval_s: float = 2.0

    def __post_init__(self):
        for item in fields(self):
            if not math.isfinite(getattr(self, item.name)):
                raise ValueError(f"{item.name} must be finite")
        if not isinstance(self.nx, int) or not isinstance(self.ny, int) or min(self.nx, self.ny) < 3:
            raise ValueError("Grid dimensions must be integers >= 3")
        if min(self.width_cm, self.height_cm, self.dt_s, self.sampling_interval_s) <= 0:
            raise ValueError("Chamber dimensions and time intervals must be positive")
        if min(self.alpha_cm2_s, self.heat_loss_per_s, self.source_coupling_per_s) < 0:
            raise ValueError("Physical rate parameters must be nonnegative")


@dataclass(frozen=True)
class Sensor:
    sensor_id: str
    x_cm: float
    y_cm: float
    offset_c: float = 0.0
    role: str = "input"
    enabled: bool = True
    sensor_type: str = "temperature_c"
    pin: str | None = None
    z_cm: float = 10.0
    coordinates_confirmed: bool = True
    conversion: dict = field(default_factory=lambda: {"kind": "celsius", "confirmed": True})

    def __post_init__(self):
        if not self.sensor_id or not all(math.isfinite(v) for v in (self.x_cm, self.y_cm, self.offset_c, self.z_cm)):
            raise ValueError("Sensors need an ID and finite coordinates/offset")
        if self.role not in {"input", "validation", "ambient"}:
            raise ValueError("Unknown sensor role")
        if not isinstance(self.conversion, dict) or not isinstance(self.coordinates_confirmed, bool):
            raise ValueError("Sensor conversion must be a mapping and coordinates_confirmed a boolean")


def load_environment(path=None) -> Environment:
    with Path(path or ROOT / "config/environment.yaml").open() as handle:
        return Environment(**yaml.safe_load(handle))


def load_sensors(path=None, include_disabled=False) -> list[Sensor]:
    with Path(path or ROOT / "config/sensors.yaml").open() as handle:
        sensors = [Sensor(**item) for item in yaml.safe_load(handle)["sensors"]]
    if len({s.sensor_id for s in sensors}) != len(sensors):
        raise ValueError("Sensor IDs must be unique")
    return [s for s in sensors if include_disabled or s.enabled]


def load_models_config(path=None) -> dict:
    with Path(path or ROOT / "config/models.yaml").open() as handle:
        return yaml.safe_load(handle)


def load_hardware_config(path=None) -> dict:
    with Path(path or ROOT / "config/hardware.yaml").open() as handle:
        return yaml.safe_load(handle)
