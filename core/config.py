"""Validated physical configuration, shared across all data modes."""

from dataclasses import dataclass, fields
from pathlib import Path
import math
from numbers import Real
from typing import Mapping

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
    depth_cm: float = 20.0

    def __post_init__(self):
        for item in fields(self):
            if not math.isfinite(getattr(self, item.name)):
                raise ValueError(f"{item.name} must be finite")
        if not isinstance(self.nx, int) or not isinstance(self.ny, int) or min(self.nx, self.ny) < 3:
            raise ValueError("Grid dimensions must be integers >= 3")
        if min(self.width_cm, self.height_cm, self.depth_cm, self.dt_s, self.sampling_interval_s) <= 0:
            raise ValueError("Chamber dimensions and time intervals must be positive")
        if min(self.alpha_cm2_s, self.heat_loss_per_s, self.source_coupling_per_s) < 0:
            raise ValueError("Physical rate parameters must be nonnegative")


@dataclass(frozen=True)
class Thermistor:
    """Beta conversion for a resistive divider powered by the ADC reference."""

    beta_k: float
    nominal_resistance_ohm: float
    series_resistance_ohm: float
    ntc_to_ground: bool
    nominal_temp_c: float = 25.0
    adc_max: int = 1023

    def __post_init__(self):
        for name in ("beta_k", "nominal_resistance_ohm", "series_resistance_ohm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        if (
            isinstance(self.nominal_temp_c, bool)
            or not isinstance(self.nominal_temp_c, Real)
            or not math.isfinite(self.nominal_temp_c)
            or self.nominal_temp_c <= -273.15
        ):
            raise ValueError("nominal_temp_c must be finite and above absolute zero")
        if type(self.ntc_to_ground) is not bool:
            raise ValueError("ntc_to_ground must be true or false")
        if type(self.adc_max) is not int or self.adc_max < 2:
            raise ValueError("adc_max must be an integer of at least 2")

    def temperature_from_adc(self, raw_value) -> float | None:
        """Convert ADC counts to uncorrected Celsius, rejecting clipped values."""
        if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
            return None
        if not 0 < raw_value < self.adc_max or raw_value != int(raw_value):
            return None
        ratio = float(raw_value) / self.adc_max
        divider_ratio = ratio / (1 - ratio) if self.ntc_to_ground else (1 - ratio) / ratio
        inverse_kelvin = 1 / (self.nominal_temp_c + 273.15) + (
            math.log(divider_ratio) + math.log(self.series_resistance_ohm) - math.log(self.nominal_resistance_ohm)
        ) / self.beta_k
        return 1 / inverse_kelvin - 273.15 if inverse_kelvin > 0 else None


@dataclass(frozen=True)
class AdcCalibration:
    """Interpolate between two measured reference points."""

    adc_1: float
    temperature_1_c: float
    adc_2: float
    temperature_2_c: float

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")
        if not all(0 < count < 1023 for count in (self.adc_1, self.adc_2)) or self.adc_1 == self.adc_2:
            raise ValueError("Reference ADC counts must be distinct and strictly between 0 and 1023")
        if self.temperature_1_c == self.temperature_2_c:
            raise ValueError("Reference temperatures must be distinct")

    def temperature_from_adc(self, raw_value) -> float | None:
        if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
            return None
        if not min(self.adc_1, self.adc_2) <= raw_value <= max(self.adc_1, self.adc_2):
            return None
        fraction = (raw_value - self.adc_1) / (self.adc_2 - self.adc_1)
        return self.temperature_1_c + fraction * (self.temperature_2_c - self.temperature_1_c)


@dataclass(frozen=True)
class Sensor:
    sensor_id: str
    x_cm: float
    y_cm: float
    offset_c: float = 0.0
    role: str = "input"
    enabled: bool = True
    z_cm: float | None = None
    sensor_type: str = "celsius"
    pin: str | None = None
    model: str | None = None
    thermistor: Thermistor | Mapping | None = None
    adc_calibration: AdcCalibration | Mapping | None = None

    @property
    def analog_conversion(self) -> Thermistor | AdcCalibration | None:
        return self.thermistor or self.adc_calibration

    def __post_init__(self):
        if not self.sensor_id or not all(math.isfinite(v) for v in (self.x_cm, self.y_cm, self.offset_c)):
            raise ValueError("Sensors need an ID and finite coordinates/offset")
        if self.role not in {"input", "validation", "ambient"}:
            raise ValueError("Unknown sensor role")
        if self.z_cm is not None and (not math.isfinite(self.z_cm) or self.z_cm < 0):
            raise ValueError("Sensor mounting height must be finite and nonnegative")
        if self.sensor_type not in {"celsius", "dht11", "analog_ntc"}:
            raise ValueError(f"Unknown sensor type: {self.sensor_type}")
        if isinstance(self.thermistor, Mapping):
            try:
                profile = Thermistor(**self.thermistor)
            except TypeError as error:
                raise ValueError(f"Invalid thermistor parameters for {self.sensor_id}: {error}") from error
            object.__setattr__(self, "thermistor", profile)
        if self.thermistor is not None and (self.sensor_type != "analog_ntc" or not isinstance(self.thermistor, Thermistor)):
            raise ValueError("Thermistor configuration requires an analog_ntc sensor")
        if isinstance(self.adc_calibration, Mapping):
            try:
                profile = AdcCalibration(**self.adc_calibration)
            except TypeError as error:
                raise ValueError(f"Invalid ADC calibration for {self.sensor_id}: {error}") from error
            object.__setattr__(self, "adc_calibration", profile)
        if self.adc_calibration is not None and (
            self.sensor_type != "analog_ntc" or not isinstance(self.adc_calibration, AdcCalibration)
        ):
            raise ValueError("ADC calibration requires an analog_ntc sensor")
        if self.thermistor is not None and self.adc_calibration is not None:
            raise ValueError(f"Choose one analog conversion for {self.sensor_id}")


def load_environment(path=None) -> Environment:
    with Path(path or ROOT / "config/environment.yaml").open() as handle:
        return Environment(**yaml.safe_load(handle))


def load_sensors(path=None, include_disabled=False) -> list[Sensor]:
    with Path(path or ROOT / "config/sensors.yaml").open(encoding="utf-8") as handle:
        sensors = [Sensor(**item) for item in yaml.safe_load(handle)["sensors"]]
    if len({s.sensor_id for s in sensors}) != len(sensors):
        raise ValueError("Sensor IDs must be unique")
    return [s for s in sensors if include_disabled or s.enabled]


def load_models_config(path=None) -> dict:
    with Path(path or ROOT / "config/models.yaml").open() as handle:
        return yaml.safe_load(handle)
