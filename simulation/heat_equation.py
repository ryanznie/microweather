"""A stable explicit 2D heat model with insulated chamber boundaries.

Coordinates are centimeters; fields are Celsius arrays indexed [y, x]. Sources
are finite circular regions that relax toward a fixed source temperature. This
is an effective diffusion model, not a simulation of convection or bottle cooling.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from core.config import Environment, Sensor
from core.contracts import Source


class HeatSimulator:
    def __init__(self, environment: Environment, initial_temperature=None):
        self.environment = environment
        self.dx = environment.width_cm / (environment.nx - 1)
        self.dy = environment.height_cm / (environment.ny - 1)
        self.x_cm = np.linspace(0, environment.width_cm, environment.nx)
        self.y_cm = np.linspace(0, environment.height_cm, environment.ny)
        self._x, self._y = np.meshgrid(self.x_cm, self.y_cm)
        shape = (environment.ny, environment.nx)
        if initial_temperature is None:
            initial_temperature = environment.ambient_temp_c
        initial = np.asarray(initial_temperature, dtype=float)
        if initial.ndim == 0:
            initial = np.full(shape, float(initial))
        if initial.shape != shape or not np.isfinite(initial).all():
            raise ValueError(f"Initial temperature must be finite and scalar or shape {shape}")
        self.field = initial.copy()
        self.time_s = 0.0
        self.sources: dict[str, Source] = {}
        self._check_stability(np.zeros(shape))

    @property
    def env(self) -> Environment:
        """Short alias useful when constructing another simulator with this geometry."""
        return self.environment

    def _source_arrays(self, sources=None) -> tuple[np.ndarray, np.ndarray]:
        gain = np.zeros_like(self.field)
        target_rate = np.zeros_like(self.field)
        for source in (self.sources if sources is None else sources).values():
            if not source.active:
                continue
            distance2 = (self._x - source.x_cm) ** 2 + (self._y - source.y_cm) ** 2
            mask = distance2 <= source.radius_cm**2
            if not mask.any():
                # A sub-grid source must still occupy its nearest grid cell.
                mask.flat[int(np.argmin(distance2))] = True
            rate = self.environment.source_coupling_per_s * source.strength * mask
            gain += rate
            target_rate += rate * source.temperature_c
        return gain, target_rate

    def source_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Return per-cell relaxation rate (1/s) and target temperature (°C).

        Unforced cells have zero rate and ambient target temperature. Overlapping
        sources use a rate-weighted target, so their rates add physically.
        """
        gain, target_rate = self._source_arrays()
        target = np.full_like(gain, self.environment.ambient_temp_c)
        np.divide(target_rate, gain, out=target, where=gain > 0)
        return gain, target

    def stability_limit_s(self, source_gain=None) -> float:
        if source_gain is None:
            source_gain, _ = self._source_arrays()
        total_rate = (
            2 * self.environment.alpha_cm2_s * (1 / self.dx**2 + 1 / self.dy**2)
            + self.environment.heat_loss_per_s
            + float(np.max(source_gain))
        )
        return math.inf if total_rate == 0 else 1 / total_rate

    def _check_stability(self, source_gain) -> None:
        limit = self.stability_limit_s(source_gain)
        if self.environment.dt_s > limit * (1 + 1e-12):
            raise ValueError(
                f"Unstable time step dt_s={self.environment.dt_s:g}; "
                f"use dt_s <= {limit:.6g} s for this grid and source strength"
            )

    def add_source(self, source: Source) -> None:
        env = self.environment
        values = (source.x_cm, source.y_cm, source.temperature_c, source.radius_cm, source.strength)
        if not source.source_id or not all(math.isfinite(v) for v in values):
            raise ValueError("Sources require an ID and finite physical parameters")
        if not 0 <= source.x_cm <= env.width_cm or not 0 <= source.y_cm <= env.height_cm:
            raise ValueError("Source coordinates are outside the chamber")
        if source.radius_cm <= 0 or source.strength < 0:
            raise ValueError("Source radius must be positive and strength nonnegative")
        proposed = {**self.sources, source.source_id: source}
        self._check_stability(self._source_arrays(proposed)[0])
        self.sources = proposed

    def remove_source(self, source_id: str) -> None:
        if source_id not in self.sources:
            raise KeyError(f"Unknown source: {source_id}")
        del self.sources[source_id]

    def step(self, seconds: float) -> np.ndarray:
        """Advance by exactly `seconds`, using stable substeps up to `dt_s`."""
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Step duration must be finite and nonnegative")
        if seconds == 0:
            return self.field.copy()
        gain, target_rate = self._source_arrays()
        self._check_stability(gain)
        count = max(1, math.ceil(seconds / self.environment.dt_s))
        dt = seconds / count
        env = self.environment
        for _ in range(count):
            # Repeated edge cells give zero outward flux and preserve total heat
            # when source and ambient-loss terms are absent.
            padded = np.pad(self.field, 1, mode="edge")
            laplacian = (
                (padded[1:-1, 2:] - 2 * self.field + padded[1:-1, :-2]) / self.dx**2
                + (padded[2:, 1:-1] - 2 * self.field + padded[:-2, 1:-1]) / self.dy**2
            )
            self.field += dt * (
                env.alpha_cm2_s * laplacian
                - env.heat_loss_per_s * (self.field - env.ambient_temp_c)
                + target_rate - gain * self.field
            )
        self.time_s += seconds
        return self.field.copy()

    def sample(self, sensors: Iterable[Sensor]) -> dict[str, float]:
        """Bilinearly sample enabled chamber sensors; ambient sensors read ambient."""
        result = {}
        for sensor in sensors:
            if not sensor.enabled:
                continue
            if sensor.role == "ambient":
                result[sensor.sensor_id] = self.environment.ambient_temp_c
                continue
            if not (0 <= sensor.x_cm <= self.environment.width_cm and 0 <= sensor.y_cm <= self.environment.height_cm):
                raise ValueError(f"Sensor {sensor.sensor_id} is outside the chamber")
            x = sensor.x_cm / self.dx
            y = sensor.y_cm / self.dy
            x0, y0 = min(int(x), self.environment.nx - 2), min(int(y), self.environment.ny - 2)
            fx, fy = x - x0, y - y0
            value = (
                (1 - fx) * (1 - fy) * self.field[y0, x0]
                + fx * (1 - fy) * self.field[y0, x0 + 1]
                + (1 - fx) * fy * self.field[y0 + 1, x0]
                + fx * fy * self.field[y0 + 1, x0 + 1]
            )
            result[sensor.sensor_id] = float(value)
        return result

    def forecast(self, horizons_s: Iterable[float]) -> dict[float, np.ndarray]:
        """Forecast assuming the currently active sources persist unchanged.

        Forecasting never alters the current field, time or active sources.
        """
        horizons = sorted(set(float(h) for h in horizons_s))
        if any(not math.isfinite(h) or h < 0 for h in horizons):
            raise ValueError("Forecast horizons must be finite and nonnegative")
        future = HeatSimulator(self.environment, self.field)
        for source in self.sources.values():
            future.add_source(source)
        result = {}
        previous = 0.0
        for horizon in horizons:
            result[horizon] = future.step(horizon - previous)
            previous = horizon
        return result
