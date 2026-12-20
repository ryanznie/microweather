"""Explicit raw-to-Celsius conversion; offsets are applied by storage only.

An unidentified sensor or an unconfirmed formula is intentionally not converted.
This module does not infer a thermistor from a board color or connector layout.
"""

import math
from numbers import Real
from types import SimpleNamespace


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _adc(raw_value, configuration):
    maximum = _number(configuration.get("adc_max"), "adc_max", positive=True)
    if not maximum.is_integer():
        raise ValueError("adc_max must be an integer")
    value = _number(raw_value, "raw_value")
    if not 0 <= value <= maximum:
        raise ValueError(f"ADC raw_value must be within 0..{maximum:g}")
    return value, maximum


def _bounds(configuration):
    minimum = configuration.get("min_temperature_c")
    maximum = configuration.get("max_temperature_c")
    if minimum is not None:
        minimum = _number(minimum, "min_temperature_c")
    if maximum is not None:
        maximum = _number(maximum, "max_temperature_c")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("Configured temperature range is reversed")
    return minimum, maximum


def convert_raw(sensor, raw_value):
    """Return uncorrected Celsius using the sensor's confirmed YAML formula.

    NTC divider conventions describe the thermistor's connection to a supply
    rail. `ntc_to_vcc` means NTC above the ADC node and the fixed resistor below
    it; `ntc_to_ground` means the reverse. The ADC reference must equal the
    divider's supply for these ratiometric equations.

    Linear-voltage parameters are `reference_voltage_v`, `voltage_offset_v` and
    `volts_per_c`. No nominal 5 V reference is silently substituted.
    """
    configuration = sensor.conversion
    if configuration.get("confirmed") is not True:
        raise ValueError(f"Conversion for {sensor.sensor_id} is unconfirmed")
    kind = configuration.get("kind")
    if kind == "celsius":
        result = _number(raw_value, "raw_value")
    elif kind == "ntc_beta":
        value, maximum = _adc(raw_value, configuration)
        if value in {0.0, maximum}:
            raise ValueError("NTC conversion is undefined at either ADC rail")
        series = _number(configuration.get("series_resistor_ohm"), "series_resistor_ohm", positive=True)
        nominal = _number(configuration.get("nominal_resistance_ohm"), "nominal_resistance_ohm", positive=True)
        nominal_k = _number(configuration.get("nominal_temperature_c"), "nominal_temperature_c") + 273.15
        beta = _number(configuration.get("beta_k"), "beta_k", positive=True)
        if nominal_k <= 0:
            raise ValueError("nominal_temperature_c must exceed absolute zero")
        divider = configuration.get("divider")
        if divider == "ntc_to_vcc":
            resistance = series * (maximum - value) / value
        elif divider == "ntc_to_ground":
            resistance = series * value / (maximum - value)
        else:
            raise ValueError("divider must be ntc_to_vcc or ntc_to_ground")
        inverse_k = math.log(resistance / nominal) / beta + 1 / nominal_k
        if inverse_k <= 0:
            raise ValueError("Configured NTC formula produces a nonphysical temperature")
        result = 1 / inverse_k - 273.15
    elif kind == "linear_voltage":
        value, maximum = _adc(raw_value, configuration)
        reference = _number(configuration.get("reference_voltage_v"), "reference_voltage_v", positive=True)
        offset = _number(configuration.get("voltage_offset_v"), "voltage_offset_v")
        sensitivity = _number(configuration.get("volts_per_c"), "volts_per_c")
        if sensitivity == 0:
            raise ValueError("volts_per_c must be nonzero")
        result = (value / maximum * reference - offset) / sensitivity
    else:
        raise ValueError(f"No supported conversion for {sensor.sensor_id}: {kind!r}")
    if not math.isfinite(result):
        raise ValueError("Conversion produced non-finite Celsius")
    minimum, maximum = _bounds(configuration)
    if (minimum is not None and result < minimum) or (maximum is not None and result > maximum):
        raise ValueError("Temperature is outside the configured sensor range")
    return result


def validate_conversion(sensor):
    """Check formula completeness without treating a probe value as a reading."""
    _bounds(sensor.conversion)
    configuration = {key: value for key, value in sensor.conversion.items()
                     if key not in {"min_temperature_c", "max_temperature_c"}}
    probe = 0.0 if configuration.get("kind") == "celsius" else _number(configuration.get("adc_max"), "adc_max", positive=True) / 2
    # A mathematically valid ADC midpoint need not fall inside the sensor's
    # operating-temperature range. Check bounds separately from formula shape.
    convert_raw(SimpleNamespace(sensor_id=sensor.sensor_id, conversion=configuration), probe)
