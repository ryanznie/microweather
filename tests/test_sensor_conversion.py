from dataclasses import replace
import math

import pytest

from collection.conversion import convert_raw, validate_conversion
from core.config import Sensor


def ntc(divider="ntc_to_vcc", **changes):
    parameters = dict(kind="ntc_beta", confirmed=True, adc_max=1023,
                      series_resistor_ohm=10000, nominal_resistance_ohm=10000,
                      nominal_temperature_c=25, beta_k=3975, divider=divider)
    return Sensor("N", 0, 0, conversion={**parameters, **changes})


def test_celsius_conversion_does_not_apply_offset():
    assert convert_raw(Sensor("D", 0, 0, offset_c=2.5), 22) == 22


def test_configured_dht11_range_is_enforced_without_restricting_legacy_celsius():
    dht = Sensor("D", 0, 0, conversion={"kind": "celsius", "confirmed": True,
                                        "min_temperature_c": 0, "max_temperature_c": 50})
    assert convert_raw(dht, 0) == 0
    assert convert_raw(dht, 50) == 50
    for invalid in [-1, 51]:
        with pytest.raises(ValueError, match="configured sensor range"):
            convert_raw(dht, invalid)
    assert convert_raw(Sensor("legacy", 0, 0), -5) == -5


@pytest.mark.parametrize("divider", ["ntc_to_vcc", "ntc_to_ground"])
def test_ntc_known_thermal_points_and_divider_direction(divider):
    sensor = ntc(divider)
    assert convert_raw(sensor, 1023 / 2) == pytest.approx(25)
    expected_c = 50
    resistance = 10000 * math.exp(3975 * (1 / (expected_c + 273.15) - 1 / 298.15))
    ratio = 10000 / (10000 + resistance) if divider == "ntc_to_vcc" else resistance / (10000 + resistance)
    assert convert_raw(sensor, ratio * 1023) == pytest.approx(expected_c)


def test_explicit_linear_voltage_reference_and_sensitivity():
    sensor = Sensor("L", 0, 0, offset_c=5, conversion={
        "kind": "linear_voltage", "confirmed": True, "adc_max": 1023,
        "reference_voltage_v": 3.3, "voltage_offset_v": 0.5, "volts_per_c": 0.01,
    })
    assert convert_raw(sensor, 0.75 / 3.3 * 1023) == pytest.approx(25)
    with pytest.raises(ValueError, match="reference_voltage_v"):
        convert_raw(replace(sensor, conversion={**sensor.conversion, "reference_voltage_v": None}), 100)
    # The ADC midpoint would imply 115°C, outside the supported range below,
    # but that must not make an otherwise complete conversion unconfigurable.
    validate_conversion(replace(sensor, conversion={**sensor.conversion, "min_temperature_c": 0, "max_temperature_c": 50}))


def test_unconfirmed_analog_formulas_are_not_converted():
    for kind in ["ntc_beta", "unconfigured"]:
        sensor = Sensor("pending", 0, 0, sensor_type="analog_thermistor",
                        conversion={"kind": kind, "confirmed": False, "adc_max": 1023})
        with pytest.raises(ValueError, match="unconfirmed"):
            convert_raw(sensor, 512)


@pytest.mark.parametrize("value", [0, 1023, -1, 1024, float("nan"), float("inf"), True, None])
def test_invalid_ntc_values_are_refused(value):
    with pytest.raises(ValueError):
        convert_raw(ntc(), value)


@pytest.mark.parametrize("changes", [{"beta_k": 0}, {"divider": None}, {"nominal_resistance_ohm": None},
                                          {"series_resistor_ohm": -5}, {"nominal_temperature_c": -273.15}])
def test_incomplete_or_nonphysical_formula_is_refused(changes):
    with pytest.raises(ValueError):
        convert_raw(ntc(**changes), 512)
