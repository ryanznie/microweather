# Sensor conversion evidence and pending confirmations

Checked 20 December 2026 against the sources linked below. These are manufacturer
specifications and software contracts, not physical measurements of this setup.

## Known sensor: Grove DHT11 on D2

[Seeed's Grove DHT11 page](https://wiki.seeedstudio.com/Grove-TemperatureAndHumidity_Sensor/)
lists 0–50°C temperature range, ±2°C accuracy, 1°C temperature sensitivity and a
two-second signal collection period. The module returns an already converted
digital temperature; its raw temperature field in this project is therefore °C,
not an ADC code. Host configuration enforces its native range before offsets.

[Adafruit's official DHT example](https://github.com/adafruit/DHT-sensor-library/blob/master/examples/DHTtester/DHTtester.ino)
demonstrates `DHT(pin, DHT11)`, `begin()`, Celsius `readTemperature()`, NaN failure
handling and a 2000 ms interval. The provided firmware uses that API and omits
humidity because it is outside the current temperature observation contract.

## Grove analog thermistor on A0: revision required

The [legacy Seeed page](https://wiki.seeedstudio.com/Grove-Temperature_Sensor/)
provides a v1.0 example using a 10 kΩ nominal/series resistance and beta 3975 K.
The [dedicated v1.1/v1.2 page](https://wiki.seeedstudio.com/Grove-Temperature_Sensor_V1.2/)
instead lists 100 kΩ zero-power resistance and nominal beta 4250–4299 K. Its
Python example uses 4275 K and 100 kΩ.

The v1.1/v1.2 page's current Arduino snippet contains `B = 4275000`, inconsistent
with that page's specified range and Python example. Do not copy that number.
Some older platform snippets also use 4250 K. Identify the board revision and
check its thermistor datasheet/divider before enabling conversion. No one of
these constants has been assigned to the user's sensor automatically.

Both documented Arduino formulas use the resistance relation
`R_ntc = R_series * (adc_max - adc) / adc`, corresponding here to
`divider: ntc_to_vcc`. This ratiometric relation requires the divider supply to
match the ADC reference. A different supply/reference relationship needs an
explicitly verified conversion rather than these defaults.

## Red Keyes thermistor/comparator module on A1: constants required

The photo identifies a red Keyes-style board with a bead thermistor, adjustment
potentiometer/comparator and pins D0, +, G, A0. This establishes a board family,
not the thermistor's nominal resistance, beta or divider resistor. The analog
A0/AO output connects to the Mega's A1 input. D0/DO only indicates a threshold.
No KY model number or thermistor constants are inferred from the color/photo.
The extra three-pin DHT11 in the photo is not part of the configured three sensors.

Until the exact parts/divider are confirmed, `kind: unconfigured` is deliberate.
Its raw ADC counts can be collected now; Celsius conversion and relative offset
calibration remain unavailable for that channel.

## Configuration contract

`collection.conversion.convert_raw()` returns uncorrected Celsius. Storage adds
`offset_c` once; the original raw number remains in `raw_value`.

| Formula kind | Required confirmed parameters |
| --- | --- |
| `celsius` | `confirmed: true`; optional `min_temperature_c` / `max_temperature_c` |
| `ntc_beta` | `adc_max`, `series_resistor_ohm`, `nominal_resistance_ohm`, `nominal_temperature_c`, `beta_k`, `divider` |
| `linear_voltage` | `adc_max`, measured `reference_voltage_v`, `voltage_offset_v`, nonzero `volts_per_c` |
| `unconfigured` | Intentionally cannot produce Celsius |

Every analog formula also needs `confirmed: true`. The `linear_voltage` option
exists for explicitly identified voltage-output sensors; the pictured Keyes
thermistor board must not be treated as an LM35/TMP36 without evidence.

For an NTC, `1/T_K = 1/T0_K + ln(R/R0)/beta`. `ntc_to_ground` reverses the
divider and uses `R = R_series * adc / (adc_max - adc)`. Either ADC rail makes
the NTC equation undefined; raw values are retained but temperature is invalid.

[Arduino's ADC documentation](https://docs.arduino.cc/language-reference/en/functions/analog-io/analogRead/)
describes AVR's 10-bit 0–1023 readings. The Mega firmware retains that mode.
[The millis reference](https://docs.arduino.cc/language-reference/en/functions/time/millis/)
documents unsigned-long timing; subtraction schedules the two-second interval.

## Calibration sequence

Bench raw capture may start now. Confirm formulas first, then collect a new,
declared co-located ten-minute calibration experiment. Historical metadata is
immutable; no old ADC values or guessed conversions are silently rewritten.
Coordinates may remain unconfirmed during this bench procedure. Measure and
confirm positions only after building the chamber, before physical field models.
Only measured held-out experiments can establish useful physical accuracy.
