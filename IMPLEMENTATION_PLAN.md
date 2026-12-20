# MicroWeather implementation plan

## First deliverable

Run the dashboard with three simulated sensors, add and remove a source, and
show the estimated current and future fields. Train and evaluate the ridge
forecaster against persistence and numerical physics on separate mock
experiments. The demo can run while the chamber is being built.

In parallel, use the Arduino Mega 2560 firmware and Python collector to build
the physical workflow. S1 is the Grove DHT11 on D2, S2 is the Grove analog
thermistor on A0, and S3 is the red analog thermistor on A1. Put the probes
10 cm above the floor of a 40 × 30 × 20 cm chamber. The current YAML coordinates
are provisional until the probes are mounted and measured.

## Phases

| Phase | Time | Work |
| --- | --- | --- |
| Environment | 30 min | Build the chamber, record geometry and source positions, set up the Python environment, and use the serial collector, CSV store, and intervention logger. |
| Conversion and pilot | 30 min | Confirm each analog circuit, co-locate the sensors, fit relative offsets, and check the response to a warm source. Use the configured 32 × 32 heat grid to map chamber coordinates. |
| Collection and modeling | 150 min | Record at two-second intervals across multiple runs covering baseline, warming, cooling, source removal, and simultaneous sources. Generate synthetic trajectories in parallel and use persistence, ridge, and the optional CNN in the dashboard. |
| Sim-to-real | 90 min | Reconstruct from sparse samples and fit effective physics rates on measured training runs. Compare models at 10, 30, and 60 seconds. Explore a learned residual after the baseline is working. |
| Evaluation | 90 min | Report MAE and RMSE on held-out physical runs. Withhold one of the three sensors for a separate spatial reconstruction check. Show sensor truth alongside forecasts. |
| Presentation | 60 min | Demonstrate live proposals and physical interventions. Document the method, data provenance, model comparisons, and limitations. |

## Shared contracts

- `observations.csv` stores `experiment_id,timestamp_ms,sensor_id,raw_value,temperature_c,valid`.
  For physical sensors, raw units are described by the stored sensor configuration.
  ADC counts remain available while thermistor conversion is pending.
- `interventions.csv` stores `experiment_id,timestamp_ms,event,source_id,x_cm,y_cm,initial_source_temp_c`.
  Log additions and removals on the same experiment clock as observations.
- `experiments.csv` records the UTC start time, sampling interval, ambient
  temperature, water volume, and split. Its configuration JSON stores provenance,
  chamber dimensions, sensor coordinates and types, conversion profiles, offsets,
  and initial sources when provided.
- Coordinates use centimeters from the bottom-left in the top view. Fields use
  `[y, x]`. The 2D simulator uses the common sensor height as the measurement plane.
- The ridge forecaster uses 15 snapshots at two-second intervals, temperature
  trends and rolling statistics, spatial geometry, ambient conditions, and known
  source state. Models produce 10-, 30-, and 60-second forecasts.
- Split by experiment. Fit preprocessing and calibration on training runs for
  model evaluation. Reserve E09 and E10 for test runs after the pilot.
- Forecasts use observations and interventions available by their issue time.
  The CNN uses simulated fields for field targets. Physical evaluation uses
  measured sensor temperatures as targets. Reconstructed fields are estimates.

## Information needed for the physical run

- Exact revision or circuit details for the Grove analog and red analog modules,
  including their thermistor coefficients, divider topology, and series resistor.
- Installed positions for each probe and each planned bottle placement.
- Measured ambient temperature, starting temperature and volume for each bottle,
  plus a reference thermometer if absolute calibration is required.

The hardware procedure and collection commands are in [hardware/README.md](hardware/README.md).
The current simulator approximates the chamber with 2D diffusion, fixed effective
rates, and fixed-temperature sources. Convection, vertical gradients, and
cooling or warming of the bottles may affect physical results. Sim-to-real
performance requires held-out physical data.
