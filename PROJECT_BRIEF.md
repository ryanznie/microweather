# MicroWeather — Learning to Predict the Physical World

## Objective

Build a miniature atmospheric chamber combining physics simulation,
machine learning, and real-world temperature sensors to reconstruct
temperature fields, forecast future conditions, and predict the
effects of physical interventions.

Research question: Can a model pretrained on simulated physics
accurately predict real-world temperature dynamics using sparse
physical observations?

Time budget: 8 hours.
Prioritize an end-to-end working MVP.
Tasks within each phase can be developed in parallel.

## Tech Stack

- Hardware: Arduino Uno, 4–6 temperature sensors
- Data acquisition: PySerial
- Physics simulation: NumPy, SciPy
- ML: PyTorch, scikit-learn
- Visualization: Streamlit, Plotly
- Environment: Python 3.11+, uv, pyproject.toml
- Testing: pytest

## Phase 1 — Foundation (0:00–1:00)

### Hardware

- Build a 40 × 30 × 20 cm cardboard chamber.
- Install four temperature sensors at a height of 10 cm.
- Position sensors at (8,24), (8,6), (32,24), (32,6) cm.
- Optional fifth sensor at center for independent validation.
- Optional sixth sensor outside for ambient temperature.
- Use sealed warm and cold water bottles as thermal sources.
- Place sources at (8,15) and (32,15) cm.
- Verify sensor model before implementing Arduino wiring.
- Stream readings every 2 seconds over USB serial at 115200 baud.

### Physics Simulation

- Implement a configurable 2D heat equation simulator.
- Use a 32 × 32 grid with physical dimensions matching the chamber.
- Governing equation:

  dT/dt = alpha * laplacian(T) + Q - beta * (T - T_ambient)

- Implement finite differences with numerical stability checks.
- Support configurable heat/cold sources, source locations,
  diffusivity, ambient temperature, heat loss and initial conditions.
- Support adding and removing sources during simulation.
- Generate temperature field heatmaps.

### Data Engineering

Implement serial ingestion, CSV persistence and intervention logging.

observations.csv:
experiment_id,timestamp_ms,sensor_id,temperature_c,valid

interventions.csv:
experiment_id,timestamp_ms,event,source_id,x_cm,y_cm,source_temp_c

experiments.csv:
experiment_id,start_time,ambient_temp_c,sampling_interval_s,
water_volume_ml,configuration,split

Store sensor coordinates and chamber dimensions in YAML.

Provide a mock sensor mode so software development can proceed
without hardware.

## Phase 2 — Calibration and Synthetic Data (1:00–1:30)

### Hardware

- Place sensors together for 10 minutes.
- Calculate relative sensor offsets.
- Mount sensors in their designated locations.
- Introduce warm water and verify measurable temperature changes.
- Target approximately 2°C change within 5 minutes.
- Adjust chamber geometry if the physical response is insufficient.

### Simulation

- Generate 100–1,000 randomized simulation trajectories.
- Randomize initial temperature, source temperature, source position,
  source size, diffusivity and heat loss.
- Generate supervised training pairs.
- Split synthetic data by simulation trajectory.
- Implement persistence baseline.

### Data Engineering

- Validate incoming measurements.
- Synchronize timestamps across observations and interventions.
- Handle missing readings and sensor failures.
- Implement live temperature charts.
- Add dashboard buttons to timestamp physical interventions.

## Phase 3 — Data Collection and Modeling (1:30–4:00)

### Physical Experiments

Run the following experiments while software development continues:

| ID  | Experiment                | Duration | Split       |
|-----|---------------------------|----------|-------------|
| E01 | Ambient baseline          | 10 min   | Calibration |
| E02 | Warm left                 | 10 min   | Train       |
| E03 | Remove warm source        | 10 min   | Train       |
| E04 | Warm right                | 10 min   | Train       |
| E05 | Cold left                 | 10 min   | Train       |
| E06 | Cold right                | 10 min   | Train       |
| E07 | Warm left + cold right    | 15 min   | Train       |
| E08 | Repeat configuration      | 15 min   | Validation  |
| E09 | Cold left + warm right    | 15 min   | Test        |
| E10 | Warm center               | 15 min   | Test        |

Allow 30 minutes for transitions and stabilization.

Expected dataset:
- 3,600 multivariate observations
- 14,400 individual temperature measurements
- 2-second sampling interval

Record actual initial conditions and intervention timestamps.

### Feature Engineering

Implement reusable feature pipelines for:

Temporal:
- Current temperature
- Previous 30 seconds of observations
- Rolling mean and standard deviation
- Temperature rate of change

Spatial:
- Sensor coordinates
- Distance to each thermal source
- Pairwise temperature differences

Environmental:
- Ambient temperature
- Temperature relative to ambient

Interventions:
- Source active/inactive
- Source location
- Initial source temperature
- Time since intervention

Prevent future information leakage. Only use information available
at prediction time, including explicitly planned interventions.

### ML Models

Implement interchangeable model interfaces where applicable:

- Persistence baseline
- Ridge regression
- Numerical physics simulator
- CNN neural surrogate
- Physics simulation + learned residual correction
- Optional FNO or MLP

Support model selection through configuration.

Define two prediction tasks:

1. Sensor forecasting
   Input: 15 historical snapshots × 4 sensors + engineered features
   Output: 3 forecast horizons × 4 sensors

2. Temperature field forecasting
   Input: Current 32 × 32 temperature field, source maps,
          ambient conditions and physical parameters
   Output: Future 32 × 32 temperature fields

Forecast horizons: 10, 30 and 60 seconds.

Train the CNN on simulated temperature fields using MSE.
Train ridge regression on real sensor observations.

### Visualization

- Implement inverse distance weighting for spatial reconstruction.
- Build live temperature heatmaps.
- Display historical sensor readings.
- Support selectable forecast horizons.

## Phase 4 — Sim-to-Real Integration (4:00–5:30)

### Calibration

- Map physical sensor coordinates to simulation coordinates.
- Use scipy.optimize to estimate effective diffusivity, heat loss
  and source strength from training experiments.
- Minimize prediction error at observed sensor coordinates.
- Optionally train a residual correction model:

  T_real_predicted = T_physics + ML_residual

- Reserve one sensor for independent spatial validation.
- Exclude its readings from reconstruction and calibration when
  evaluating missing-sensor performance.

### Application

Integrate the following pipeline:

Arduino → Data ingestion → Feature engineering →
State reconstruction → Model inference → Dashboard

Dashboard requirements:
- Live sensor readings
- Current estimated temperature field
- Predicted temperature fields
- Actual vs predicted temperature
- Model selection
- Forecast horizon selection
- Intervention logging
- Hypothetical heat/cold source controls
- Live and simulated data modes

## Phase 5 — Evaluation (5:30–7:00)

Evaluate all available models using:

- MAE in °C
- RMSE in °C
- Forecast error by horizon
- Improvement over persistence
- Held-out sensor reconstruction error
- Inference latency
- Generalization to unseen interventions

Generate a model comparison table and forecast plots.

Evaluation rules:
- Split by experiment, never randomly shuffle time-series rows.
- Fit preprocessing and calibration on training data only.
- Preserve test experiments until final evaluation.
- Evaluate synthetic predictions against simulated fields.
- Evaluate physical predictions against measured sensor values.
- Never treat interpolated fields as physical ground truth.
- Clearly distinguish simulated and measured results.

## Phase 6 — Demo and Presentation (7:00–8:00)

- Polish dashboard.
- Prepare repeatable physical experiments.
- Record backup demonstration.
- Document methodology, results and limitations.
- Provide README with setup and execution instructions.

Live demo:
1. Introduce a warm source.
2. Observe real-time temperature changes.
3. Forecast the next 60 seconds.
4. Predict the effect of adding a cold source.
5. Introduce the cold source.
6. Compare predictions against actual measurements.

## Repository Structure

microweather/
├── hardware/
│   └── sensors.ino
├── config/
│   ├── environment.yaml
│   ├── sensors.yaml
│   └── models.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── collection/
│   ├── serial_reader.py
│   ├── intervention_logger.py
│   └── mock_sensor.py
├── simulation/
│   ├── heat_equation.py
│   └── generate_data.py
├── features/
│   ├── temporal.py
│   ├── spatial.py
│   └── preprocessing.py
├── models/
│   ├── base.py
│   ├── persistence.py
│   ├── ridge.py
│   ├── cnn.py
│   └── calibration.py
├── evaluation/
│   └── metrics.py
├── tests/
├── train.py
├── evaluate.py
├── app.py
├── pyproject.toml
└── README.md

## Priorities

P0 — Must have:
- Working data ingestion and mock sensor mode
- Physics simulator
- Experimental data collection and intervention logging
- Live temperature heatmap
- Persistence and ridge regression forecasting
- Quantitative evaluation

P1 — Should have:
- CNN neural surrogate
- Sim-to-real calibration
- Held-out sensor validation
- Model comparison dashboard

P2 — Stretch goals:
- Fourier Neural Operator
- Counterfactual prediction
- Uncertainty estimation
- Autonomous experiment selection

## Engineering Instructions

- Work through phases incrementally.
- Parallelize independent components within each phase.
- Establish shared data contracts before implementation.
- Keep models modular and interchangeable.
- Use configuration files instead of hardcoded parameters.
- Make the entire pipeline executable without physical hardware.
- Include reproducible random seeds and automated tests.
- Validate numerical stability and prevent temporal leakage.
- Prioritize functioning end-to-end software over architectural
  sophistication.
- Do not fabricate experimental measurements or evaluation results.
- Document the limitations of diffusion-only simulation, especially
  convection, buoyancy and sparse physical ground truth.

Begin by inspecting the repository, creating an implementation plan,
and implementing Phase 1. Proceed through subsequent software phases
using mock data until physical sensor data becomes available.