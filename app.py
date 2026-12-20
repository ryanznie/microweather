"""MicroWeather: a working mock chamber and a view of serial-collected CSVs."""

from datetime import datetime, timezone
from dataclasses import asdict, replace
from pathlib import Path
import json
import pickle
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from collection.storage import ExperimentStore
from core.config import ROOT, Sensor, load_environment, load_hardware_config, load_models_config, load_sensors
from core.contracts import INTERVENTION_COLUMNS, OBSERVATION_COLUMNS, SCHEMA_VERSION, Source
from core.dashboard import active_sources, latest_readings, metadata_configuration, realized_forecasts
from core.schema import normalize_interventions, normalize_observations
from features.geometry import validate_geometry
from models.persistence import PersistenceModel
from simulation.heat_equation import HeatSimulator
from simulation.reconstruction import idw_reconstruct


st.set_page_config(page_title="MicroWeather", page_icon="🌡️", layout="wide")
ENV = load_environment()
SENSORS = load_sensors()
MODEL_CONFIG = load_models_config()
HARDWARE = load_hardware_config()
DATA_ROOT = ROOT / HARDWARE["default_data_directory"]
SENSOR_FINGERPRINT = json.dumps({"sensors": [asdict(sensor) for sensor in SENSORS], "schema": SCHEMA_VERSION}, sort_keys=True)


def snapshot(state):
    raw = state["sim"].sample(SENSORS)
    raw = {sensor.sensor_id: raw[sensor.sensor_id] + state["rng"].normal(0, 0.035) - sensor.offset_c for sensor in SENSORS}
    rows = state["store"].append_observations(state["id"], round(state["sim"].time_s * 1000), raw)
    state["observations"].extend(rows)


def new_mock():
    experiment_id = "MOCK_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    store = ExperimentStore(DATA_ROOT, sensors=SENSORS)
    store.start_experiment(
        experiment_id, data_origin="mock", ambient_temp_c=ENV.ambient_temp_c,
        sampling_interval_s=ENV.sampling_interval_s,
        configuration={"purpose": "interactive dashboard", "seed": MODEL_CONFIG["seed"], "initial_sources": [], "environment": asdict(ENV)},
    )
    state = {"id": experiment_id, "sim": HeatSimulator(ENV), "store": store,
             "rng": np.random.default_rng(MODEL_CONFIG["seed"]), "observations": [], "events": [],
             "last_tick": time.monotonic()}
    snapshot(state)
    return state


def advance_mock(state, seconds):
    remaining = seconds
    while remaining > 1e-9:
        step = min(remaining, ENV.sampling_interval_s)
        state["sim"].step(step)
        snapshot(state)
        remaining -= step
    state["last_tick"] = time.monotonic()


def read_table(root, name, columns=None):
    path = Path(root) / name
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        frame = pd.read_csv(path)
        if name == "observations.csv":
            return normalize_observations(frame)
        if name == "interventions.csv":
            return normalize_interventions(frame)
        return frame
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=columns)


def heatmap(field, title, sources, *, low, high):
    figure = go.Figure(go.Heatmap(
        x=np.linspace(0, ENV.width_cm, ENV.nx), y=np.linspace(0, ENV.height_cm, ENV.ny),
        z=field, colorscale="RdBu_r", zmin=low, zmax=high,
        colorbar={"title": "°C", "thickness": 12}, hovertemplate="x %{x:.1f} cm<br>y %{y:.1f} cm<br>%{z:.2f} °C<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=[s.x_cm for s in SENSORS if s.role != "ambient"], y=[s.y_cm for s in SENSORS if s.role != "ambient"],
        mode="markers+text", text=[s.sensor_id for s in SENSORS if s.role != "ambient"],
        textposition="top center", marker={"color": "#111827", "size": 9}, name="Sensors",
    ))
    for source in sources.values():
        figure.add_trace(go.Scatter(x=[source.x_cm], y=[source.y_cm], mode="markers", name=source.source_id,
                                   marker={"symbol": "diamond", "size": 13, "color": "#e76f51" if source.temperature_c > ENV.ambient_temp_c else "#277da8"}))
    figure.update_layout(title=title, height=360, margin={"l": 5, "r": 5, "t": 45, "b": 5},
                         xaxis_title="x (cm)", yaxis_title="y (cm)", showlegend=False,
                         yaxis={"scaleanchor": "x", "scaleratio": 1, "range": [0, ENV.height_cm]},
                         xaxis={"range": [0, ENV.width_cm]})
    return figure


def show_sensor_history(observations):
    valid = observations.valid.astype(str).str.lower().isin(["true", "1", "1.0"])
    chart_data = observations.loc[valid].copy()
    chart_data["seconds"] = chart_data.timestamp_ms / 1000
    figure = go.Figure()
    for sensor_id, group in chart_data.groupby("sensor_id"):
        figure.add_trace(go.Scatter(x=group.seconds, y=group.temperature_c, name=sensor_id, mode="lines"))
    figure.update_layout(title="Sensor history", xaxis_title="Experiment elapsed time (s)", yaxis_title="Temperature (°C)", height=300, margin={"t": 40, "b": 15})
    st.plotly_chart(figure, width="stretch", key="sensor_history")


st.title("MicroWeather")
st.caption("A miniature chamber laboratory · reconstruct temperature, forecast change, test interventions")
mode = st.sidebar.radio("Data source", ["Mock chamber", "Recorded / live CSV"])
running = st.sidebar.toggle("Auto update every 2 seconds", value=False)
horizon = st.sidebar.select_slider("Forecast horizon (seconds)", options=MODEL_CONFIG["horizons_s"], value=30)
model_name = st.sidebar.selectbox("Forecast model", ["Numerical physics", "Persistence", "Ridge", "CNN surrogate"])
use_calibration = st.sidebar.checkbox("Use fitted physics parameters", value=False)
forecast_rates = {}
if use_calibration:
    calibration_path = ROOT / "artifacts/calibration.json"
    if calibration_path.exists():
        calibration = json.loads(calibration_path.read_text())
        forecast_rates = {key: calibration["environment"][key] for key in ("alpha_cm2_s", "heat_loss_per_s", "source_coupling_per_s", "dt_s")}
        st.sidebar.caption(f"Physics fit: {calibration['data_origin'].upper()} training data. Held-out physical accuracy is unvalidated.")
    else:
        st.sidebar.warning("No calibration artifact. Using configured parameters.")

csv_root = DATA_ROOT
selected_id = None
metadata = {}
if mode == "Mock chamber":
    if st.session_state.get("sensor_fingerprint") != SENSOR_FINGERPRINT:
        st.session_state.pop("mock", None)
        st.session_state.forecast_records = {}
        st.session_state.sensor_fingerprint = SENSOR_FINGERPRINT
    if "mock" not in st.session_state:
        st.session_state.mock = new_mock()
    if st.sidebar.button("New mock experiment"):
        st.session_state.mock = new_mock()
        st.session_state.forecast_records = {}
    if st.sidebar.button("Advance 60 simulated seconds"):
        advance_mock(st.session_state.mock, 60)
    st.info("MOCK DATA · Readings are generated by the heat simulator with sensor noise. Physical accuracy is unvalidated.")
    st.caption("Three simulated probes use example coordinates. The physical chamber and final sensor positions are still pending.")
else:
    csv_root = Path(st.sidebar.text_input("Collection folder", str(csv_root))).expanduser()
    experiments = read_table(csv_root, "experiments.csv")
    if experiments.empty:
        st.info("No experiments here yet. Start the serial collector or choose a folder containing collected CSV files.")
        st.code("uv run python -m collection.serial_reader --port /dev/cu.usbmodemXXXX --experiment-id E01 --duration 600")
        st.stop()
    selected_id = st.sidebar.selectbox("Experiment", experiments.experiment_id.astype(str).tolist())
    metadata = experiments.loc[experiments.experiment_id.astype(str) == selected_id].iloc[0].to_dict()
    configuration = metadata_configuration(metadata)
    origin = configuration.get("data_origin", "unknown")
    recorded_environment = configuration.get("environment", {})
    geometry = {key: recorded_environment[key] for key in ("width_cm", "height_cm", "nx", "ny") if key in recorded_environment}
    ENV = replace(ENV, **geometry, ambient_temp_c=float(metadata["ambient_temp_c"]), sampling_interval_s=float(metadata["sampling_interval_s"]))
    if configuration.get("sensors"):
        SENSORS = [Sensor(**item) for item in configuration["sensors"] if item.get("enabled", True)]
    st.info(f"{str(origin).upper()} DATA · {selected_id} · Refresh reads the CSV files written by the collector.")

with st.sidebar.expander("Sensor setup"):
    for sensor in SENSORS:
        st.caption(f"{sensor.sensor_id}: {sensor.sensor_type} · {sensor.pin or 'legacy configuration'}")
    st.caption("Physical x/y positions must be measured and confirmed in config/sensors.yaml before field inference.")

withheld = st.sidebar.selectbox("Withhold from reconstruction", ["None"] + [s.sensor_id for s in SENSORS if s.role == "input"])
st.sidebar.caption("Withholding checks spatial interpolation only. The forecast models use their configured inputs.")

if "forecast_records" not in st.session_state:
    st.session_state.forecast_records = {}


@st.fragment(run_every=2 if running else None)
def chamber():
    state = st.session_state.get("mock") if mode == "Mock chamber" else None
    if state is not None:
        if running and time.monotonic() - state["last_tick"] >= 1.8:
            advance_mock(state, ENV.sampling_interval_s)
        observations = pd.DataFrame(state["observations"], columns=OBSERVATION_COLUMNS)
        events = pd.DataFrame(state["events"], columns=INTERVENTION_COLUMNS)
        experiment_id = state["id"]
        store = state["store"]
        initial_sources = []
    else:
        observations = read_table(csv_root, "observations.csv", OBSERVATION_COLUMNS)
        events = read_table(csv_root, "interventions.csv", INTERVENTION_COLUMNS)
        experiment_id = selected_id
        observations = observations.loc[observations.experiment_id.astype(str) == experiment_id]
        events = events.loc[events.experiment_id.astype(str) == experiment_id]
        store = None  # Viewing a legacy recording must never rewrite its schema.
        initial_sources = metadata_configuration(metadata).get("initial_sources", [])

    timestamp_ms, readings = latest_readings(observations)
    sources = active_sources(events, timestamp_ms, initial_sources)
    st.caption(f"Experiment {experiment_id} · {timestamp_ms / 1000:.0f} s elapsed · {len(observations):,} individual readings")
    cards = st.columns(len(SENSORS))
    current = observations.loc[observations.timestamp_ms == timestamp_ms]
    for card, sensor in zip(cards, SENSORS):
        value = readings.get(sensor.sensor_id)
        card.metric(sensor.sensor_id, f"{value:.2f} °C" if value is not None else "Unavailable")
        row = current.loc[current.sensor_id == sensor.sensor_id]
        raw_value = row.raw_value.iloc[-1] if not row.empty else np.nan
        if pd.notna(raw_value):
            unit = sensor.conversion.get("raw_unit", "native units")
            card.caption(f"Raw: {raw_value} {unit}")
        elif state is not None:
            card.caption("Simulated °C; no physical ADC reading")
        else:
            card.caption("Raw value unavailable")
        if state is None and not sensor.conversion.get("confirmed", False):
            card.caption("Celsius conversion pending sensor specifications")
    with st.expander("Raw and converted readings", expanded=state is None):
        st.dataframe(observations[OBSERVATION_COLUMNS].tail(18), hide_index=True)
    show_sensor_history(observations)

    with st.expander("Physical intervention log", expanded=True):
        recorded = metadata_configuration(metadata)
        editable = state is not None or (recorded.get("data_origin") == "measured" and recorded.get("schema_version") == SCHEMA_VERSION)
        st.caption("In mock mode this changes the simulated chamber. For measured CSV data, log the physical action while collection is running. Recorded mock data are read-only.")
        if state is None and recorded.get("schema_version", 1) != SCHEMA_VERSION:
            st.caption("Legacy recordings are read-only. Migrate a copy to schema v2 before adding intervention records.")
        a, b, c, d = st.columns(4)
        source_id = a.text_input("Source ID", "bottle")
        source_temp = b.number_input("Initial source temperature (°C)", -10.0, 80.0, 45.0, 1.0)
        x_cm = c.number_input("Source x (cm)", 0.0, ENV.width_cm, 8.0, 1.0)
        y_cm = d.number_input("Source y (cm)", 0.0, ENV.height_cm, 15.0, 1.0)
        add_column, remove_column = st.columns(2)
        add = add_column.button("Add source" if state is not None else "Log source added", width="stretch", disabled=not editable)
        remove = remove_column.button("Remove source" if state is not None else "Log source removed", width="stretch", disabled=not editable)
        if add or remove:
            try:
                if store is None:
                    store = ExperimentStore(csv_root, sensors=SENSORS)
                event_time = timestamp_ms if state is not None else store.elapsed_timestamp_ms(experiment_id)
                if not source_id.strip():
                    raise ValueError("Enter a source ID")
                if remove and state is not None and source_id not in state["sim"].sources:
                    raise ValueError(f"No active source named {source_id}")
                event = store.log_intervention(experiment_id, event_time, "add" if add else "remove", source_id,
                                               x_cm=x_cm if add else None, y_cm=y_cm if add else None,
                                               initial_source_temp_c=source_temp if add else None)
                if state is not None:
                    state["events"].append(event)
                    if add:
                        state["sim"].add_source(Source(source_id, x_cm, y_cm, source_temp))
                    else:
                        state["sim"].remove_source(source_id)
                st.rerun()
            except ValueError as error:
                st.error(str(error))

    try:
        if state is None:
            validate_geometry(metadata, SENSORS, ENV)
        estimate = idw_reconstruct(readings, SENSORS, ENV, exclude_ids=() if withheld == "None" else (withheld,))
    except ValueError as error:
        st.warning(f"Cannot reconstruct current field: {error}")
        return

    forecast_environment = replace(ENV, **forecast_rates)
    physics = HeatSimulator(forecast_environment, initial_temperature=estimate)
    for source in sources.values():
        physics.add_source(source)
    prediction = None
    started = time.perf_counter()
    try:
        if model_name == "Numerical physics":
            future = physics.forecast([horizon])[horizon]
            prediction = pd.DataFrame([{"sensor_id": key, "horizon_s": horizon, "temperature_c": value}
                                       for key, value in HeatSimulator(ENV, initial_temperature=future).sample(SENSORS).items()])
        elif model_name == "Persistence":
            prediction = PersistenceModel().predict(observations, events, horizons_s=[horizon])
            future = estimate.copy()
        elif model_name == "Ridge":
            model_path = ROOT / "artifacts/ridge.pkl"
            if not model_path.exists():
                raise ValueError("Train ridge first: uv run python train.py --mock")
            cache = st.session_state.get("ridge_cache")
            if cache is None or cache[0] != model_path.stat().st_mtime_ns:
                with model_path.open("rb") as handle:
                    cache = (model_path.stat().st_mtime_ns, pickle.load(handle))
                st.session_state.ridge_cache = cache
            cache[1].experiment_metadata[experiment_id] = metadata if state is None else store.get_experiment(experiment_id)
            if cache[1].sensor_ids != [sensor.sensor_id for sensor in SENSORS if sensor.role == "input"]:
                raise ValueError("Ridge sensor configuration changed. Retrain: uv run python train.py --mock")
            if not np.isclose(cache[1].sampling_interval_s, ENV.sampling_interval_s):
                raise ValueError("Ridge was trained on a different sampling interval; retrain using this collection.")
            prediction = cache[1].predict(observations, events, horizons_s=[horizon])
            predicted_readings = dict(zip(prediction.sensor_id, prediction.temperature_c))
            future = idw_reconstruct(predicted_readings, SENSORS, ENV, exclude_ids=() if withheld == "None" else (withheld,))
        else:
            model_path = ROOT / "artifacts/cnn.pt"
            if not model_path.exists():
                raise ValueError("Train the optional CNN first: uv run --extra neural python train_cnn.py")
            try:
                from models.cnn import CNNFieldSurrogate
            except ImportError:
                raise ValueError("Install optional CNN support: uv sync --extra neural") from None
            cache = st.session_state.get("cnn_cache")
            if cache is None or cache[0] != model_path.stat().st_mtime_ns:
                cache = (model_path.stat().st_mtime_ns, CNNFieldSurrogate.load(model_path))
                st.session_state.cnn_cache = cache
            future = cache[1].predict(estimate, forecast_environment, sources, horizons_s=[horizon])[horizon]
            prediction = pd.DataFrame([{"sensor_id": key, "horizon_s": horizon, "temperature_c": value}
                                       for key, value in HeatSimulator(ENV, initial_temperature=future).sample(SENSORS).items()])
            st.caption("CNN training uses simulated field truth. Inference from a reconstructed sensor field remains unvalidated.")
        latency_ms = (time.perf_counter() - started) * 1000
        st.caption(f"{model_name} inference: {latency_ms:.1f} ms · Forecast assumes currently known sources stay unchanged.")
    except (ValueError, FileNotFoundError) as error:
        st.warning(str(error))
        future = None

    arrays = [estimate] + ([future] if future is not None else [])
    low = min(float(np.min(a)) for a in arrays) - 0.2
    high = max(float(np.max(a)) for a in arrays) + 0.2
    left, right = st.columns(2)
    left.plotly_chart(heatmap(estimate, "Current field · spatial estimate", sources, low=low, high=high), width="stretch", key="current_field")
    if future is not None:
        right.plotly_chart(heatmap(future, f"+{horizon} s · {model_name} estimate", sources, low=low, high=high), width="stretch", key="future_field")
    st.caption("Heatmaps are estimated fields. Interpolated temperatures are never used as physical ground truth.")

    if withheld in readings:
        heldout_prediction = HeatSimulator(ENV, initial_temperature=estimate).sample([s for s in SENSORS if s.sensor_id == withheld])[withheld]
        st.metric(f"Current held-out {withheld} reconstruction error", f"{abs(heldout_prediction - readings[withheld]):.3f} °C")

    if prediction is not None:
        key = (experiment_id, model_name, horizon, timestamp_ms)
        st.session_state.forecast_records[key] = prediction.assign(
            experiment_id=experiment_id, model=model_name, forecast_time_ms=timestamp_ms,
            target_time_ms=timestamp_ms + horizon * 1000,
        )
        if len(st.session_state.forecast_records) > 5000:
            del st.session_state.forecast_records[next(iter(st.session_state.forecast_records))]
        records = [value for record_key, value in st.session_state.forecast_records.items()
                   if record_key[:3] == (experiment_id, model_name, horizon)]
        forecast_records = pd.concat(records, ignore_index=True)
        compared = realized_forecasts(forecast_records, observations, ENV.sampling_interval_s)
        st.subheader("Actual vs predicted")
        if compared.empty:
            st.caption(f"Collect another {horizon} seconds to compare this model's forecasts with subsequent readings.")
        else:
            compared["absolute_error_c"] = abs(compared.temperature_c - compared.actual_c)
            st.metric("Observed forecast MAE", f"{compared.absolute_error_c.mean():.3f} °C")
            st.dataframe(compared[["sensor_id", "forecast_time_ms", "target_time_ms", "temperature_c", "actual_c", "absolute_error_c"]].tail(16), hide_index=True)

    with st.expander("Hypothetical source scenario"):
        st.caption("This is an unvalidated simulation scenario. It neither logs nor changes a physical intervention.")
        a, b, c = st.columns(3)
        hypothetical_temp = a.number_input("Hypothetical temperature (°C)", -10.0, 80.0, 8.0)
        hypothetical_x = b.slider("Hypothetical x (cm)", 0.0, ENV.width_cm, 32.0)
        hypothetical_y = c.slider("Hypothetical y (cm)", 0.0, ENV.height_cm, 15.0)
        if st.button("Preview hypothetical forecast"):
            scenario = HeatSimulator(forecast_environment, initial_temperature=estimate)
            for source in sources.values():
                scenario.add_source(source)
            scenario.add_source(Source("hypothetical", hypothetical_x, hypothetical_y, hypothetical_temp))
            baseline = physics.forecast([horizon])[horizon]
            scenario_field = scenario.forecast([horizon])[horizon]
            change = scenario_field - baseline
            extent = max(float(np.abs(change).max()), 0.05)
            st.plotly_chart(heatmap(change, f"+{horizon} s change from additional source (°C)", scenario.sources, low=-extent, high=extent), width="stretch", key="scenario")

    with st.expander("Intervention records"):
        st.dataframe(events, hide_index=True)
    with st.expander("Offline model comparison"):
        metrics = read_table(ROOT / "artifacts", "metrics.csv")
        if metrics.empty:
            st.code("uv run python train.py --mock\nuv run python evaluate.py")
        else:
            st.dataframe(metrics, hide_index=True)
    if state is not None:
        with st.expander("Simulator reference field · mock ground truth only"):
            st.plotly_chart(heatmap(state["sim"].field, "Synthetic reference field", sources, low=low, high=high), width="stretch", key="reference")


chamber()
