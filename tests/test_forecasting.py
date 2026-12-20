from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest

from core.config import Environment, Sensor, load_sensors
from core.contracts import EXPERIMENT_COLUMNS, INTERVENTION_COLUMNS, OBSERVATION_COLUMNS
from evaluate import evaluate_models
from evaluation.data import load_dataset
from evaluation.mock_data import generate_mock_experiments
from evaluation.metrics import comparison_metrics
from features.geometry import validate_geometry
from features.preprocessing import build_feature_vector
from features.spatial import active_sources, with_initial_sources
from features.temporal import aligned_targets, observation_matrix, regular_window
from models.persistence import PersistenceModel
from models.physics import PhysicsModel
from models.ridge import RidgeModel


SENSORS = [Sensor("S1", 8, 24), Sensor("S2", 32, 6)]
ENV = Environment()


def observations(experiment_id="train_1", offset=0.0):
    return pd.DataFrame([
        [experiment_id, timestamp, sensor.sensor_id, np.nan, 22 + offset + i * 0.2 + 0.002 * timestamp / 1000, True]
        for timestamp in range(0, 140001, 2000) for i, sensor in enumerate(SENSORS)
    ], columns=OBSERVATION_COLUMNS)


def metadata():
    return pd.DataFrame([
        {"experiment_id": "train_1", "split": "train", "ambient_temp_c": 22.0,
         "sampling_interval_s": 2.0, "configuration": json.dumps({"data_origin": "mock"})},
        {"experiment_id": "test_1", "split": "test", "ambient_temp_c": 22.0,
         "sampling_interval_s": 2.0, "configuration": json.dumps({"data_origin": "mock"}), "data_origin": "mock"},
    ])


def events():
    return pd.DataFrame([
        ["train_1", 0, "add", "warm", 8, 15, 40],
        ["train_1", 60000, "remove", "warm", np.nan, np.nan, np.nan],
    ], columns=INTERVENTION_COLUMNS)


def test_features_exclude_future_observations_and_interventions():
    all_rows = observations()
    past = all_rows[all_rows.timestamp_ms <= 28000]
    expected = build_feature_vector(past, events().iloc[:1], SENSORS, ENV)
    changed = all_rows.copy()
    changed.loc[changed.timestamp_ms > 28000, "temperature_c"] = 9999
    changed_events = events().copy()
    changed_events.loc[1, "event"] = "add"
    changed_events.loc[1, ["x_cm", "y_cm", "initial_source_temp_c"]] = [30, 20, 500]
    actual = build_feature_vector(changed, changed_events, SENSORS, ENV, at_ms=28000)
    np.testing.assert_array_equal(expected, actual)


def test_features_do_not_fill_missing_or_invalid_measurements():
    rows = observations().query("timestamp_ms <= 28000").copy()
    rows.loc[(rows.sensor_id == "S1") & (rows.timestamp_ms == 20000), "valid"] = False
    with pytest.raises(ValueError, match="complete regularly spaced"):
        build_feature_vector(rows, events(), SENSORS, ENV)


def test_bounded_alignment_accepts_serial_jitter_but_never_future_at_cutoff():
    rows = observations().copy()
    timestamps = sorted(rows.timestamp_ms.unique())
    mapping = {timestamp: timestamp + (5 if index % 2 else -4) for index, timestamp in enumerate(timestamps)}
    rows["timestamp_ms"] = rows.timestamp_ms.map(mapping)
    matrix = observation_matrix(rows, [s.sensor_id for s in SENSORS])
    window = regular_window(matrix, mapping[28000], 15, 2)
    assert window.shape == (15, 2)
    values, actual_times = aligned_targets(matrix, mapping[28000], [10, 30, 60], 2)
    assert values.shape == (3, 2)
    assert actual_times.tolist() == [mapping[38000], mapping[58000], mapping[88000]]
    # The nearby row at 28,000ms is after this cutoff and must not be used.
    with pytest.raises(ValueError, match="complete regularly spaced"):
        regular_window(matrix, mapping[28000] - 1, 15, 2)
    missing = matrix.drop(mapping[20000])
    with pytest.raises(ValueError, match="complete regularly spaced"):
        regular_window(missing, mapping[28000], 15, 2)


def test_forecast_windows_cannot_cross_experiments():
    with pytest.raises(ValueError, match="exactly one experiment"):
        build_feature_vector(pd.concat([observations(), observations("other")]), events(), SENSORS, ENV)


def test_test_experiments_cannot_change_fitted_scaler_or_model():
    training = observations()
    combined = pd.concat([training, observations("test_1", 1000)], ignore_index=True)
    first = RidgeModel(SENSORS, ENV).fit(training, events(), metadata())
    second = RidgeModel(SENSORS, ENV).fit(combined, events(), metadata())
    assert second.training_experiment_ids == ["train_1"]
    np.testing.assert_array_equal(first.pipeline[0].mean_, second.pipeline[0].mean_)
    np.testing.assert_array_equal(first.pipeline[1].coef_, second.pipeline[1].coef_)
    assert set(second.predict(training, events()).horizon_s) == {10, 30, 60}


def test_ridge_requires_explicit_training_split():
    with pytest.raises(ValueError, match="metadata"):
        RidgeModel(SENSORS, ENV).fit(observations())
    info = metadata()
    info["split"] = "test"
    with pytest.raises(ValueError, match="No experiments labeled train"):
        RidgeModel(SENSORS, ENV).fit(observations(), events(), info)


def test_model_rejects_changed_sensor_geometry():
    info = metadata()
    geometry = [{"sensor_id": "S1", "x_cm": 20, "y_cm": 24}, {"sensor_id": "S2", "x_cm": 32, "y_cm": 6}]
    info.loc[info.experiment_id == "train_1", "configuration"] = json.dumps({"data_origin": "mock", "sensors": geometry})
    with pytest.raises(ValueError, match="Sensor geometry mismatch"):
        RidgeModel(SENSORS, ENV).fit(observations(), events(), info)


def test_persistence_uses_last_valid_value_and_rejects_empty_sensor():
    rows = observations()
    result = PersistenceModel(["S1", "S2"]).predict(rows, horizons_s=[10, 60])
    assert len(result) == 4
    assert result.query("sensor_id == 'S1'").temperature_c.nunique() == 1
    assert result.query("sensor_id == 'S1'").temperature_c.iloc[0] == pytest.approx(22.28)
    rows.loc[rows.sensor_id == "S2", "valid"] = False
    with pytest.raises(ValueError, match="No valid observation"):
        PersistenceModel(["S1", "S2"]).predict(rows)


def test_active_source_removal_and_initial_configuration():
    initial = {"configuration": json.dumps({"initial_sources": [{"source_id": "cold", "x_cm": 32, "y_cm": 15, "temperature_c": 10}]})}
    known = with_initial_sources(events(), initial, "train_1")
    assert set(active_sources(known, "train_1", 28000)[0]) == {"warm", "cold"}
    assert set(active_sources(known, "train_1", 60000)[0]) == {"cold"}


def test_physics_forecasts_have_no_future_event_access():
    rows = observations().query("timestamp_ms <= 28000")
    forecaster = PhysicsModel(SENSORS, ENV)
    with_future = forecaster.predict(rows, events(), horizons_s=[10])
    without_future = forecaster.predict(rows, events().iloc[:1], horizons_s=[10])
    pd.testing.assert_frame_equal(with_future, without_future)


def test_evaluation_rejects_relabeling_training_experiment_as_test():
    model = RidgeModel(SENSORS, ENV).fit(observations(), events(), metadata())
    info = metadata().iloc[:1].copy()
    info["split"] = "test"
    with pytest.raises(ValueError, match="overlap model training"):
        evaluate_models(model, observations(), events(), info)


def test_metrics_preserve_mock_and_measured_provenance():
    predictions = pd.DataFrame([
        {"split": "test", "data_origin": origin, "model": model, "horizon_s": 10,
         "experiment_id": origin, "prediction_c": prediction, "actual_c": 20.0, "inference_ms": 1.0}
        for origin in ("mock", "measured") for model, prediction in (("persistence", 22.0), ("ridge", 21.0))
    ])
    metrics = comparison_metrics(predictions)
    assert len(metrics) == 4
    np.testing.assert_allclose(metrics.query("model == 'ridge'").mae_improvement_pct, 50)


def test_three_sensor_mock_pipeline_keeps_raw_missing_and_forecasts_all_horizons(tmp_path):
    generate_mock_experiments(tmp_path, experiments=6, duration_s=120)
    rows, interventions, info = load_dataset(tmp_path)
    sensor_ids = [sensor.sensor_id for sensor in load_sensors()]
    assert sensor_ids == ["S1", "S2", "S3"]
    assert rows.raw_value.isna().all()
    assert set(rows.sensor_id) == set(sensor_ids)
    model = RidgeModel().fit(rows, interventions, info)
    run = rows[rows.experiment_id == model.training_experiment_ids[0]]
    matrix = observation_matrix(run, sensor_ids)
    assert regular_window(matrix, int(matrix.index.max()), 15, 2).shape == (15, 3)
    predictions = model.predict(run, interventions)
    assert len(predictions) == 9
    assert set(predictions.sensor_id) == set(sensor_ids)
    assert set(predictions.horizon_s) == {10, 30, 60}


def test_legacy_tables_are_normalized_without_rewriting_raw_files(tmp_path):
    rows = observations().drop(columns="raw_value")
    legacy_events = events().rename(columns={"initial_source_temp_c": "source_temp_c"})
    info = pd.DataFrame([{
        "experiment_id": "train_1", "start_time": "2026-12-20T12:00:00+00:00",
        "ambient_temp_c": 22, "sampling_interval_s": 2, "water_volume_ml": "",
        "configuration": json.dumps({"data_origin": "mock"}), "split": "train",
    }], columns=EXPERIMENT_COLUMNS)
    for name, frame in [("observations", rows), ("interventions", legacy_events), ("experiments", info)]:
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    original = {path.name: path.read_bytes() for path in tmp_path.glob("*.csv")}
    loaded_rows, loaded_events, _ = load_dataset(tmp_path)
    assert loaded_rows.raw_value.isna().all()
    assert "initial_source_temp_c" in loaded_events and "source_temp_c" not in loaded_events
    assert original == {path.name: path.read_bytes() for path in tmp_path.glob("*.csv")}
    canonical = active_sources(events(), "train_1", 28000)
    legacy = active_sources(legacy_events, "train_1", 28000)
    np.testing.assert_array_equal(canonical[0]["warm"], legacy[0]["warm"])
    assert canonical[1] == legacy[1]


def test_measured_geometry_requires_confirmation_but_mock_can_use_placeholders():
    sensors = [Sensor("S1", 8, 24, sensor_type="dht11", pin="D2", coordinates_confirmed=False)]
    configuration = {"data_origin": "measured", "sensors": [asdict(sensor) for sensor in sensors]}
    with pytest.raises(ValueError, match="coordinates are unconfirmed"):
        validate_geometry({"configuration": configuration}, sensors, ENV)
    configuration["data_origin"] = "mock"
    validate_geometry({"configuration": configuration}, sensors, ENV)


def test_measured_hardware_changes_and_stale_four_sensor_models_are_rejected():
    sensors = load_sensors()
    configuration = {"data_origin": "measured", "sensors": [{**asdict(sensor), "coordinates_confirmed": True} for sensor in sensors]}
    configuration["sensors"][0]["pin"] = "D8"
    with pytest.raises(ValueError, match="hardware/conversion mismatch"):
        validate_geometry({"configuration": configuration}, sensors, ENV)
    configuration = {"data_origin": "mock", "sensors": [asdict(sensor) for sensor in sensors]}
    with pytest.raises(ValueError, match="Sensor geometry mismatch for S4"):
        validate_geometry({"configuration": configuration}, sensors + [Sensor("S4", 32, 6)], ENV)


def test_legacy_measured_geometry_without_confirmation_flag_remains_readable():
    configuration = {"data_origin": "measured", "sensors": [{"sensor_id": sensor.sensor_id, "x_cm": sensor.x_cm, "y_cm": sensor.y_cm} for sensor in SENSORS]}
    validate_geometry({"configuration": configuration}, SENSORS, ENV)
