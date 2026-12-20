import pandas as pd

from core.dashboard import active_sources, latest_readings, realized_forecasts


def test_source_replay_never_uses_future_events():
    events = pd.DataFrame([
        {"timestamp_ms": 1000, "event": "add", "source_id": "warm", "x_cm": 8, "y_cm": 15, "source_temp_c": 45},
        {"timestamp_ms": 3000, "event": "remove", "source_id": "warm"},
    ])
    assert not active_sources(events, 0)
    assert active_sources(events, 2000)["warm"].temperature_c == 45
    assert not active_sources(events, 3000)


def test_failed_sensor_is_not_silently_forward_filled():
    observations = pd.DataFrame([
        {"timestamp_ms": 0, "sensor_id": "S1", "temperature_c": 22, "valid": True},
        {"timestamp_ms": 2000, "sensor_id": "S1", "temperature_c": float("nan"), "valid": False},
        {"timestamp_ms": 2000, "sensor_id": "S2", "temperature_c": 23, "valid": True},
    ])
    timestamp, readings = latest_readings(observations)
    assert timestamp == 2000
    assert readings == {"S2": 23.0}


def test_realized_forecast_accepts_clock_jitter_without_filling_gaps():
    forecasts = pd.DataFrame([
        {"sensor_id": "S1", "target_time_ms": 10000, "temperature_c": 22.0},
        {"sensor_id": "S1", "target_time_ms": 12000, "temperature_c": 22.0},
        {"sensor_id": "S1", "target_time_ms": 14000, "temperature_c": 22.0},
    ])
    observations = pd.DataFrame([
        {"sensor_id": "S1", "timestamp_ms": 10003, "temperature_c": 23.0, "valid": True},
        {"sensor_id": "S1", "timestamp_ms": 12001, "temperature_c": float("nan"), "valid": False},
    ])
    matched = realized_forecasts(forecasts, observations, 2.0)
    assert matched.target_time_ms.tolist() == [10000]
    assert matched.actual_timestamp_ms.tolist() == [10003]


def test_source_replay_accepts_current_contract():
    events = pd.DataFrame([{"timestamp_ms": 0, "event": "add", "source_id": "warm", "x_cm": 8,
                            "y_cm": 15, "initial_source_temp_c": 42}])
    assert active_sources(events, 0)["warm"].temperature_c == 42
