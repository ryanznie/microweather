from dataclasses import asdict
import json

import pandas as pd
import pytest
import yaml

from collection.calibrate_sensors import apply_offsets, calibrate_offsets
from core.config import Sensor


def fixture_data(samples=300, origin="measured"):
    sensors = [Sensor("S1", 8, 24, sensor_type="dht11", pin="D2", coordinates_confirmed=False),
               Sensor("S2", 8, 6, offset_c=0.5, pin="A0", coordinates_confirmed=False),
               Sensor("S3", 32, 24, offset_c=-0.2, pin="A1", coordinates_confirmed=False)]
    configuration = {"data_origin": origin, "sensors_colocated": True, "sensors": [asdict(s) for s in sensors]}
    metadata = pd.DataFrame([{"experiment_id": "CAL", "split": "calibration", "sampling_interval_s": 2.0,
                              "configuration": json.dumps(configuration)}])
    observations = pd.DataFrame([
        {"experiment_id": "CAL", "timestamp_ms": step * 2000, "sensor_id": sensor.sensor_id,
         "raw_value": None, "temperature_c": temperature, "valid": True}
        for step in range(samples) for sensor, temperature in zip(sensors, [22.0, 23.5, 21.0])
    ])
    return sensors, metadata, observations


def test_relative_offset_accounts_for_previously_applied_correction_once():
    _, metadata, observations = fixture_data()
    report = calibrate_offsets(observations, metadata, "CAL")
    assert report["covered_duration_s"] == 600
    assert report["common_valid_snapshots"] == 300
    assert report["sensors"]["S2"]["recommended_offset_c"] == pytest.approx(-1.0)
    assert report["sensors"]["S3"]["recommended_offset_c"] == pytest.approx(0.8)
    assert report["sensors"]["S1"]["recommended_offset_c"] == 0
    assert report["data_origin"] == "measured"


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_no_experimental_forecasting_split_can_calibrate_offsets(split):
    _, metadata, observations = fixture_data()
    metadata.loc[0, "split"] = split
    with pytest.raises(ValueError, match="calibration split"):
        calibrate_offsets(observations, metadata, "CAL")


def test_colocation_is_explicit_not_inferred_from_sensor_readings():
    _, metadata, observations = fixture_data()
    configuration = json.loads(metadata.loc[0, "configuration"])
    configuration["sensors_colocated"] = False
    metadata.loc[0, "configuration"] = json.dumps(configuration)
    with pytest.raises(ValueError, match="sensors_colocated"):
        calibrate_offsets(observations, metadata, "CAL")


def test_unconfirmed_conversion_prevents_false_sensor_calibration():
    _, metadata, observations = fixture_data()
    configuration = json.loads(metadata.loc[0, "configuration"])
    configuration["sensors"][1]["conversion"] = {"kind": "ntc_beta", "confirmed": False}
    metadata.loc[0, "configuration"] = json.dumps(configuration)
    with pytest.raises(ValueError, match="S2"):
        calibrate_offsets(observations, metadata, "CAL")


def test_short_or_sparse_calibration_does_not_pass():
    _, metadata, observations = fixture_data(samples=100)
    with pytest.raises(ValueError, match="600 s"):
        calibrate_offsets(observations, metadata, "CAL")
    _, metadata, observations = fixture_data()
    observations.loc[(observations.sensor_id == "S2") & (observations.timestamp_ms % 10000 != 0), "valid"] = False
    observations.loc[observations.timestamp_ms == observations.timestamp_ms.max(), "valid"] = True
    with pytest.raises(ValueError, match="80%"):
        calibrate_offsets(observations, metadata, "CAL")


def test_other_experiments_cannot_change_offset_recommendations():
    _, metadata, observations = fixture_data()
    extraneous = observations.copy()
    extraneous["experiment_id"] = "TEST"
    extraneous["temperature_c"] = 500
    expected = calibrate_offsets(observations, metadata, "CAL")
    assert calibrate_offsets(pd.concat([observations, extraneous]), metadata, "CAL") == expected


def test_apply_checks_identity_and_does_not_double_apply(tmp_path):
    sensors, metadata, observations = fixture_data()
    report = calibrate_offsets(observations, metadata, "CAL")
    config = tmp_path / "sensors.yaml"
    config.write_text(yaml.safe_dump({"sensors": [asdict(sensor) for sensor in sensors]}))
    apply_offsets(report, config)
    updated = yaml.safe_load(config.read_text())
    assert updated["sensors"][1]["offset_c"] == pytest.approx(-1.0)
    assert updated["sensors"][1]["coordinates_confirmed"] is False
    with pytest.raises(ValueError, match="stale or already applied"):
        apply_offsets(report, config)


def test_mock_report_and_changed_hardware_cannot_update_physical_config(tmp_path):
    sensors, metadata, observations = fixture_data(origin="mock")
    report = calibrate_offsets(observations, metadata, "CAL")
    config = tmp_path / "sensors.yaml"
    document = {"sensors": [asdict(sensor) for sensor in sensors]}
    config.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="measured"):
        apply_offsets(report, config)
    report["data_origin"] = "measured"
    document["sensors"][1]["pin"] = "A2"
    config.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="Hardware/conversion"):
        apply_offsets(report, config)
