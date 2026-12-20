import json

import pandas as pd
import pytest

from evaluation.reconstruction import reconstruction_metrics


def test_leave_one_out_target_is_excluded_from_estimate():
    observations = pd.DataFrame([
        {"experiment_id": "T", "timestamp_ms": 0, "sensor_id": f"S{i}", "temperature_c": 30 if i == 4 else 20, "valid": True}
        for i in range(1, 5)
    ])
    configuration = {
        "data_origin": "mock",
        "sensors": [
            {"sensor_id": "S1", "x_cm": 8, "y_cm": 24},
            {"sensor_id": "S2", "x_cm": 8, "y_cm": 6},
            {"sensor_id": "S3", "x_cm": 32, "y_cm": 24},
            {"sensor_id": "S4", "x_cm": 32, "y_cm": 6},
        ],
    }
    metadata = pd.DataFrame([{"experiment_id": "T", "split": "test", "configuration": json.dumps(configuration)}])
    metrics = reconstruction_metrics(observations, metadata, stride=1)
    held_out = metrics.loc[metrics.sensor_id == "S4"].iloc[0]
    assert held_out.mae_c == pytest.approx(10)
    assert held_out.validation_type == "leave_one_input_out"
