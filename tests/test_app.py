"""Exercise the actual dashboard, including state changes and CSV playback."""

from pathlib import Path
from dataclasses import asdict
import csv
import json
import shutil

from streamlit.testing.v1 import AppTest

import core.config
from collection.storage import ExperimentStore
from core.config import Sensor, load_sensors
from core.contracts import EXPERIMENT_COLUMNS, LEGACY_OBSERVATION_COLUMNS, LEGACY_INTERVENTION_COLUMNS


def button(app, label):
    return next(item for item in app.button if item.label == label)


def test_mock_dashboard_interventions_forecasts_and_csv_mode(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    shutil.copytree(project / "config", tmp_path / "config")
    monkeypatch.setattr(core.config, "ROOT", tmp_path)
    app = AppTest.from_file(str(project / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert len(app.metric) == 3
    button(app, "Add source").click().run()
    assert not app.exception
    assert len(app.session_state.mock["sim"].sources) == 1
    button(app, "Advance 60 simulated seconds").click().run()
    assert not app.exception
    assert app.session_state.mock["sim"].time_s == 60
    assert app.session_state.mock["sim"].field.max() > 22
    app.sidebar.selectbox[0].set_value("Persistence").run()
    assert not app.exception
    app.sidebar.selectbox[1].set_value("S3").run()
    assert not app.exception
    assert any("held-out" in item.label for item in app.metric)
    app.sidebar.radio[0].set_value("Recorded / live CSV").run()
    assert not app.exception
    assert any("MOCK DATA" in item.value for item in app.info)
    app.sidebar.selectbox[0].set_value("Ridge").run()
    assert not app.exception
    assert any("Train ridge first" in item.value for item in app.warning)


def test_pending_measured_setup_displays_raw_without_assuming_celsius(tmp_path, monkeypatch):
    """Test-only packets exercise pending setup; they are not physical measurements."""
    project = Path(__file__).resolve().parents[1]
    shutil.copytree(project / "config", tmp_path / "config")
    monkeypatch.setattr(core.config, "ROOT", tmp_path)
    root = tmp_path / "data/raw/mega2560"
    store = ExperimentStore(root, sensors=load_sensors())
    store.start_experiment("UNIT_FIXTURE", data_origin="measured")
    store.append_observations("UNIT_FIXTURE", 0, {
        "S1": {"raw_value": 22}, "S2": {"raw_value": 512}, "S3": {"raw_value": "malformed"},
    })
    app = AppTest.from_file(str(project / "app.py"), default_timeout=20).run()
    app.sidebar.radio[0].set_value("Recorded / live CSV").run()
    assert not app.exception
    assert [item.value for item in app.metric] == ["22.00 °C", "Unavailable", "Unavailable"]
    assert any("coordinates" in item.value for item in app.warning)
    displayed = app.dataframe[0].value
    assert displayed.loc[displayed.sensor_id == "S2", "raw_value"].iloc[0] == "512"
    assert displayed.loc[displayed.sensor_id == "S2", "temperature_c"].isna().all()


def test_legacy_four_sensor_csv_view_is_read_only(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    shutil.copytree(project / "config", tmp_path / "config")
    monkeypatch.setattr(core.config, "ROOT", tmp_path)
    root = tmp_path / "legacy"
    root.mkdir()
    sensors = [asdict(Sensor(f"S{i}", x, y)) for i, (x, y) in enumerate([(8,24),(8,6),(32,24),(32,6)], 1)]
    config = json.dumps({"data_origin": "mock", "sensors": sensors})
    tables = {
        "experiments.csv": (EXPERIMENT_COLUMNS, [["OLD", "2026-01-01T00:00:00+00:00", 22, 2, "", config, "train"]]),
        "observations.csv": (LEGACY_OBSERVATION_COLUMNS, [["OLD", 0, sensor["sensor_id"], 22, True] for sensor in sensors]),
        "interventions.csv": (LEGACY_INTERVENTION_COLUMNS, [["OLD", 0, "add", "warm", 8, 15, 42]]),
    }
    for name, (columns, rows) in tables.items():
        with (root / name).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
    before = {name: (root / name).read_bytes() for name in tables}
    app = AppTest.from_file(str(project / "app.py"), default_timeout=20).run()
    app.sidebar.radio[0].set_value("Recorded / live CSV").run()
    next(item for item in app.sidebar.text_input if item.label == "Collection folder").set_value(str(root)).run()
    assert not app.exception
    assert len(app.metric) == 4
    assert all((root / name).read_bytes() == content for name, content in before.items())
