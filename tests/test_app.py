"""Exercise the actual dashboard, including state changes and CSV playback."""

from pathlib import Path
import shutil

from streamlit.testing.v1 import AppTest

import core.config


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
    app.sidebar.text_input[0].set_value(str(tmp_path / "data/synthetic/dashboard")).run()
    assert not app.exception
    assert any("MOCK DATA" in item.value for item in app.info)
    app.sidebar.selectbox[0].set_value("Ridge").run()
    assert not app.exception
    assert any("Train ridge first" in item.value for item in app.warning)
