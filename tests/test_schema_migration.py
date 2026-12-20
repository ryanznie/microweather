import csv
import json

import pytest

from collection.migrate_csv import migrate_csv
from collection.storage import ExperimentStore
from core.config import Sensor
from core.contracts import EXPERIMENT_COLUMNS, INTERVENTION_COLUMNS, LEGACY_INTERVENTION_COLUMNS, LEGACY_OBSERVATION_COLUMNS, OBSERVATION_COLUMNS


def legacy_tables(path):
    path.mkdir()
    for filename, columns, records in (
        ("observations.csv", LEGACY_OBSERVATION_COLUMNS, [["OLD", 0, "S1", "22.125", True]]),
        ("interventions.csv", LEGACY_INTERVENTION_COLUMNS, [["OLD", 0, "add", "warm", 8, 15, "42.125"]]),
        ("experiments.csv", EXPERIMENT_COLUMNS, [["OLD", "2026-12-20T00:00:00+00:00", 22, 2, "", json.dumps({"data_origin": "mock", "sensors": [{"sensor_id": "S1", "x_cm": 8, "y_cm": 24}]}), "train"]]),
    ):
        with (path / filename).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(records)


def test_migration_copies_without_changing_originals_or_inventing_raw(tmp_path):
    source, destination = tmp_path / "old", tmp_path / "new"
    legacy_tables(source)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    migrate_csv(source, destination)
    assert before == {path.name: path.read_bytes() for path in source.iterdir()}
    with (destination / "observations.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == OBSERVATION_COLUMNS
        record = next(reader)
        assert record["raw_value"] == ""
        assert record["temperature_c"] == "22.125"
    with (destination / "interventions.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == INTERVENTION_COLUMNS
        assert next(reader)["initial_source_temp_c"] == "42.125"
    store = ExperimentStore(destination, [Sensor("S1", 8, 24)])
    assert store.get_experiment("OLD")["configuration"]["data_origin"] == "mock"
    store.start_experiment("NEW", data_origin="mock")
    store.append_observations("NEW", 0, {"S1": 22})


def test_existing_destination_is_never_overwritten(tmp_path):
    source, destination = tmp_path / "old", tmp_path / "new"
    legacy_tables(source)
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="must not exist"):
        migrate_csv(source, destination)
    assert marker.read_text() == "keep"


def test_legacy_writer_fails_with_migration_hint_without_modifying_files(tmp_path):
    source = tmp_path / "old"
    legacy_tables(source)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    with pytest.raises(ValueError, match="migrate_csv"):
        ExperimentStore(source, [Sensor("S1", 8, 24)])
    assert before == {path.name: path.read_bytes() for path in source.iterdir() if path.suffix == ".csv"}
