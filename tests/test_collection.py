import csv
from datetime import datetime, timedelta, timezone
import json
import math

import pytest

from collection.serial_reader import collect_serial, parse_serial_line
from collection.storage import ExperimentStore
from core.config import Sensor


def rows(root, name):
    with (root / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_persistence_keeps_provenance_offsets_and_invalid_readings(tmp_path):
    sensors = [Sensor("S1", 8, 24, offset_c=0.5), Sensor("S2", 8, 6), Sensor("S3", 32, 24)]
    store = ExperimentStore(tmp_path, sensors)
    store.start_experiment("MOCK01", data_origin="mock", configuration={"initial_sources": [{"source_id": "warm"}]})
    store.append_observations("MOCK01", 0, {"S1": 22.0, "S2": float("inf")})
    saved = rows(tmp_path, "observations.csv")
    assert float(saved[0]["temperature_c"]) == 22.5
    assert saved[0]["valid"] == "True"
    assert all(row["valid"] == "False" and math.isnan(float(row["temperature_c"])) for row in saved[1:])
    config = json.loads(rows(tmp_path, "experiments.csv")[0]["configuration"])
    assert config["data_origin"] == "mock"
    assert config["sensors"][0]["offset_c"] == 0.5
    assert config["initial_sources"] == [{"source_id": "warm"}]


def test_metadata_cannot_be_overwritten_and_offsets_are_frozen(tmp_path):
    store = ExperimentStore(tmp_path, [Sensor("S1", 8, 24, offset_c=0.5)])
    store.start_experiment("E01", data_origin="measured")
    other = ExperimentStore(tmp_path, [Sensor("S1", 8, 24, offset_c=5.0)])
    with pytest.raises(ValueError, match="already exists"):
        other.start_experiment("E01", data_origin="mock")
    other.append_observations("E01", 0, {"S1": 22.0})
    assert float(rows(tmp_path, "observations.csv")[0]["temperature_c"]) == 22.5


def test_timestamps_are_increasing_and_new_process_can_log(tmp_path):
    store = ExperimentStore(tmp_path, [Sensor("S1", 8, 24)])
    started = datetime.now(timezone.utc) - timedelta(seconds=2)
    store.start_experiment("E01", data_origin="measured", start_time=started)
    store.append_observations("E01", 0, {"S1": 22})
    for timestamp in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            store.append_observations("E01", timestamp, {"S1": 22})
    other = ExperimentStore(tmp_path, [Sensor("S1", 8, 24)])
    elapsed = other.elapsed_timestamp_ms("E01")
    assert 1900 <= elapsed <= 5000
    other.log_intervention("E01", elapsed, "add", "warm", 8, 15, 42)
    other.log_intervention("E01", elapsed, "remove", "warm")
    with pytest.raises(ValueError, match="backwards"):
        other.log_intervention("E01", elapsed - 1, "remove", "warm")
    assert len(rows(tmp_path, "interventions.csv")) == 2


@pytest.mark.parametrize("value", ["22.0", True, -41, 101, None, {"temperature_c": 22, "valid": False}])
def test_bad_temperature_recorded_invalid(value, tmp_path):
    store = ExperimentStore(tmp_path, [Sensor("S1", 8, 24)])
    store.start_experiment("E01", data_origin="measured")
    result = store.append_observations("E01", 0, {"S1": value})
    assert result[0]["valid"] is False
    assert math.isnan(result[0]["temperature_c"])


@pytest.mark.parametrize("line", [b"booting\n", b"\xff\n", b"[]", b'{"readings":{}}', b'{"timestamp_ms":-1,"readings":{}}', b'{"timestamp_ms":2,"readings":[]}'])
def test_serial_parser_rejects_malformed_frames(line):
    with pytest.raises(ValueError):
        parse_serial_line(line)


def test_serial_parser_keeps_failed_probe_for_validation():
    timestamp, readings = parse_serial_line(b'{"timestamp_ms":2000,"readings":{"S1":22.1,"S2":null}}\n')
    assert timestamp == 2000
    assert readings == {"S1": 22.1, "S2": None}


def test_rejects_conflicting_provenance_and_naive_start_time(tmp_path):
    store = ExperimentStore(tmp_path, [Sensor("S1", 8, 24)])
    with pytest.raises(ValueError, match="provenance"):
        store.start_experiment("E01", data_origin="measured", configuration={"data_origin": "mock"})
    with pytest.raises(ValueError, match="timezone-aware"):
        store.start_experiment("E01", data_origin="measured", start_time="2026-12-20T10:00:00")
    assert rows(tmp_path, "experiments.csv") == []


def test_serial_loop_buffers_fragments_and_saves_invalid_missing_probe(tmp_path, monkeypatch):
    import collection.serial_reader as reader

    clock = [0.0]

    class FakePort:
        closed = False

        def __init__(self):
            self.chunks = iter([
                b"booting\n",
                b'{"timestamp_ms":1000,',
                b'"readings":{"S1":22.0}}\n',
                b'{"timestamp_ms":1000,"readings":{"S1":99}}\n',
                b'{"timestamp_ms":3000,"readings":{}}\n',
            ])

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def read_until(self, expected, size):
            assert expected == b"\n" and size == 4096
            clock[0] += 0.1
            return next(self.chunks, b"")

    port = FakePort()
    monkeypatch.setattr(reader.serial, "Serial", lambda **_: port)
    monkeypatch.setattr(reader.time, "monotonic", lambda: clock[0])
    result = collect_serial("fake", tmp_path, "E01", duration_s=0.8, sensors=[Sensor("S1", 8, 24)])
    saved = rows(tmp_path, "observations.csv")
    assert result["frames"] == 2 and port.closed
    assert int(saved[1]["timestamp_ms"]) - int(saved[0]["timestamp_ms"]) == 2000
    assert float(saved[0]["temperature_c"]) == 22.0
    assert saved[1]["valid"] == "False"
    assert json.loads(rows(tmp_path, "experiments.csv")[0]["configuration"])["data_origin"] == "measured"
