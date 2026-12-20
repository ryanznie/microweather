import csv
from datetime import datetime, timedelta, timezone
import json
import math

import pytest

from collection.serial_reader import collect_serial, parse_serial_line
from collection.storage import ExperimentStore
from core.config import Sensor, load_hardware_config, load_sensors
from core.contracts import INTERVENTION_COLUMNS, OBSERVATION_COLUMNS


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
    assert math.isnan(float(saved[0]["raw_value"]))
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
    _, raw_readings = parse_serial_line(b'{"timestamp_ms":2000,"readings":{"S1":{"raw_value":22},"S2":{"raw_value":512}}}\n')
    assert raw_readings == {"S1": {"raw_value": 22}, "S2": {"raw_value": 512}}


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


def test_raw_packets_preserve_adc_without_guessing_unknown_temperature(tmp_path):
    sensors = [
        Sensor("S1", 8, 24, offset_c=0.5, sensor_type="dht11", pin="D2"),
        Sensor("S2", 8, 6, sensor_type="grove_analog_temperature", pin="A0",
               conversion={"kind": "ntc_beta", "confirmed": False}),
        Sensor("S3", 32, 24, sensor_type="keyes_analog_thermistor", pin="A1",
               conversion={"kind": "unconfigured", "confirmed": False}),
    ]
    store = ExperimentStore(tmp_path, sensors)
    store.start_experiment("E01", data_origin="measured")
    result = store.append_observations("E01", 0, {
        "S1": {"raw_value": 22, "temperature_c": 99, "valid": True},
        "S2": {"raw_value": 512, "temperature_c": 25},
        "S3": {"raw_value": 498},
    })
    assert result[0]["raw_value"] == 22
    assert result[0]["temperature_c"] == 22.5
    assert result[0]["valid"] is True
    assert [item["raw_value"] for item in result[1:]] == [512, 498]
    assert all(item["valid"] is False and math.isnan(item["temperature_c"]) for item in result[1:])
    assert list(rows(tmp_path, "observations.csv")[0]) == OBSERVATION_COLUMNS
    config = store.get_experiment("E01")["configuration"]
    assert config["schema_version"] == 2
    assert config["hardware"]["board"] == "arduino_mega_2560"
    assert config["sensors"][1]["pin"] == "A0"
    assert config["pending_conversion_sensor_ids"] == ["S2", "S3"]


def test_invalid_raw_does_not_fall_back_to_supplied_celsius(tmp_path):
    store = ExperimentStore(tmp_path, [Sensor("S1", 8, 24)])
    store.start_experiment("E01", data_origin="measured")
    result = store.append_observations("E01", 0, {"S1": {"raw_value": None, "temperature_c": 23}})
    assert result[0]["raw_value"] is None
    assert result[0]["valid"] is False


def test_unconfirmed_analog_temperature_only_packet_is_invalid(tmp_path):
    sensor = Sensor("S2", 8, 6, conversion={"kind": "unconfigured", "confirmed": False})
    store = ExperimentStore(tmp_path, [sensor])
    store.start_experiment("E01", data_origin="measured")
    result = store.append_observations("E01", 0, {"S2": {"temperature_c": 23}})
    assert result[0]["valid"] is False
    assert math.isnan(result[0]["raw_value"])
    # Simulated Celsius values are explicitly distinct from physical ADC readings.
    store.start_experiment("MOCK01", data_origin="mock")
    assert store.append_observations("MOCK01", 0, {"S2": 23})[0]["valid"] is True


def test_intervention_canonical_name_and_legacy_alias_conflict(tmp_path):
    store = ExperimentStore(tmp_path, [Sensor("S1", 8, 24)])
    store.start_experiment("E01", data_origin="measured")
    result = store.log_intervention("E01", 0, "add", "warm", 8, 15, initial_source_temp_c=42)
    assert result["initial_source_temp_c"] == 42
    assert "source_temp_c" not in result
    store.log_intervention("E01", 1000, "add", "cold", 32, 15, source_temp_c=8)
    with pytest.raises(ValueError, match="Conflicting"):
        store.log_intervention("E01", 2000, "add", "conflict", 8, 15,
                               initial_source_temp_c=42, source_temp_c=8)
    assert list(rows(tmp_path, "interventions.csv")[0]) == INTERVENTION_COLUMNS
    assert len(rows(tmp_path, "interventions.csv")) == 2


def test_colocation_requires_calibration_split_without_opening_serial(tmp_path, monkeypatch):
    import collection.serial_reader as reader

    monkeypatch.setattr(reader.serial, "Serial", lambda **_: pytest.fail("Should not open serial"))
    with pytest.raises(ValueError, match="split='calibration'"):
        collect_serial("fake", tmp_path, "E01", duration_s=1, colocated=True)


def test_serial_device_reset_closes_connection_and_preserves_completed_rows(tmp_path, monkeypatch):
    import collection.serial_reader as reader

    class FakePort:
        closed = False

        def __init__(self):
            self.lines = iter([
                b'{"timestamp_ms":3000,"readings":{"S1":22}}\n',
                b'{"timestamp_ms":100,"readings":{"S1":23}}\n',
            ])

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def read_until(self, *_args, **_kwargs):
            return next(self.lines)

    connection = FakePort()
    monkeypatch.setattr(reader.serial, "Serial", lambda **_: connection)
    with pytest.raises(RuntimeError, match="clock reset"):
        collect_serial("fake", tmp_path, "E01", duration_s=1, sensors=[Sensor("S1", 8, 24)],
                       split="calibration", colocated=True)
    assert connection.closed
    assert len(rows(tmp_path, "observations.csv")) == 1
    assert json.loads(rows(tmp_path, "experiments.csv")[0]["configuration"])["sensors_colocated"] is True


def test_fake_serial_default_mega_raw_packet_preserves_three_sensor_identities(tmp_path, monkeypatch):
    """Exercise fixture bytes through the full collector, never a physical port."""
    import collection.serial_reader as reader

    sensors, hardware = load_sensors(), load_hardware_config()
    clock = [0.0]

    class FakeMega:
        closed = False

        def __init__(self):
            self.frames = iter([
                b'{"timestamp_ms":2000,"readings":{"S1":{"raw_value":22,"valid":true},'
                b'"S2":{"raw_value":512},"S3":{"raw_value":498}}}\n',
            ])

        def __enter__(self):
            # Mutations after start_experiment must not change its stored identity
            # or conversion/offset snapshot used for subsequent sensor readings.
            hardware["board"] = "changed_after_start"
            hardware["sensor_connections"]["S1"]["pin"] = "D99"
            sensors[0].conversion["confirmed"] = False
            return self

        def __exit__(self, *_):
            self.closed = True

        def read_until(self, expected, size):
            assert expected == b"\n" and size == 4096
            clock[0] += 0.1
            return next(self.frames, b"")

    port = FakeMega()

    def fake_serial(**parameters):
        assert parameters == {"port": "TEST_ONLY_FAKE_MEGA", "baudrate": 115200, "timeout": 1.0}
        return port

    monkeypatch.setattr(reader.serial, "Serial", fake_serial)
    monkeypatch.setattr(reader.time, "monotonic", lambda: clock[0])
    result = collect_serial("TEST_ONLY_FAKE_MEGA", tmp_path, "TEST_FIXTURE", duration_s=0.4,
                            sensors=sensors, hardware=hardware, split="calibration", colocated=True)
    assert result["frames"] == 1 and port.closed
    saved = rows(tmp_path, "observations.csv")
    assert len(saved) == 3 and all(list(record) == OBSERVATION_COLUMNS for record in saved)
    assert [record["sensor_id"] for record in saved] == ["S1", "S2", "S3"]
    assert [float(record["raw_value"]) for record in saved] == [22, 512, 498]
    assert [record["valid"] for record in saved] == ["True", "False", "False"]
    assert float(saved[0]["temperature_c"]) == 22
    assert all(math.isnan(float(record["temperature_c"])) for record in saved[1:])
    assert len({record["timestamp_ms"] for record in saved}) == 1
    config = json.loads(rows(tmp_path, "experiments.csv")[0]["configuration"])
    assert config["schema_version"] == 2 and config["sensors_colocated"] is True
    assert config["hardware"]["board"] == "arduino_mega_2560"
    assert config["hardware"]["sensor_connections"]["S1"]["pin"] == "D2"
    assert [(sensor["sensor_id"], sensor["sensor_type"], sensor["pin"]) for sensor in config["sensors"]] == [
        ("S1", "dht11", "D2"), ("S2", "grove_analog_temperature", "A0"),
        ("S3", "keyes_analog_thermistor", "A1"),
    ]
    assert config["sensors"][0]["conversion"]["confirmed"] is True
    assert config["pending_conversion_sensor_ids"] == ["S2", "S3"]


FOUR_CHANNEL_FRAME = (b'{"timestamp_ms":2000,"readings":{"S1":24.6,"S4":null},'
                      b'"raw_readings":{"S1":24.6,"S2":1023,"S3":1021,"S4":null}}\n')


def test_parser_folds_four_channel_firmware_raw_readings():
    """hardware/sensors/sensors.ino sends plain readings plus raw_readings."""
    timestamp, readings = parse_serial_line(FOUR_CHANNEL_FRAME)
    assert timestamp == 2000
    assert readings == {
        "S1": {"raw_value": 24.6, "valid": True},
        "S2": {"raw_value": 1023, "valid": True},
        "S3": {"raw_value": 1021, "valid": True},
        "S4": {"raw_value": None, "valid": False},
    }
    with pytest.raises(ValueError, match="raw_readings"):
        parse_serial_line(b'{"timestamp_ms":1,"readings":{},"raw_readings":[1]}\n')


class _OneFramePort:
    def __init__(self, frame, clock):
        self.frames, self.clock = iter([frame]), clock
        self.port, self.dtr, self.rts, self.is_open, self.events = None, True, True, False, []

    def open(self):
        self.events.append(("open", self.port, self.dtr, self.rts))
        self.is_open = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.is_open = False

    def read_until(self, expected, size):
        self.clock[0] += 0.1
        return next(self.frames, b"")


def test_four_channel_frame_collects_dht11_celsius_and_raw_adc(tmp_path, monkeypatch):
    import collection.serial_reader as reader

    clock = [0.0]
    port = _OneFramePort(FOUR_CHANNEL_FRAME, clock)
    monkeypatch.setattr(reader.serial, "Serial", lambda **_: port)
    monkeypatch.setattr(reader.time, "monotonic", lambda: clock[0])
    result = collect_serial("FAKE", tmp_path, "FOUR_CH", duration_s=0.3)
    assert result["frames"] == 1
    saved = {record["sensor_id"]: record for record in rows(tmp_path, "observations.csv")}
    assert set(saved) == {"S1", "S2", "S3"}
    assert saved["S1"]["valid"] == "True" and float(saved["S1"]["temperature_c"]) == 24.6
    assert float(saved["S2"]["raw_value"]) == 1023 and saved["S2"]["valid"] == "False"
    assert float(saved["S3"]["raw_value"]) == 1021


def test_no_reset_opens_port_with_dtr_and_rts_low(tmp_path, monkeypatch):
    import collection.serial_reader as reader

    clock = [0.0]
    port = _OneFramePort(FOUR_CHANNEL_FRAME, clock)
    opened_with = {}

    def fake_serial(**parameters):
        opened_with.update(parameters)
        return port

    monkeypatch.setattr(reader.serial, "Serial", fake_serial)
    monkeypatch.setattr(reader.time, "monotonic", lambda: clock[0])
    collect_serial("FAKE", tmp_path, "NO_RESET", duration_s=0.3, reset_on_open=False)
    assert opened_with["port"] is None  # not opened on construction
    assert port.events == [("open", "FAKE", False, False)]
