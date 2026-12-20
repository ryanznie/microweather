"""Copy legacy CSV tables to schema v2 without modifying their source directory."""

import argparse
import csv
import json
from pathlib import Path

from core.contracts import (
    EXPERIMENT_COLUMNS,
    INTERVENTION_COLUMNS,
    LEGACY_INTERVENTION_COLUMNS,
    LEGACY_OBSERVATION_COLUMNS,
    OBSERVATION_COLUMNS,
    SCHEMA_VERSION,
)


def migrate_csv(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError("Migration destination must not exist; source files are left unchanged")
    tables = {}
    for name, expected, legacy in (
        ("observations.csv", OBSERVATION_COLUMNS, LEGACY_OBSERVATION_COLUMNS),
        ("interventions.csv", INTERVENTION_COLUMNS, LEGACY_INTERVENTION_COLUMNS),
        ("experiments.csv", EXPERIMENT_COLUMNS, EXPERIMENT_COLUMNS),
    ):
        with (source / name).open(newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames not in (expected, legacy):
                raise ValueError(f"Unrecognized schema in {source / name}; no files copied")
            records = list(reader)
        tables[name] = (expected, records)
    for record in tables["observations.csv"][1]:
        record.setdefault("raw_value", "")
    for record in tables["interventions.csv"][1]:
        if "source_temp_c" in record:
            record["initial_source_temp_c"] = record.pop("source_temp_c")
    for record in tables["experiments.csv"][1]:
        config = json.loads(record["configuration"])
        config.setdefault("schema_migration", {
            "from_version": config.get("schema_version", 1),
            "to_version": SCHEMA_VERSION,
            "note": "Copied to a new directory; legacy raw readings remain unavailable",
        })
        config["schema_version"] = SCHEMA_VERSION
        record["configuration"] = json.dumps(config, sort_keys=True, allow_nan=False)
    destination.mkdir(parents=True, exist_ok=False)
    for name, (columns, records) in tables.items():
        with (destination / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    destination = migrate_csv(args.source, args.destination)
    print(f"Copied CSVs to {destination}; original files are unchanged.")


if __name__ == "__main__":
    main()
