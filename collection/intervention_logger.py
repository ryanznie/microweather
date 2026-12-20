"""Timestamp a physical source intervention on an existing experiment clock."""

import argparse
import json

from collection.storage import ExperimentStore
from core.config import load_hardware_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", choices=["add", "remove"])
    parser.add_argument("source_id")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--timestamp-ms", type=int, help="Omit to use experiment elapsed wall time")
    parser.add_argument("--x-cm", type=float)
    parser.add_argument("--y-cm", type=float)
    parser.add_argument("--initial-source-temp-c", type=float)
    parser.add_argument("--source-temp-c", type=float, help="Legacy spelling; conflicting values are rejected")
    args = parser.parse_args()
    store = ExperimentStore(args.output or load_hardware_config()["default_data_directory"])
    metadata = store.get_experiment(args.experiment_id)
    if metadata["configuration"].get("elapsed_clock") == "simulation" and args.timestamp_ms is None:
        parser.error("Mock simulation clocks require an explicit --timestamp-ms")
    timestamp_ms = args.timestamp_ms if args.timestamp_ms is not None else store.elapsed_timestamp_ms(args.experiment_id)
    try:
        result = store.log_intervention(args.experiment_id, timestamp_ms, args.event, args.source_id,
                                       args.x_cm, args.y_cm, initial_source_temp_c=args.initial_source_temp_c,
                                       source_temp_c=args.source_temp_c)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
