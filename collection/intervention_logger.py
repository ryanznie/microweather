"""Timestamp a physical source intervention on an existing experiment clock."""

import argparse
import json

from collection.storage import ExperimentStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", choices=["add", "remove"])
    parser.add_argument("source_id")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output", default="data/raw")
    parser.add_argument("--timestamp-ms", type=int, help="Omit to use experiment elapsed wall time")
    parser.add_argument("--x-cm", type=float)
    parser.add_argument("--y-cm", type=float)
    parser.add_argument("--initial-source-temp-c", "--source-temp-c", type=float)
    args = parser.parse_args()
    store = ExperimentStore(args.output)
    metadata = store.get_experiment(args.experiment_id)
    if metadata["configuration"].get("elapsed_clock") == "simulation" and args.timestamp_ms is None:
        parser.error("Mock simulation clocks require an explicit --timestamp-ms")
    timestamp_ms = args.timestamp_ms if args.timestamp_ms is not None else store.elapsed_timestamp_ms(args.experiment_id)
    result = store.log_intervention(
        args.experiment_id, timestamp_ms, args.event, args.source_id,
        x_cm=args.x_cm, y_cm=args.y_cm, initial_source_temp_c=args.initial_source_temp_c,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
