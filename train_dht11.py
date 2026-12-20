"""Single-sensor forecast for the Seeed Studio Grove DHT11 on Arduino digital pin 2 (S1).

Ridge regression on the last 15 S1 readings (28 s of history at 2 s spacing) relative to the current
reading, plus 10 s and 30 s slopes. With --ice-feature it also gets an
"ice present now" flag read from each run's *.note.json. For each horizon
(10, 30, 60 s) the model predicts the change from the current reading.

Splits are whole cycles, so no ice cycle appears in both train and test. Default:
train on the pilot cooling + its recovery (one cycle), test on the later cycle.

    .venv/Scripts/python.exe train_dht11.py
    .venv/Scripts/python.exe train_dht11.py --train ICE_CYCLE_A2_20261220_164253 --test BOX_ICE_PILOT_20261220_152801 BOX_RECOVERY_20261220_153434
    .venv/Scripts/python.exe train_dht11.py --final --train BOX_ICE_PILOT_20261220_152801 BOX_RECOVERY_20261220_153434 ICE_CYCLE_A2_20261220_164253

Only --final saves a model (ridge_dht11.pkl + training.json); evaluation runs
write metrics.csv and evaluation.json, so they never overwrite a final model.
"""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SENSOR = "S1"
INTERVAL_S = 2.0
HORIZONS_S = (10, 30, 60)
HISTORY = 15  # samples, spanning 14 intervals = 28 s at 2 s ("30 s" in labels)
DEFAULT_TRAIN = ["BOX_ICE_PILOT_20261220_152801", "BOX_RECOVERY_20261220_153434"]
DEFAULT_TEST = ["ICE_CYCLE_A2_20261220_164253"]


def load_series(observations, experiment_id):
    """Return S1 Celsius readings on a regular 2 s grid; gaps stay NaN."""
    rows = observations[(observations.experiment_id == experiment_id)
                        & (observations.sensor_id == SENSOR)
                        & (observations.valid.astype(str) == "True")]
    if rows.empty:
        raise SystemExit(f"No valid {SENSOR} readings for {experiment_id}")
    t = rows.timestamp_ms.to_numpy(dtype=float)
    steps = np.round((t - t.min()) / (INTERVAL_S * 1000)).astype(int)
    series = np.full(steps.max() + 1, np.nan)
    series[steps] = pd.to_numeric(rows.temperature_c).to_numpy()
    return series


def ice_interval(data_dir, experiment_id):
    """Return (add_ms, remove_ms) from the run's note; None means never/unknown bound.

    Raises if the note does not say when ice was present.
    """
    path = data_dir / f"{experiment_id}.note.json"
    note = json.loads(path.read_text()) if path.exists() else {}
    if note.get("exclude_from_training"):
        raise SystemExit(f"{experiment_id} is marked exclude_from_training")
    if "ice_add_ms" in note:
        return float(note["ice_add_ms"]), float(note.get("ice_remove_confirmed_ms_exact",
                                                         note.get("ice_remove_estimated_ms", np.inf)))
    if note.get("reported_event") == "ice added":
        return float(note["approximate_timestamp_ms"]), np.inf
    if note.get("reported_event") == "ice removed":
        return np.inf, np.inf  # removed before recording: never present
    raise SystemExit(f"No usable ice timing for {experiment_id}; cannot use --ice-feature")


def ice_flags(length, interval):
    if interval is None:
        return None
    t_ms = np.arange(length) * INTERVAL_S * 1000
    return ((t_ms >= interval[0]) & (t_ms < interval[1])).astype(float)


def features(window, ice_now=None):
    current = window[-1]
    relative = window - current
    slope_10 = (window[-1] - window[-6]) / 10.0
    slope_30 = (window[-1] - window[0]) / ((len(window) - 1) * INTERVAL_S)
    extra = [] if ice_now is None else [ice_now]
    return np.concatenate([relative[:-1], [slope_10, slope_30], extra])


def windows(series, ice=None):
    """Yield (features, current, targets) for every complete window."""
    offsets = [int(h / INTERVAL_S) for h in HORIZONS_S]
    out = []
    for i in range(HISTORY - 1, len(series) - max(offsets)):
        window = series[i - HISTORY + 1:i + 1]
        targets = np.array([series[i + k] for k in offsets])
        if np.isnan(window).any() or np.isnan(targets).any():
            continue
        out.append((features(window, None if ice is None else ice[i]), window[-1], targets, window))
    return out


def stack(observations, ids, data_dir=None, use_ice=False):
    rows = []
    for eid in ids:
        series = load_series(observations, eid)
        ice = ice_flags(len(series), ice_interval(data_dir, eid)) if use_ice else None
        rows += windows(series, ice)
    if not rows:
        raise SystemExit(f"No complete windows in {ids}")
    X = np.array([r[0] for r in rows])
    current = np.array([r[1] for r in rows])
    Y = np.array([r[2] for r in rows])
    hist = np.array([r[3] for r in rows])
    return X, current, Y, hist


def metrics(name, pred, Y):
    out = []
    for j, h in enumerate(HORIZONS_S):
        err = pred[:, j] - Y[:, j]
        out.append({"model": name, "horizon_s": h,
                    "mae_c": float(np.mean(np.abs(err))),
                    "rmse_c": float(np.sqrt(np.mean(err ** 2)))})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--train", nargs="+", default=DEFAULT_TRAIN)
    parser.add_argument("--test", nargs="+", default=DEFAULT_TEST)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/dht11")
    parser.add_argument("--ice-feature", action="store_true",
                        help="Add an ice-present flag from each run's *.note.json")
    parser.add_argument("--final", action="store_true",
                        help="Fit on --train only and save; no test evaluation")
    args = parser.parse_args(argv)
    if not args.final and set(args.train) & set(args.test):
        parser.error("An experiment cannot be in both train and test")

    observations = pd.read_csv(args.data_dir / "observations.csv")
    X, cur, Y, _ = stack(observations, args.train, args.data_dir, args.ice_feature)

    model = make_pipeline(StandardScaler(), Ridge(alpha=args.alpha))
    model.fit(X, Y - cur[:, None])
    feature_desc = ("last 30 s of S1 relative to current reading + 10 s and 30 s slopes"
                    + ("; ice-present flag from run notes" if args.ice_feature else "; no ice timing"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.final:
        with (args.output_dir / "ridge_dht11.pkl").open("wb") as handle:
            pickle.dump({"pipeline": model, "sensor": SENSOR, "horizons_s": HORIZONS_S,
                         "history": HISTORY, "interval_s": INTERVAL_S,
                         "ice_feature": args.ice_feature}, handle)
        audit = {"sensor": "S1 Seeed Studio Grove DHT11, Arduino Mega 2560 digital pin 2",
                 "features": feature_desc, "train": args.train, "train_windows": int(len(X)),
                 "alpha": args.alpha, "note": "Final fit on all listed runs; evaluate with held-out runs separately."}
        (args.output_dir / "training.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2))
        return

    Xt, cur_t, Yt, hist_t = stack(observations, args.test, args.data_dir, args.ice_feature)
    ridge_pred = model.predict(Xt) + cur_t[:, None]

    persistence = np.repeat(cur_t[:, None], len(HORIZONS_S), axis=1)
    # Linear trend: extend the 30 s slope, a second simple reference.
    slope = (hist_t[:, -1] - hist_t[:, 0]) / ((HISTORY - 1) * INTERVAL_S)
    trend = cur_t[:, None] + slope[:, None] * np.array(HORIZONS_S)[None, :]

    table = pd.DataFrame(metrics("ridge_dht11", ridge_pred, Yt)
                         + metrics("persistence", persistence, Yt)
                         + metrics("linear_trend_30s", trend, Yt))
    pivot = table.pivot(index="horizon_s", columns="model", values="mae_c")
    pivot["ridge_vs_persistence_%"] = 100 * (1 - pivot["ridge_dht11"] / pivot["persistence"])

    table.to_csv(args.output_dir / "metrics.csv", index=False)
    audit = {"sensor": "S1 Seeed Studio Grove DHT11, Arduino Mega 2560 digital pin 2",
             "features": feature_desc,
             "train": args.train, "test": args.test,
             "train_windows": int(len(X)), "test_windows": int(len(Xt)), "alpha": args.alpha,
             "note": "Pilot result on very little real data; one cycle per side."}
    (args.output_dir / "evaluation.json").write_text(json.dumps(audit, indent=2) + "\n")

    print(json.dumps(audit, indent=2))
    print("\nMAE / RMSE in °C on the test runs:")
    print(table.pivot(index="horizon_s", columns="model", values=["mae_c", "rmse_c"]).round(3).to_string())
    print("\nRidge MAE improvement over persistence (%):")
    print(pivot["ridge_vs_persistence_%"].round(1).to_string())


if __name__ == "__main__":
    main()
