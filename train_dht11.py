"""Single-sensor forecast for the Seeed Studio Grove DHT11 on Arduino digital pin 2 (S1).

Temperature-history-only ridge regression: the features are the last 30 seconds of
S1 readings relative to the current reading. Ice timing is not used, because the
add/remove times of some runs are unconfirmed. For each horizon (10, 30, 60 s) the
model predicts the change from the current reading.

Splits are whole cycles, so no ice cycle appears in both train and test. Default:
train on the pilot cooling + its recovery (one cycle), test on the later cycle.

    .venv/Scripts/python.exe train_dht11.py
    .venv/Scripts/python.exe train_dht11.py --train BOX_ICE_CYCLE_20261220_160411 --test BOX_ICE_PILOT_20261220_152801 BOX_RECOVERY_20261220_153434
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
HISTORY = 15  # samples = 30 s at 2 s
DEFAULT_TRAIN = ["BOX_ICE_PILOT_20261220_152801", "BOX_RECOVERY_20261220_153434"]
DEFAULT_TEST = ["BOX_ICE_CYCLE_20261220_160411"]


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


def features(window):
    current = window[-1]
    relative = window - current
    slope_10 = (window[-1] - window[-6]) / 10.0
    slope_30 = (window[-1] - window[0]) / ((len(window) - 1) * INTERVAL_S)
    return np.concatenate([relative[:-1], [slope_10, slope_30]])


def windows(series):
    """Yield (features, current, targets) for every complete window."""
    offsets = [int(h / INTERVAL_S) for h in HORIZONS_S]
    out = []
    for i in range(HISTORY - 1, len(series) - max(offsets)):
        window = series[i - HISTORY + 1:i + 1]
        targets = np.array([series[i + k] for k in offsets])
        if np.isnan(window).any() or np.isnan(targets).any():
            continue
        out.append((features(window), window[-1], targets, window))
    return out


def stack(observations, ids):
    rows = [w for eid in ids for w in windows(load_series(observations, eid))]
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
    args = parser.parse_args(argv)
    if set(args.train) & set(args.test):
        parser.error("An experiment cannot be in both train and test")

    observations = pd.read_csv(args.data_dir / "observations.csv")
    X, cur, Y, _ = stack(observations, args.train)
    Xt, cur_t, Yt, hist_t = stack(observations, args.test)

    model = make_pipeline(StandardScaler(), Ridge(alpha=args.alpha))
    model.fit(X, Y - cur[:, None])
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "ridge_dht11.pkl").open("wb") as handle:
        pickle.dump({"pipeline": model, "sensor": SENSOR, "horizons_s": HORIZONS_S,
                     "history": HISTORY, "interval_s": INTERVAL_S}, handle)
    table.to_csv(args.output_dir / "metrics.csv", index=False)
    audit = {"sensor": "S1 Seeed Studio Grove DHT11, Arduino Mega 2560 digital pin 2",
             "features": "last 30 s of S1 relative to current reading + 10 s and 30 s slopes; no ice timing",
             "train": args.train, "test": args.test,
             "train_windows": int(len(X)), "test_windows": int(len(Xt)), "alpha": args.alpha,
             "note": "Pilot result on very little real data; one cycle per side."}
    (args.output_dir / "training.json").write_text(json.dumps(audit, indent=2) + "\n")

    print(json.dumps(audit, indent=2))
    print("\nMAE / RMSE in °C on the test runs:")
    print(table.pivot(index="horizon_s", columns="model", values=["mae_c", "rmse_c"]).round(3).to_string())
    print("\nRidge MAE improvement over persistence (%):")
    print(pivot["ridge_vs_persistence_%"].round(1).to_string())


if __name__ == "__main__":
    main()
