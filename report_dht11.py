"""Build the stakeholder HTML report for the single-sensor DHT11 forecast.

Reads the recorded CSV (data/raw) and the ablation outputs (artifacts/ablation),
recomputes forecasts with the same features and cycle-level splits as
train_dht11.py, and writes one self-contained page:

    .venv/Scripts/python.exe report_dht11.py            # -> reports/dht11_forecast_report.html

Run ablation_dht11.py first so the model comparison and ablation sections are filled.
"""

import argparse
import base64
from datetime import date
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_dht11 import HISTORY, HORIZONS_S, INTERVAL_S, features, ice_interval, load_series

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "reports" / "dht11_report_template.html"
IMAGES = ROOT / "reports" / "img"  # resized hardware photos, embedded as data URIs
PILOT = ["BOX_ICE_PILOT_20261220_152801", "BOX_RECOVERY_20261220_153434"]
A2 = ["ICE_CYCLE_A2_20261220_164253"]
DIRECTIONS = {"pilot_to_a2": (PILOT, A2), "a2_to_pilot": (A2, PILOT)}
RUNS = [  # id, name, status, note
    (PILOT[0], "Pilot cooling", "used", "Ice added at about 120 s. Ice cycle 1, with the recovery run."),
    (PILOT[1], "Pilot recovery", "used", "Ice removed just before recording. Ice cycle 1."),
    (A2[0], "Cycle A2", "used", "Ice 3–5 cm from the sensor from 0 s to about 345 s. Ice cycle 2."),
    ("BOX_ICE_CYCLE_20261220_160411", "Bagged-sensor cycle", "not used",
     "Sensor sealed in a bag, so only a 0.6 °C response. Ice times unknown."),
    ("ICE_CYCLE_A_20261220_163526", "Cycle A", "excluded", "Ice placed beside the wrong sensor. Flat at 24.6 °C."),
    ("ROOM_PILOT_20261220_151511", "Room baseline", "not used", "28 s open-room check, 25.0–25.1 °C."),
]
MODEL_LABELS = {
    "persistence": "Persistence", "linear_trend_30s": "Straight-line trend", "ridge": "Ridge (our model)",
    "mlp_small (16)": "Neural network, small", "mlp_medium (64,64)": "Neural network, 64×64",
    "mlp_medium early-stop (blocked val)": "Neural network, early stop",
    "knn (k=10)": "Nearest neighbours", "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting", "lstm (32)": "LSTM",
}
ABLATION_LABELS = {
    "full (lags+slopes)": "Current model", "lags only": "Readings only", "slopes only": "Rates of change only",
    "full + absolute temp": "+ actual temperature", "full + ice flag": "+ ice-present flag",
    "10s history": "10 s of history", "60s history": "58 s of history",
    "predict absolute": "Predict temperature, not change",
    "ridge alpha=0.01": "Weak penalty", "ridge alpha=100": "Strong penalty",
}


def r(a, n=3):
    return np.round(np.asarray(a, dtype=float), n).tolist()


def windows(observations, eid):
    series = load_series(observations, eid)
    offsets = [int(h / INTERVAL_S) for h in HORIZONS_S]
    rows = []
    for i in range(HISTORY - 1, len(series) - max(offsets)):
        w = series[i - HISTORY + 1:i + 1]
        targets = [series[i + k] for k in offsets]
        if np.isnan(w).any() or np.isnan(targets).any():
            continue
        rows.append((i * INTERVAL_S, features(w), w[-1], targets, (w[-1] - w[0]) / ((HISTORY - 1) * INTERVAL_S)))
    t, X, cur, Y, slope = map(np.array, zip(*rows))
    return t, X, cur, Y, slope, series


def fit(observations, ids):
    parts = [windows(observations, eid) for eid in ids]
    X = np.vstack([p[1] for p in parts])
    cur = np.concatenate([p[2] for p in parts])
    Y = np.vstack([p[3] for p in parts])
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, Y - cur[:, None]), len(X)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--ablation-dir", type=Path, default=ROOT / "artifacts/ablation")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/dht11_forecast_report.html")
    args = parser.parse_args(argv)

    observations = pd.read_csv(args.data_dir / "observations.csv")
    data = {"horizons": list(HORIZONS_S), "runs": [], "tests": {}, "directions": {}}

    for eid, name, status, note in RUNS:
        try:
            series = load_series(observations, eid)
        except SystemExit:
            continue
        valid = series[~np.isnan(series)]
        try:
            add, rem = ice_interval(args.data_dir, eid)
        except SystemExit:
            add = rem = np.inf
        data["runs"].append({
            "id": eid, "name": name, "status": status, "note": note, "samples": int(len(valid)),
            "seconds": int((len(series) - 1) * INTERVAL_S), "start": round(float(valid[0]), 1),
            "min": round(float(valid.min()), 1), "end": round(float(valid[-1]), 1),
            "series": r(series, 2) if status == "used" else None,
            "ice_in": float(add) / 1000 if np.isfinite(add) else None,
            "ice_out": float(rem) / 1000 if np.isfinite(rem) else None,
        })

    for key, (train_ids, test_ids) in DIRECTIONS.items():
        model, n_train = fit(observations, train_ids)
        abs_err = {m: [] for m in ("ridge", "trend", "persistence")}
        for eid in test_ids:
            t, X, cur, Y, slope, _ = windows(observations, eid)
            h = np.array(HORIZONS_S, float)[None, :]
            pred = {"ridge": model.predict(X) + cur[:, None], "trend": cur[:, None] + slope[:, None] * h,
                    "persistence": np.repeat(cur[:, None], 3, axis=1)}
            data["tests"][eid] = {"t": r(t, 0), **{m: [r(p[:, j], 2) for j in range(3)] for m, p in pred.items()},
                                  "trained_on": [n for i, n, *_ in RUNS if i in train_ids]}
            for m in abs_err:
                abs_err[m].append(np.abs(pred[m] - Y))
        mae = {m: np.vstack(v).mean(axis=0) for m, v in abs_err.items()}
        data["directions"][key] = {"mae": {m: r(v) for m, v in mae.items()}, "train_windows": n_train,
                                   "test_windows": int(sum(len(x) for x in abs_err["ridge"]))}

    model, n_all = fit(observations, PILOT + A2)
    coef = model.named_steps["ridge"].coef_
    data["weights"] = {"lag_seconds": r(-np.arange(HISTORY - 1, 0, -1) * INTERVAL_S, 0),
                       "lags": [r(coef[j, :HISTORY - 1]) for j in range(3)],
                       "rates": [r(coef[j, HISTORY - 1:HISTORY + 1]) for j in range(3)], "windows": n_all}

    results, comparisons = args.ablation_dir / "results.csv", args.ablation_dir / "comparisons.csv"
    if results.exists():
        res = pd.read_csv(results)
        rows = res[res.study.isin(["model", "baseline"])]
        summary = rows.groupby("variant", sort=False).agg(mae=("mae_c", "mean"), spread=("mae_std_c", "max"))
        data["models"] = [{"key": k, "name": MODEL_LABELS.get(k, k), "mae": round(v.mae, 3),
                           "spread": round(v.spread, 3)} for k, v in summary.sort_values("mae").iterrows()]
    if comparisons.exists():
        comp = pd.read_csv(comparisons)
        comp = comp[comp.variant.isin(ABLATION_LABELS)].drop_duplicates(["variant", "direction"])
        out = []
        for variant, label in ABLATION_LABELS.items():
            row = {"name": label}
            for _, c in comp[comp.variant == variant].iterrows():
                lo, hi = (float(x) for x in c.vs_trend_ci.strip("[]").split(","))
                row["pilot_to_a2" if c.direction == "pilot->A2" else "a2_to_pilot"] = {
                    "d": round(c.vs_trend_c, 3), "lo": lo, "hi": hi, "verdict": c.vs_trend}
            out.append(row)
        data["ablation"] = out

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    data["built"] = {"date": date.today().isoformat(), "commit": commit}
    data["images"] = {p.stem: "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()
                      for p in sorted(IMAGES.glob("*.jpg"))}

    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"Wrote {args.output} ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
