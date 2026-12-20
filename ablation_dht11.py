"""Ablation study and model comparison for the single-sensor DHT11 forecast.

Sensor: S1, Seeed Studio Grove DHT11 on Arduino Mega 2560 digital pin 2.
Task: forecast the temperature 10, 30 and 60 s ahead from recent readings.

Every variant is scored on exactly the same test timestamps (those with 60 s of
history and 60 s of future available), in both cycle-level directions:
    pilot + recovery -> A2      and      A2 -> pilot + recovery
Models with random initialisation are repeated over several seeds.

    .venv/Scripts/python.exe ablation_dht11.py            # everything
    .venv/Scripts/python.exe ablation_dht11.py --no-torch # skip the LSTM
"""

import argparse
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_dht11 import HORIZONS_S, INTERVAL_S, ice_flags, ice_interval, load_series

ROOT = Path(__file__).resolve().parent
PILOT = ["BOX_ICE_PILOT_20261220_152801", "BOX_RECOVERY_20261220_153434"]
A2 = ["ICE_CYCLE_A2_20261220_164253"]
DIRECTIONS = {"pilot->A2": (PILOT, A2), "A2->pilot": (A2, PILOT)}
OFFSETS = [int(h / INTERVAL_S) for h in HORIZONS_S]
H_MAX = 30  # 60 s of history: defines the shared set of scored timestamps
HISTORY = {"10s": 6, "30s": 15, "60s": 30}  # samples; spans are 10 s, 28 s, 58 s
SEEDS = range(5)


# ---------------------------------------------------------------- data

def load_runs(data_dir, ids):
    observations = pd.read_csv(data_dir / "observations.csv")
    runs = {}
    for eid in ids:
        series = load_series(observations, eid)
        runs[eid] = (series, ice_flags(len(series), ice_interval(data_dir, eid)))
    return runs


def indices(series):
    out = []
    for i in range(H_MAX - 1, len(series) - max(OFFSETS)):
        if not np.isnan(series[i - H_MAX + 1:i + max(OFFSETS) + 1]).any():
            out.append(i)
    return out


def build(runs, ids, history="30s", parts=("lags", "slopes"), target="delta"):
    """Return X, current, Y (absolute future temps), sequences for the LSTM."""
    h = HISTORY[history]
    X, cur, Y, seq = [], [], [], []
    for eid in ids:
        series, ice = runs[eid]
        for i in indices(series):
            w = series[i - h + 1:i + 1]
            c = w[-1]
            f = []
            if "lags" in parts:
                f += list((w - c)[:-1])
            if "slopes" in parts:
                f += [(c - w[-6]) / 10.0, (c - w[0]) / ((h - 1) * INTERVAL_S)]
            if "abs" in parts:
                f += [c]
            if "ice" in parts:
                f += [ice[i]]
            X.append(f)
            cur.append(c)
            Y.append([series[i + k] for k in OFFSETS])
            seq.append(w - c)
    return np.array(X), np.array(cur), np.array(Y), np.array(seq)


# ---------------------------------------------------------------- models

def sk(estimator, scale_y=False):
    def fit_predict(X, Yt, Xt, seed):
        est = estimator(seed)
        model = make_pipeline(StandardScaler(), est)
        if scale_y:
            mu, sd = Yt.mean(0), Yt.std(0) + 1e-9
            model.fit(X, (Yt - mu) / sd)
            return model.predict(Xt) * sd + mu
        model.fit(X, Yt)
        return model.predict(Xt)
    return fit_predict


def lstm(hidden=32, epochs=400):
    def fit_predict(_, Yt, __, seed, seq=None, seq_t=None):
        import torch
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(4)

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = torch.nn.LSTM(1, hidden, batch_first=True)
                self.head = torch.nn.Linear(hidden, len(OFFSETS))

            def forward(self, x):
                out, _ = self.rnn(x)
                return self.head(out[:, -1])

        sx = seq.std() + 1e-9
        mu, sd = Yt.mean(0), Yt.std(0) + 1e-9
        x = torch.tensor(seq[..., None] / sx, dtype=torch.float32)
        y = torch.tensor((Yt - mu) / sd, dtype=torch.float32)
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(x), y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = net(torch.tensor(seq_t[..., None] / sx, dtype=torch.float32)).numpy()
        return pred * sd + mu
    fit_predict.needs_seq = True
    return fit_predict


MODELS = {
    "ridge": (sk(lambda s: Ridge(alpha=1.0)), False),
    "mlp_small (16)": (sk(lambda s: MLPRegressor(hidden_layer_sizes=(16,), alpha=1e-3, max_iter=3000, random_state=s), True), True),
    "mlp_medium (64,64)": (sk(lambda s: MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=3000, random_state=s), True), True),
    "mlp_medium early-stop": (sk(lambda s: MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=3000, early_stopping=True,
                                                          validation_fraction=0.2, random_state=s), True), True),
    "knn (k=10)": (sk(lambda s: KNeighborsRegressor(n_neighbors=10, weights="distance")), False),
    "random_forest": (sk(lambda s: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=s, n_jobs=-1)), True),
    "gradient_boosting": (sk(lambda s: MultiOutputRegressor(HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, min_samples_leaf=10, random_state=s))), True),
}


# ---------------------------------------------------------------- study

def mae(pred, Y):
    return np.mean(np.abs(pred - Y), axis=0)


def run_variant(runs, rows, study, name, model, stochastic, build_kw):
    for direction, (train_ids, test_ids) in DIRECTIONS.items():
        X, cur, Y, seq = build(runs, train_ids, **{k: v for k, v in build_kw.items() if k != "target"})
        Xt, cur_t, Yt, seq_t = build(runs, test_ids, **{k: v for k, v in build_kw.items() if k != "target"})
        delta = build_kw.get("target", "delta") == "delta"
        y_train = Y - cur[:, None] if delta else Y
        scores = []
        for seed in (SEEDS if stochastic else [0]):
            if getattr(model, "needs_seq", False):
                p = model(X, y_train, Xt, seed, seq=seq, seq_t=seq_t)
            else:
                p = model(X, y_train, Xt, seed)
            scores.append(mae(p + cur_t[:, None] if delta else p, Yt))
        scores = np.array(scores)
        for j, h in enumerate(HORIZONS_S):
            rows.append({"study": study, "variant": name, "direction": direction, "horizon_s": h,
                         "mae_c": scores[:, j].mean(), "mae_std_c": scores[:, j].std(),
                         "seeds": len(scores), "test_windows": len(Yt)})


def baselines(runs, rows):
    for direction, (_, test_ids) in DIRECTIONS.items():
        _, cur_t, Yt, seq_t = build(runs, test_ids, history="30s")
        slope = -seq_t[:, 0] / ((HISTORY["30s"] - 1) * INTERVAL_S)
        h = np.array(HORIZONS_S)[None, :]
        preds = {"persistence": np.repeat(cur_t[:, None], 3, 1),
                 "linear_trend_30s": cur_t[:, None] + slope[:, None] * h}
        for name, p in preds.items():
            for j, hz in enumerate(HORIZONS_S):
                rows.append({"study": "baseline", "variant": name, "direction": direction, "horizon_s": hz,
                             "mae_c": mae(p, Yt)[j], "mae_std_c": 0.0, "seeds": 1, "test_windows": len(Yt)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/ablation")
    parser.add_argument("--no-torch", action="store_true")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    runs = load_runs(args.data_dir, PILOT + A2)
    rows = []
    t0 = time.time()
    baselines(runs, rows)

    ridge = MODELS["ridge"][0]
    # 1. Feature ablation (ridge, 30 s history)
    for name, parts in {"full (lags+slopes)": ("lags", "slopes"), "lags only": ("lags",),
                        "slopes only": ("slopes",), "full + absolute temp": ("lags", "slopes", "abs"),
                        "full + ice flag": ("lags", "slopes", "ice")}.items():
        run_variant(runs, rows, "features", name, ridge, False, {"parts": parts})
    # 2. History length (ridge, full features)
    for hist in HISTORY:
        run_variant(runs, rows, "history", f"{hist} history", ridge, False, {"history": hist})
    # 3. Target: predict the change vs the absolute temperature
    run_variant(runs, rows, "target", "predict change", ridge, False, {"parts": ("lags", "slopes", "abs")})
    run_variant(runs, rows, "target", "predict absolute", ridge, False,
                {"parts": ("lags", "slopes", "abs"), "target": "absolute"})
    # 4. Regularisation strength
    for alpha in (0.01, 1.0, 100.0):
        run_variant(runs, rows, "regularisation", f"ridge alpha={alpha:g}",
                    sk(lambda s, a=alpha: Ridge(alpha=a)), False, {})
    # 5. Model family (full features, 30 s history)
    for name, (model, stochastic) in MODELS.items():
        run_variant(runs, rows, "model", name, model, stochastic, {})
    if not args.no_torch:
        try:
            import torch  # noqa: F401
            run_variant(runs, rows, "model", "lstm (32)", lstm(), True, {})
        except ImportError:
            print("PyTorch not installed; skipping LSTM (use --no-torch to silence)")

    table = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "results.csv", index=False)

    wide = table.pivot_table(index=["study", "variant"], columns=["direction", "horizon_s"],
                             values="mae_c", sort=False)
    wide[("both", "mean")] = wide.mean(axis=1)
    std = table.pivot_table(index=["study", "variant"], values="mae_std_c", aggfunc="max", sort=False)
    wide[("seed", "max_std")] = std["mae_std_c"]
    pd.set_option("display.width", 200)
    text = wide.round(3).to_string()
    (args.output_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(f"MAE in °C (lower is better); test windows per direction: "
          f"{table.groupby('direction').test_windows.first().to_dict()}; {time.time() - t0:.0f} s\n")
    print(text)


if __name__ == "__main__":
    main()
