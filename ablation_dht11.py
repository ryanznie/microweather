"""Ablation study and model comparison for the single-sensor DHT11 forecast.

Sensor: S1, Seeed Studio Grove DHT11 on Arduino Mega 2560 digital pin 2.
Task: forecast the temperature 10, 30 and 60 s ahead from recent readings.

Every variant is scored on exactly the same test timestamps (those with 60 s of
history and 60 s of future available), in both cycle-level directions:
    pilot + recovery -> A2      and      A2 -> pilot + recovery
Models with random initialisation are repeated over several seeds. Neural
models stop early on a time-blocked validation slice (the last 20 % of each
training run, separated by a 60 s gap so no window overlaps it).

Every variant is compared with the linear-trend and persistence baselines on a
per-window basis; 95 % confidence intervals come from a moving-block bootstrap
(60 s blocks within each test run), so overlapping windows are not treated as
independent.

    .venv/Scripts/python.exe ablation_dht11.py            # everything
    .venv/Scripts/python.exe ablation_dht11.py --no-torch # skip the LSTM
"""

import argparse
import copy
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
BLOCK = 30          # bootstrap block length in windows (60 s)
BOOTSTRAPS = 2000
VAL_FRACTION, VAL_GAP = 0.2, 30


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
    """Return X, current, Y (absolute future temps), LSTM sequences, run labels."""
    h = HISTORY[history]
    X, cur, Y, seq, label = [], [], [], [], []
    for eid in ids:
        series, ice = runs[eid]
        for i in indices(series):
            w = series[i - h + 1:i + 1]
            c = w[-1]
            f = []
            if "lags" in parts:
                f += list((w - c)[:-1])
            if "slopes" in parts:
                f += [(c - w[0]) / ((h - 1) * INTERVAL_S)]
                if h > 6:  # with 6 samples the 10 s slope equals the full-window slope
                    f += [(c - w[-6]) / 10.0]
            if "abs" in parts:
                f += [c]
            if "ice" in parts:
                f += [ice[i]]
            X.append(f)
            cur.append(c)
            Y.append([series[i + k] for k in OFFSETS])
            seq.append(w - c)
            label.append(eid)
    return np.array(X), np.array(cur), np.array(Y), np.array(seq), np.array(label)


def blocked_split(labels):
    """Last VAL_FRACTION of each run is validation; drop VAL_GAP windows before it."""
    fit, val = np.zeros(len(labels), bool), np.zeros(len(labels), bool)
    for eid in dict.fromkeys(labels):
        idx = np.flatnonzero(labels == eid)
        cut = int(len(idx) * (1 - VAL_FRACTION))
        val[idx[cut:]] = True
        fit[idx[:max(0, cut - VAL_GAP)]] = True
    return fit, val


# ---------------------------------------------------------------- models

def sk(estimator, scale_y=False):
    def fit_predict(X, Yt, Xt, seed, **_):
        est = estimator(seed)
        model = make_pipeline(StandardScaler(), est)
        if scale_y:
            mu, sd = Yt.mean(0), Yt.std(0) + 1e-9
            model.fit(X, (Yt - mu) / sd)
            return model.predict(Xt) * sd + mu
        model.fit(X, Yt)
        return model.predict(Xt)
    return fit_predict


def mlp_early_stop(hidden=(64, 64), max_epochs=2000, patience=150):
    """MLP trained epoch by epoch; keeps the epoch with the best blocked-validation loss."""
    def fit_predict(X, Yt, Xt, seed, labels=None, **_):
        fit, val = blocked_split(labels)
        scaler = StandardScaler().fit(X[fit])
        mu, sd = Yt[fit].mean(0), Yt[fit].std(0) + 1e-9
        xf, xv = scaler.transform(X[fit]), scaler.transform(X[val])
        yf, yv = (Yt[fit] - mu) / sd, (Yt[val] - mu) / sd
        net = MLPRegressor(hidden_layer_sizes=hidden, alpha=1e-3, random_state=seed)
        best, best_loss, since = None, np.inf, 0
        for _ in range(max_epochs):
            net.partial_fit(xf, yf)
            loss = np.mean((net.predict(xv) - yv) ** 2)
            if loss < best_loss - 1e-6:
                best, best_loss, since = copy.deepcopy(net), loss, 0
            elif (since := since + 1) >= patience:
                break
        return best.predict(scaler.transform(Xt)) * sd + mu
    return fit_predict


def lstm(hidden=32, max_epochs=3000, patience=300, check_every=10):
    """Full-batch LSTM on the relative history; early-stopped on blocked validation."""
    def fit_predict(_, Yt, __, seed, seq=None, seq_t=None, labels=None):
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

        fit, val = blocked_split(labels)
        sx = seq[fit].std() + 1e-9
        mu, sd = Yt[fit].mean(0), Yt[fit].std(0) + 1e-9
        tensor = lambda a: torch.tensor(a, dtype=torch.float32)
        x, xv = tensor(seq[fit][..., None] / sx), tensor(seq[val][..., None] / sx)
        y, yv = tensor((Yt[fit] - mu) / sd), tensor((Yt[val] - mu) / sd)
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        best, best_loss, since = copy.deepcopy(net.state_dict()), np.inf, 0
        for epoch in range(max_epochs):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(x), y).backward()
            opt.step()
            if epoch % check_every == 0:
                with torch.no_grad():
                    loss = torch.nn.functional.mse_loss(net(xv), yv).item()
                if loss < best_loss - 1e-6:
                    best, best_loss, since = copy.deepcopy(net.state_dict()), loss, 0
                elif (since := since + check_every) >= patience:
                    break
        net.load_state_dict(best)
        with torch.no_grad():
            pred = net(tensor(seq_t[..., None] / sx)).numpy()
        return pred * sd + mu
    return fit_predict


MODELS = {
    "ridge": (sk(lambda s: Ridge(alpha=1.0)), False),
    "mlp_small (16)": (sk(lambda s: MLPRegressor(hidden_layer_sizes=(16,), alpha=1e-3, max_iter=3000, random_state=s), True), True),
    "mlp_medium (64,64)": (sk(lambda s: MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=3000, random_state=s), True), True),
    "mlp_medium early-stop (blocked val)": (mlp_early_stop(), True),
    "knn (k=10)": (sk(lambda s: KNeighborsRegressor(n_neighbors=10, weights="distance")), False),
    "random_forest": (sk(lambda s: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=s, n_jobs=-1)), True),
    "gradient_boosting": (sk(lambda s: MultiOutputRegressor(HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, min_samples_leaf=10, random_state=s))), True),
}


# ---------------------------------------------------------------- study

def mae(pred, Y):
    return np.mean(np.abs(pred - Y), axis=0)


ERRORS = {}  # (variant, direction) -> per-window abs error averaged over horizons and seeds
LABELS = {}  # direction -> test run label per window


def record(rows, study, name, direction, scores, window_err, n):
    ERRORS[(study, name, direction)] = window_err
    for j, h in enumerate(HORIZONS_S):
        rows.append({"study": study, "variant": name, "direction": direction, "horizon_s": h,
                     "mae_c": scores[:, j].mean(), "mae_std_c": scores[:, j].std(),
                     "seeds": len(scores), "test_windows": n})


def run_variant(runs, rows, study, name, model, stochastic, build_kw):
    build_args = {k: v for k, v in build_kw.items() if k != "target"}
    for direction, (train_ids, test_ids) in DIRECTIONS.items():
        X, cur, Y, seq, labels = build(runs, train_ids, **build_args)
        Xt, cur_t, Yt, seq_t, _ = build(runs, test_ids, **build_args)
        delta = build_kw.get("target", "delta") == "delta"
        y_train = Y - cur[:, None] if delta else Y
        scores, window_err = [], []
        for seed in (SEEDS if stochastic else [0]):
            p = model(X, y_train, Xt, seed, seq=seq, seq_t=seq_t, labels=labels)
            p = p + cur_t[:, None] if delta else p
            scores.append(mae(p, Yt))
            window_err.append(np.abs(p - Yt).mean(axis=1))
        record(rows, study, name, direction, np.array(scores), np.mean(window_err, axis=0), len(Yt))


def baselines(runs, rows):
    for direction, (_, test_ids) in DIRECTIONS.items():
        _, cur_t, Yt, seq_t, labels = build(runs, test_ids, history="30s")
        LABELS[direction] = labels
        slope = -seq_t[:, 0] / ((HISTORY["30s"] - 1) * INTERVAL_S)
        h = np.array(HORIZONS_S)[None, :]
        preds = {"persistence": np.repeat(cur_t[:, None], 3, 1),
                 "linear_trend_30s": cur_t[:, None] + slope[:, None] * h}
        for name, p in preds.items():
            record(rows, "baseline", name, direction, mae(p, Yt)[None, :],
                   np.abs(p - Yt).mean(axis=1), len(Yt))


def block_bootstrap_ci(diff, labels, rng):
    """95 % CI of mean(diff) resampling 60 s blocks within each test run."""
    segments = [diff[labels == eid] for eid in dict.fromkeys(labels)]
    means = np.empty(BOOTSTRAPS)
    for b in range(BOOTSTRAPS):
        parts = []
        for seg in segments:
            n, L = len(seg), min(BLOCK, len(seg))
            starts = rng.integers(0, n - L + 1, size=int(np.ceil(n / L)))
            parts.append(np.concatenate([seg[s:s + L] for s in starts])[:n])
        means[b] = np.concatenate(parts).mean()
    return np.percentile(means, [2.5, 97.5])


def comparisons():
    rng = np.random.default_rng(0)
    rows = []
    for (study, name, direction), err in ERRORS.items():
        if study == "baseline":
            continue
        row = {"study": study, "variant": name, "direction": direction}
        for ref in ("linear_trend_30s", "persistence"):
            diff = err - ERRORS[("baseline", ref, direction)]
            lo, hi = block_bootstrap_ci(diff, LABELS[direction], rng)
            verdict = "better" if hi < 0 else "worse" if lo > 0 else "tie"
            key = "trend" if ref.startswith("linear") else "persistence"
            row[f"vs_{key}_c"] = diff.mean()
            row[f"vs_{key}_ci"] = f"[{lo:+.3f}, {hi:+.3f}]"
            row[f"vs_{key}"] = verdict
        rows.append(row)
    return pd.DataFrame(rows)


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

    comp = comparisons()
    comp.to_csv(args.output_dir / "comparisons.csv", index=False)
    comp_text = comp.round(3).to_string(index=False)
    with (args.output_dir / "summary.txt").open("a", encoding="utf-8") as handle:
        handle.write("\nDifference in MAE vs baselines (negative = model better), 95 % block-bootstrap CI\n")
        handle.write(comp_text + "\n")
    print("\nDifference in MAE vs baselines, averaged over horizons (negative = model better),")
    print("95 % moving-block bootstrap CI; verdict 'tie' when the CI includes zero:\n")
    print(comp_text)


if __name__ == "__main__":
    main()
