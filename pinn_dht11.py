"""Physics-informed forecasts for the Seeed Studio Grove DHT11 (Arduino Mega 2560 digital pin 2).

Physics: Newton's law of cooling for the air at the sensor,

    dT/dt = -k (T - T_env)

where T_env is what the air is relaxing toward (the ice bag while it is in the
box, the room otherwise) and 1/k is the time constant. One sensor cannot see a
temperature field, so this lumped (0-D) law is the physics we can enforce.

Models, all scored like train_dht11.py (28 s history, forecasts 10/30/60 s,
train on one ice cycle and test on the other, both directions):

  physics_only    k fitted on training data; T_env from the current slope,
                  T_env = T + (dT/dt)/k; forecast follows the exponential.
  physics_nn      a small network reads the history and outputs T_env - T now;
                  the forecast is the exact solution with a learned global k.
  pinn            a network outputs the whole future curve T(tau), tau in 0..60 s,
                  with T(0) = current reading built in; loss = data at 10/30/60 s
                  + lambda * ODE residual (dT/dtau + k (T - T_env))^2 at random tau.
  nn_no_physics   the same network with lambda = 0 (control).

It also fits the ODE to each whole cycle (scipy least squares) to estimate the
box's time constant and the effective ice temperature.

    .venv/Scripts/python.exe pinn_dht11.py
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from train_dht11 import HISTORY, HORIZONS_S, INTERVAL_S, ice_flags, ice_interval, load_series, stack

ROOT = Path(__file__).resolve().parent
PILOT = ["BOX_ICE_PILOT_20261220_152801", "BOX_RECOVERY_20261220_153434"]
A2 = ["ICE_CYCLE_A2_20261220_164253"]
DIRECTIONS = {"pilot->A2": (PILOT, A2), "A2->pilot": (A2, PILOT)}
H = np.array(HORIZONS_S, dtype=float)
SEEDS = range(5)
SPAN = (HISTORY - 1) * INTERVAL_S  # 28 s


# ---------------------------------------------------------------- baselines

def slopes(hist):
    return (hist[:, -1] - hist[:, 0]) / SPAN


def physics_only(train, test):
    """Fit k on training windows; T_env = T + slope/k; exponential forecast."""
    X, cur, Y, hist = train
    s = slopes(hist)

    def predict(k, cur_, s_):
        return cur_[:, None] + (s_ / k)[:, None] * (1 - np.exp(-k * H))[None, :]

    ks = np.exp(np.linspace(np.log(1 / 3000), np.log(1 / 20), 400))
    errs = [np.mean(np.abs(predict(k, cur, s) - Y)) for k in ks]
    k = ks[int(np.argmin(errs))]
    _, cur_t, _, hist_t = test
    return predict(k, cur_t, slopes(hist_t)), {"k": float(k), "tau_s": float(1 / k)}


# ---------------------------------------------------------------- neural models

class Net(torch.nn.Module):
    def __init__(self, n_in, kind, hidden=32):
        super().__init__()
        self.kind = kind
        self.trunk = torch.nn.Sequential(torch.nn.Linear(n_in, hidden), torch.nn.Tanh(),
                                         torch.nn.Linear(hidden, hidden), torch.nn.Tanh())
        self.env = torch.nn.Linear(hidden, 1)          # T_env - T_now, in scaled °C
        self.log_k = torch.nn.Parameter(torch.tensor(np.log(1 / 300.0), dtype=torch.float32))
        if kind != "physics_nn":
            self.traj = torch.nn.Sequential(torch.nn.Linear(hidden + 1, hidden), torch.nn.Tanh(),
                                            torch.nn.Linear(hidden, 1))

    def forward(self, x, tau, scale):
        """Return T(tau) - T_now (°C) for each row of x at times tau (n, m), and T_env - T_now."""
        z = self.trunk(x)
        env = self.env(z) * scale                                   # (n, 1)
        k = torch.exp(self.log_k)
        if self.kind == "physics_nn":
            return env * (1 - torch.exp(-k * tau)), env, k
        n, m = tau.shape
        inp = torch.cat([z[:, None, :].expand(n, m, z.shape[1]), (tau / 60.0)[..., None]], dim=-1)
        out = self.traj(inp).squeeze(-1) * scale
        return (tau / 60.0) * out, env, k                           # T(0) = T_now exactly


def train_net(kind, lam, train, test, seed, epochs=2500, colloc=32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, cur, Y, _ = train
    Xt, cur_t, _, _ = test
    sc = StandardScaler().fit(X)
    x = torch.tensor(sc.transform(X), dtype=torch.float32)
    xt = torch.tensor(sc.transform(Xt), dtype=torch.float32)
    dy = torch.tensor(Y - cur[:, None], dtype=torch.float32)
    scale = float(np.abs(Y - cur[:, None]).std() + 1e-6)
    net = Net(X.shape[1], kind)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    tau_h = torch.tensor(H, dtype=torch.float32).expand(len(x), 3)
    for _ in range(epochs):
        opt.zero_grad()
        pred, env, k = net(x, tau_h, scale)
        loss = torch.mean(((pred - dy) / scale) ** 2)
        if kind == "pinn" and lam > 0:
            tau = (torch.rand(len(x), colloc) * 60.0).requires_grad_(True)
            T, env, k = net(x, tau, scale)
            dT = torch.autograd.grad(T.sum(), tau, create_graph=True)[0]
            resid = dT + k * (T - env)            # both relative to T_now, so T_now cancels
            loss = loss + lam * torch.mean((resid * 60.0 / scale) ** 2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p, _, k = net(xt, torch.tensor(H, dtype=torch.float32).expand(len(xt), 3), scale)
    return p.numpy() + cur_t[:, None], float(k)


# ---------------------------------------------------------------- whole-cycle ODE fit

def fit_cycle(observations, data_dir, ids):
    """Fit k, T_room, T_cold to a whole cycle with the recorded ice schedule (Euler at 2 s)."""
    segs = []
    for eid in ids:
        series = load_series(observations, eid)
        segs.append((series, ice_flags(len(series), ice_interval(data_dir, eid))))

    def simulate(params, series, ice):
        k, t_room, t_cold = params
        out = np.empty_like(series)
        out[0] = series[0]
        for i in range(1, len(series)):
            env = t_cold if ice[i - 1] else t_room
            out[i] = env + (out[i - 1] - env) * np.exp(-k * INTERVAL_S)
        return out

    def resid(params):
        return np.concatenate([simulate(params, s, i) - s for s, i in segs])

    fit = least_squares(resid, x0=[1 / 300, 24.0, 5.0], bounds=([1e-5, 15, -20], [0.2, 35, 30]))
    k, t_room, t_cold = fit.x
    return {"k": float(k), "tau_s": float(1 / k), "t_room_c": float(t_room), "t_env_ice_c": float(t_cold),
            "rmse_c": float(np.sqrt(np.mean(fit.fun ** 2)))}


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/pinn")
    parser.add_argument("--epochs", type=int, default=2500)
    args = parser.parse_args(argv)
    torch.set_num_threads(8)
    observations = pd.read_csv(args.data_dir / "observations.csv")
    t0 = time.time()
    rows, extra = [], {}

    def record(model, direction, preds, Yt):
        for p in preds:
            for j, h in enumerate(HORIZONS_S):
                rows.append({"model": model, "direction": direction, "horizon_s": h,
                             "mae_c": float(np.mean(np.abs(p[:, j] - Yt[:, j])))})

    for direction, (train_ids, test_ids) in DIRECTIONS.items():
        train = stack(observations, train_ids)
        test = stack(observations, test_ids)
        X, cur, Y, hist = train
        Xt, cur_t, Yt, hist_t = test
        record("persistence", direction, [np.repeat(cur_t[:, None], 3, 1)], Yt)
        record("linear_trend", direction, [cur_t[:, None] + slopes(hist_t)[:, None] * H[None, :]], Yt)
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, Y - cur[:, None])
        record("ridge", direction, [ridge.predict(Xt) + cur_t[:, None]], Yt)
        p, info = physics_only(train, test)
        record("physics_only", direction, [p], Yt)
        extra[f"physics_only {direction}"] = info
        for model, kind, lam in (("physics_nn", "physics_nn", 0.0), ("nn_no_physics", "pinn", 0.0),
                                 ("pinn (lambda=0.1)", "pinn", 0.1), ("pinn (lambda=1)", "pinn", 1.0)):
            preds, ks = [], []
            for seed in SEEDS:
                p, k = train_net(kind, lam, train, test, seed, epochs=args.epochs)
                preds.append(p)
                ks.append(k)
            record(model, direction, preds, Yt)
            if kind == "physics_nn" or lam > 0:
                extra[f"{model} {direction}"] = {"tau_s_mean": float(np.mean(1 / np.array(ks)))}
        print(f"{direction} done ({time.time() - t0:.0f} s)", flush=True)

    fits = {"pilot cycle": fit_cycle(observations, args.data_dir, PILOT),
            "A2 cycle": fit_cycle(observations, args.data_dir, A2)}

    table = pd.DataFrame(rows)
    summary = table.groupby(["model", "direction", "horizon_s"], sort=False).mae_c.agg(["mean", "std"]).reset_index()
    wide = summary.pivot_table(index="model", columns=["direction", "horizon_s"], values="mean", sort=False)
    wide[("both", "mean")] = wide.mean(axis=1)
    spread = summary.groupby("model", sort=False)["std"].max().fillna(0)
    wide[("seed", "max_std")] = spread
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "results.csv", index=False)
    (args.output_dir / "physics.json").write_text(json.dumps({"cycle_fits": fits, "models": extra}, indent=2))
    pd.set_option("display.width", 200)
    print("\nMAE in °C (lower is better); neural models averaged over 5 seeds\n")
    print(wide.round(3).to_string())
    print("\nWhole-cycle Newton's-law fits (effective values for the air at the sensor):")
    for name, f in fits.items():
        print(f"  {name}: time constant {f['tau_s']:.0f} s ({f['tau_s'] / 60:.1f} min), room {f['t_room_c']:.1f} °C, "
              f"effective ice-side temperature {f['t_env_ice_c']:.1f} °C, fit RMSE {f['rmse_c']:.2f} °C")
    print("\nLearned/fitted time constants per forecasting model:")
    for name, v in extra.items():
        print(f"  {name}: " + ", ".join(f"{k}={val:.1f}" for k, val in v.items()))


if __name__ == "__main__":
    main()
