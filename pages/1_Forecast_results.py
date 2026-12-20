"""Single-sensor forecast results for the Seeed Studio Grove DHT11 on Arduino digital pin 2.

Forecast-vs-actual and error-by-horizon are computed live from the recorded CSV
with the same code and cycle-level splits as train_dht11.py. The model
comparison and ablation charts read artifacts/ablation/*.csv written by
ablation_dht11.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st

from core.config import ROOT
from train_dht11 import HISTORY, HORIZONS_S, INTERVAL_S, features, ice_interval, load_series

st.set_page_config(page_title="MicroWeather · Forecast results", page_icon="🌡️", layout="wide")

PILOT = ["BOX_ICE_PILOT_20261220_152801", "BOX_RECOVERY_20261220_153434"]
A2 = ["ICE_CYCLE_A2_20261220_164253"]
TEST_RUNS = {  # test run -> (label, training runs); always the *other* ice cycle
    A2[0]: ("Cycle A2 (trained on pilot + recovery)", PILOT),
    PILOT[0]: ("Pilot cooling (trained on A2)", A2),
    PILOT[1]: ("Pilot recovery (trained on A2)", A2),
}
DIRECTIONS = {"Train pilot → test A2": (PILOT, A2), "Train A2 → test pilot": (A2, PILOT)}

# ---------------------------------------------------------------- palette (dataviz reference, slots 1-3)
DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
C = {
    "text": "#efefef" if DARK else "#191919",
    "muted": "#9c9c9c" if DARK else "#666666",
    "grid": "#383838" if DARK else "#e6e6e6",
    "ridge": "#338ced" if DARK else "#257de0",       # our model: slot 1 blue
    "trend": "#e76624" if DARK else "#f47230",       # linear trend: slot 2 orange
    "persistence": "#00a888" if DARK else "#00b894",  # persistence: slot 3 aqua
    "other": "#6b6b6b" if DARK else "#b3b3b3",       # every other model: recessive gray
}
NAMES = {"ridge": "Ridge (our model)", "trend": "Straight-line trend", "persistence": "Persistence (stays the same)"}
MODEL_LABELS = {
    "persistence": NAMES["persistence"], "linear_trend_30s": NAMES["trend"], "ridge": NAMES["ridge"],
    "mlp_small (16)": "Neural network, small (16)", "mlp_medium (64,64)": "Neural network, 64×64",
    "mlp_medium early-stop (blocked val)": "Neural network, 64×64, early stop",
    "knn (k=10)": "Nearest neighbours (k=10)", "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting", "lstm (32)": "LSTM (32)",
}
# Ablation variants; same-model duplicates (e.g. "30s history" = "ridge alpha=1" = current model) are left out.
ABLATION_LABELS = {
    "full (lags+slopes)": "Current model (28 s readings + rates)",
    "lags only": "Readings only", "slopes only": "Rates of change only",
    "full + absolute temp": "+ actual temperature", "full + ice flag": "+ ice-present flag",
    "10s history": "10 s history", "60s history": "58 s history",
    "predict absolute": "Predict temperature, not change",
    "ridge alpha=0.01": "Weak penalty (α = 0.01)", "ridge alpha=100": "Strong penalty (α = 100)",
}


def style(fig, height=380, **layout):
    base = dict(
        height=height, margin=dict(l=10, r=30, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C["text"], size=13), hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=C["text"])),
        hoverlabel=dict(font_size=13),
    )
    fig.update_layout(**{**base, **layout})
    axis = dict(gridcolor=C["grid"], zerolinecolor=C["grid"], linecolor=C["grid"], automargin=True,
                tickfont=dict(color=C["muted"]), title_standoff=12)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


# ---------------------------------------------------------------- data + live model

@st.cache_data(show_spinner=False)
def load_observations(path: str, mtime: float):
    return pd.read_csv(path)


def windows_with_time(observations, eid):
    series = load_series(observations, eid)
    offsets = [int(h / INTERVAL_S) for h in HORIZONS_S]
    rows = []
    for i in range(HISTORY - 1, len(series) - max(offsets)):
        window = series[i - HISTORY + 1:i + 1]
        targets = [series[i + k] for k in offsets]
        if np.isnan(window).any() or np.isnan(targets).any():
            continue
        slope = (window[-1] - window[0]) / ((HISTORY - 1) * INTERVAL_S)
        rows.append((i * INTERVAL_S, features(window), window[-1], targets, slope))
    t, X, cur, Y, slope = zip(*rows)
    return np.array(t), np.array(X), np.array(cur), np.array(Y), np.array(slope), series


@st.cache_data(show_spinner=False)
def predictions(path: str, mtime: float, train_ids: tuple, test_id: str):
    observations = load_observations(path, mtime)
    parts = [windows_with_time(observations, eid) for eid in train_ids]
    X = np.vstack([p[1] for p in parts])
    cur = np.concatenate([p[2] for p in parts])
    Y = np.vstack([p[3] for p in parts])
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, Y - cur[:, None])
    t, Xt, cur_t, Yt, slope, series = windows_with_time(observations, test_id)
    h = np.array(HORIZONS_S, dtype=float)[None, :]
    return {
        "t": t, "actual": Yt, "series": series,
        "ridge": model.predict(Xt) + cur_t[:, None],
        "trend": cur_t[:, None] + slope[:, None] * h,
        "persistence": np.repeat(cur_t[:, None], len(HORIZONS_S), axis=1),
    }


def direction_mae(path, mtime, train_ids, test_ids):
    errs = {k: [] for k in ("ridge", "trend", "persistence")}
    for eid in test_ids:
        p = predictions(path, mtime, tuple(train_ids), eid)
        for k in errs:
            errs[k].append(np.abs(p[k] - p["actual"]))
    return {k: np.vstack(v).mean(axis=0) for k, v in errs.items()}  # per horizon


# ---------------------------------------------------------------- page

st.title("Forecast results")
st.caption("Seeed Studio Grove DHT11 (blue box with holes, white four-pin plug) on Arduino Mega 2560 digital pin 2 · "
           "ridge regression on the last 28 s of readings · every score is on an ice cycle the model never saw.")

data_dir = Path(st.sidebar.text_input("Recorded data folder", str(ROOT / "data/raw"))).expanduser()
obs_path = data_dir / "observations.csv"
if not obs_path.exists():
    st.error(f"No observations.csv in {data_dir}. Record runs first or point the sidebar at the data folder.")
    st.stop()
mtime = obs_path.stat().st_mtime
try:
    direction = st.sidebar.radio("Test direction", list(DIRECTIONS), index=0)
    train_ids, test_ids = DIRECTIONS[direction]
    mae = direction_mae(str(obs_path), mtime, train_ids, test_ids)
except SystemExit as exc:  # load_series reports missing runs this way
    st.error(f"Required run missing: {exc}")
    st.stop()

# --- headline tiles
avg = {k: float(v.mean()) for k, v in mae.items()}
c1, c2, c3, c4 = st.columns(4)
c1.metric("Persistence error", f"{avg['persistence']:.2f} °C", help="Average over 10, 30 and 60 s horizons")
c2.metric("Straight-line trend error", f"{avg['trend']:.2f} °C")
c3.metric("Our model's error", f"{avg['ridge']:.2f} °C",
          delta=f"{avg['ridge'] - avg['trend']:+.3f} °C vs trend", delta_color="inverse")
c4.metric("Better than persistence", f"{avg['persistence'] / avg['ridge']:.1f}×")
st.caption(f"{direction}. Average error (MAE) over the 10, 30 and 60 s forecasts. Lower is better.")

# --- forecast vs actual
st.subheader("Forecast vs actual")
left, right = st.columns([3, 1])
with right:
    options = [eid for eid in TEST_RUNS if eid in test_ids]
    test_id = st.radio("Test run", options, format_func=lambda e: TEST_RUNS[e][0])
    horizon = st.radio("Forecast horizon", HORIZONS_S, index=1, format_func=lambda h: f"{h} s ahead", horizontal=True)
    shown = st.multiselect("Forecasts shown", list(NAMES), default=["ridge", "trend", "persistence"],
                           format_func=lambda k: NAMES[k])
p = predictions(str(obs_path), mtime, tuple(TEST_RUNS[test_id][1]), test_id)
j = HORIZONS_S.index(horizon)
target_t = p["t"] + horizon
fig = go.Figure()
series_t = np.arange(len(p["series"])) * INTERVAL_S
fig.add_trace(go.Scatter(x=series_t, y=p["series"], name="Actual temperature", mode="lines",
                         line=dict(color=C["text"], width=2),
                         hovertemplate="%{x:.0f} s<br>Actual %{y:.1f} °C<extra></extra>"))
for key in shown:
    fig.add_trace(go.Scatter(x=target_t, y=p[key][:, j], name=NAMES[key], mode="lines",
                             line=dict(color=C[key], width=2, dash="solid" if key == "ridge" else "dot"),
                             hovertemplate=f"%{{x:.0f}} s<br>{NAMES[key]} %{{y:.2f}} °C<extra></extra>"))
add_ms, remove_ms = ice_interval(data_dir, test_id)
for ms, label in ((add_ms, "ice in"), (remove_ms, "ice out (est.)")):
    if np.isfinite(ms):
        fig.add_vline(x=ms / 1000, line=dict(color=C["muted"], width=1, dash="dash"))
        fig.add_annotation(x=ms / 1000, y=1, yref="paper", text=label, showarrow=False,
                           xanchor="left", font=dict(color=C["muted"], size=12))
style(fig, height=420, hovermode="x unified",
      xaxis_title="Seconds since recording started", yaxis_title="Temperature (°C)")
with left:
    st.plotly_chart(fig, width="stretch", theme=None, key="forecast_vs_actual")
st.caption(f"Each forecast is drawn at the time it was forecasting: a point at 120 s is the {horizon} s forecast "
           f"made at {120 - horizon} s. Run error at this horizon: "
           + ", ".join(f"{NAMES[k]} {np.mean(np.abs(p[k][:, j] - p['actual'][:, j])):.2f} °C" for k in NAMES) + ".")

# --- error by horizon
st.subheader("Error by forecast horizon")
fig = go.Figure()
for key in ("persistence", "trend", "ridge"):
    fig.add_trace(go.Bar(x=[f"{h} s" for h in HORIZONS_S], y=mae[key], name=NAMES[key], marker_color=C[key],
                         hovertemplate=f"{NAMES[key]}<br>%{{x}} ahead: %{{y:.3f}} °C<extra></extra>"))
style(fig, height=360, barmode="group", bargap=0.3, bargroupgap=0.08, barcornerradius=4,
      yaxis_title="Average error (°C)", xaxis_title="Forecast horizon")
st.plotly_chart(fig, width="stretch", theme=None, key="error_by_horizon")
with st.expander("Table view"):
    st.dataframe(pd.DataFrame({NAMES[k]: mae[k] for k in ("persistence", "trend", "ridge")},
                              index=[f"{h} s" for h in HORIZONS_S]).round(3), width="stretch")

# --- ablation artifacts
abl_dir = ROOT / "artifacts/ablation"
results_path, comp_path = abl_dir / "results.csv", abl_dir / "comparisons.csv"
st.subheader("Model comparison")
if not results_path.exists():
    st.info("Run `.venv\\Scripts\\python.exe ablation_dht11.py` to generate the model comparison and ablation charts.")
    st.stop()

results = pd.read_csv(results_path)
model_rows = results[results.study.isin(["model", "baseline"])]
summary = (model_rows.groupby("variant", sort=False)
           .agg(mae=("mae_c", "mean"), spread=("mae_std_c", "max")).reset_index().sort_values("mae"))
summary["label"] = summary.variant.map(lambda v: MODEL_LABELS.get(v, v))
summary["color"] = summary.variant.map({"persistence": C["persistence"], "linear_trend_30s": C["trend"],
                                        "ridge": C["ridge"]}).fillna(C["other"])
fig = go.Figure(go.Bar(
    x=summary.mae, y=summary.label, orientation="h", marker_color=summary.color,
    error_x=dict(type="data", array=summary.spread, color=C["muted"], thickness=1, width=4),
    customdata=summary.spread,
    hovertemplate="%{y}<br>Average error %{x:.3f} °C<br>Spread across seeds ±%{customdata:.3f}<extra></extra>",
))
# Value labels sit past the end of each whisker so they never collide with it.
fig.add_trace(go.Scatter(x=summary.mae + summary.spread, y=summary.label, mode="text",
                         text=summary.mae.map(lambda v: f"  {v:.2f}"), textposition="middle right",
                         textfont=dict(color=C["text"]), hoverinfo="skip"))
style(fig, height=430, showlegend=False, bargap=0.35, barcornerradius=4,
      xaxis_title="Average error over both directions and all horizons (°C, lower is better)",
      yaxis=dict(autorange="reversed"))
st.plotly_chart(fig, width="stretch", theme=None, key="model_comparison")
st.caption("Blue: our model. Orange and aqua: simple baselines. Gray: other models (neural networks, LSTM, trees, "
           "nearest neighbours). Whiskers show the largest spread across 5 random seeds.")
with st.expander("Table view"):
    st.dataframe(summary[["label", "mae", "spread"]].rename(
        columns={"label": "Model", "mae": "Average error (°C)", "spread": "Seed spread (°C)"}).round(3),
        width="stretch", hide_index=True)

# --- ablation forest plot
st.subheader("Ablation: difference from the straight-line trend")
if not comp_path.exists():
    st.info("comparisons.csv not found; rerun ablation_dht11.py.")
    st.stop()
comp = pd.read_csv(comp_path)
comp = comp[comp.variant.isin(ABLATION_LABELS)].drop_duplicates(["variant", "direction"])
comp["variant"] = comp.variant.map(ABLATION_LABELS)
ci = comp.vs_trend_ci.str.strip("[]").str.split(",", expand=True).astype(float)
comp = comp.assign(lo=ci[0], hi=ci[1])
order = [v for v in ABLATION_LABELS.values() if v in set(comp.variant)]
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                    subplot_titles=["Train pilot → test A2", "Train A2 → test pilot"])
for col, dname in enumerate(["pilot->A2", "A2->pilot"], start=1):
    d = comp[comp.direction == dname].set_index("variant").loc[order].reset_index()
    sig = d.vs_trend != "tie"
    fig.add_vline(x=0, line=dict(color=C["muted"], width=1), row=1, col=col)
    fig.add_trace(go.Scatter(
        x=d.vs_trend_c, y=d.variant, mode="markers", showlegend=False,
        marker=dict(size=10, color=np.where(sig, C["text"], "rgba(0,0,0,0)"),
                    line=dict(color=C["text"], width=2)),
        error_x=dict(type="data", symmetric=False, array=d.hi - d.vs_trend_c, arrayminus=d.vs_trend_c - d.lo,
                     color=C["muted"], thickness=1.5, width=0),
        customdata=np.stack([d.lo, d.hi, d.vs_trend], axis=1),
        hovertemplate="%{y}<br>%{x:+.3f} °C vs trend<br>95 % CI [%{customdata[0]:+.3f}, %{customdata[1]:+.3f}]"
                      "<br>%{customdata[2]}<extra></extra>",
    ), row=1, col=col)
    fig.update_xaxes(title_text="Error difference vs trend (°C)", row=1, col=col)
style(fig, height=420, showlegend=False, yaxis=dict(autorange="reversed"))
fig.update_annotations(font=dict(color=C["text"], size=14))
st.plotly_chart(fig, width="stretch", theme=None, key="ablation_forest")
st.caption("Left of the line = better than the straight-line trend; right = worse. Filled dot: the 95 % confidence "
           "interval excludes zero (a real difference). Hollow dot: a tie. Ridge with the actual temperature and "
           "with 58 s of history lean better but are ties; the ice flag is worse.")
with st.expander("Table view"):
    st.dataframe(comp[["study", "variant", "direction", "vs_trend_c", "vs_trend_ci", "vs_trend"]].rename(columns={
        "vs_trend_c": "Δ vs trend (°C)", "vs_trend_ci": "95 % CI", "vs_trend": "Verdict"}).round(3),
        width="stretch", hide_index=True)
