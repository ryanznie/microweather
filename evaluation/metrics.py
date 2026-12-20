"""Metrics grouped by split, provenance, model and forecast horizon."""

import numpy as np
import pandas as pd


def comparison_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions.empty:
        raise ValueError("No predictions to evaluate")
    group_columns = ["split", "data_origin", "model", "horizon_s"]
    metrics = []
    for keys, rows in predictions.groupby(group_columns, sort=True):
        errors = rows["prediction_c"].to_numpy() - rows["actual_c"].to_numpy()
        record = dict(zip(group_columns, keys))
        record.update({
            "mae_c": float(np.abs(errors).mean()),
            "rmse_c": float(np.sqrt(np.mean(errors ** 2))),
            "predictions": len(rows),
            "experiments": rows["experiment_id"].nunique(),
            "mean_inference_ms": float(rows["inference_ms"].mean()),
        })
        metrics.append(record)
    frame = pd.DataFrame(metrics)
    baseline = frame[frame["model"] == "persistence"].set_index(["split", "data_origin", "horizon_s"])["mae_c"]
    improvements = []
    for row in frame.itertuples(index=False):
        base_mae = baseline.get((row.split, row.data_origin, row.horizon_s), np.nan)
        improvements.append(100 * (1 - row.mae_c / base_mae) if base_mae > 0 else np.nan)
    frame["mae_improvement_pct"] = improvements
    return frame
