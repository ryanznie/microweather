"""Read legacy tables without modifying their files or inventing missing raw data."""

import numpy as np
import pandas as pd


def normalize_observations(frame):
    result = frame.copy()
    if "raw_value" not in result:
        result["raw_value"] = np.nan
    return result


def normalize_interventions(frame):
    if frame is None:
        return None
    result = frame.copy()
    old, new = "source_temp_c", "initial_source_temp_c"
    if old in result and new not in result:
        return result.rename(columns={old: new})
    if old in result and new in result:
        left = pd.to_numeric(result[old], errors="coerce")
        right = pd.to_numeric(result[new], errors="coerce")
        if (left.notna() & right.notna() & ~np.isclose(left, right, equal_nan=True)).any():
            raise ValueError("Conflicting legacy and current source temperature columns")
        result[new] = right.combine_first(left)
        result = result.drop(columns=[old])
    return result
