from __future__ import annotations

import numpy as np
import pandas as pd


def historical_mean_baseline(frame: pd.DataFrame, target: str) -> np.ndarray:
    return frame[f"historical_mean_{target}"].to_numpy(dtype=float)


def persistence_baseline(frame: pd.DataFrame, target: str) -> np.ndarray:
    return frame[f"lag1_{target}"].to_numpy(dtype=float)


def trend_baseline(frame: pd.DataFrame, target: str) -> np.ndarray:
    lag1 = frame[f"lag1_{target}"].to_numpy(dtype=float)
    lag2 = frame[f"lag2_{target}"].to_numpy(dtype=float)
    return lag1 + np.nan_to_num(lag1 - lag2, nan=0.0)
