from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    positive = y_true > 0
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "wape": float(np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()) if np.abs(y_true).sum() else float("nan"),
        "mape_positive": float(np.mean(np.abs((y_true[positive] - y_pred[positive]) / y_true[positive]))) if positive.any() else float("nan"),
        "count": int(len(y_true)),
    }
