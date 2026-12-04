from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


MODEL_NAMES = ("Median3", "DampedTrend", "ETS")
BENCHMARK_NAMES = ("Persistence",)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    if not len(actual):
        return {
            "count": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "wape_fraction": None,
            "mape_positive_fraction": None,
            "mape_positive_count": 0,
        }
    errors = actual - predicted
    absolute_errors = np.abs(errors)
    denominator = np.abs(actual).sum()
    positive = actual > 0
    actual_variance = ((actual - actual.mean()) ** 2).sum()
    return {
        "count": int(len(actual)),
        "mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "r2": (
            float(1 - errors.dot(errors) / actual_variance)
            if len(actual) > 1 and actual_variance > 0
            else None
        ),
        "wape_fraction": float(absolute_errors.sum() / denominator) if denominator > 0 else None,
        "mape_positive_fraction": (
            float(np.mean(absolute_errors[positive] / actual[positive]))
            if positive.any()
            else None
        ),
        "mape_positive_count": int(positive.sum()),
    }


def _valid_history(group: pd.DataFrame, target: str) -> pd.DataFrame:
    history = group.loc[group[target].notna()]
    if target == "yield":
        history = history.loc[history[["area", "production", "yield"]].gt(0).all(axis=1)]
    return history.sort_values("year")


def _predict(history: pd.DataFrame, target: str, method: str, forecast_year: int) -> float:
    values = history[target].to_numpy(dtype=float)
    if method == "Median3":
        return float(np.median(values[-3:]))
    if method == "DampedTrend":
        recent = history.tail(5)
        recent_values = recent[target].to_numpy(dtype=float)
        recent_years = recent["year"].to_numpy(dtype=float)
        if len(recent_values) < 2:
            return float("nan")
        slope = float(np.polyfit(recent_years, recent_values, 1)[0])
        steps = max(1, forecast_year - int(recent["year"].iloc[-1]))
        damped_change = sum(slope * (0.8 ** step) for step in range(steps))
        return float(recent_values[-1] + damped_change)
    if method == "ETS":
        recent = values[-5:]
        if len(recent) < 2:
            return float("nan")
        alpha, beta, phi = 0.3, 0.1, 0.8
        level, trend = float(recent[0]), float(recent[1] - recent[0])
        for value in recent[1:]:
            old_level = level
            level = alpha * float(value) + (1 - alpha) * (level + phi * trend)
            trend = beta * (level - old_level) + (1 - beta) * phi * trend
        steps = max(1, forecast_year - int(history["year"].iloc[-1]))
        return float(level + sum((phi ** step) * trend for step in range(1, steps + 1)))
    raise ValueError(f"Unknown forecast method: {method}")


def rolling_origin_backtest(
    frame: pd.DataFrame,
    target: str,
    group_columns: Sequence[str],
    *,
    evaluation_years: Sequence[int] = tuple(range(2018, 2024)),
    minimum_history_years: int = 8,
) -> dict[str, Any]:
    """Evaluate one-step forecasts using only observations strictly before each year."""
    records: list[dict[str, Any]] = []
    for group_values, group in frame.groupby(list(group_columns), sort=False, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        group = group.sort_values("year")
        years = group["year"].to_numpy(dtype=int)
        values = group[target].to_numpy(dtype=float)
        valid = np.isfinite(values)
        if target == "yield":
            valid &= group[["area", "production", "yield"]].gt(0).all(axis=1).to_numpy()
        for year in evaluation_years:
            target_positions = np.flatnonzero(years == year)
            if len(target_positions) != 1:
                continue
            target_position = int(target_positions[0])
            actual_value = values[target_position]
            if not valid[target_position]:
                continue
            history_positions = np.flatnonzero(valid & (years < year))
            if len(np.unique(years[history_positions])) < minimum_history_years:
                continue
            group_key = tuple(str(value) for value in group_values)
            history_years = years[history_positions]
            history_values = values[history_positions]
            estimates = {
                method: _predict(
                    pd.DataFrame({"year": history_years, target: history_values}),
                    target,
                    method,
                    int(year),
                )
                for method in MODEL_NAMES
            }
            estimates["Persistence"] = float(history_values[-1])
            for model in (*MODEL_NAMES, *BENCHMARK_NAMES):
                records.append({
                    "year": int(year),
                    "group": group_key,
                    "model": model,
                    "actual": float(actual_value),
                    "prediction": estimates[model],
                })

    by_model: dict[str, Any] = {}
    by_year: dict[str, Any] = {}
    predictions = pd.DataFrame(records)
    all_models = (*MODEL_NAMES, *BENCHMARK_NAMES)
    for model in all_models:
        selected = predictions.loc[predictions["model"].eq(model)] if not predictions.empty else predictions
        by_model[model] = (
            _metrics(
                selected["actual"].to_numpy(dtype=float),
                selected["prediction"].to_numpy(dtype=float),
            )
            if not selected.empty
            else _metrics(np.array([], dtype=float), np.array([], dtype=float))
        )
    if not predictions.empty:
        for year in sorted(predictions["year"].unique()):
            fold = predictions.loc[predictions["year"].eq(year)]
            by_year[str(int(year))] = {
                model: _metrics(
                    fold.loc[fold["model"].eq(model), "actual"].to_numpy(dtype=float),
                    fold.loc[fold["model"].eq(model), "prediction"].to_numpy(dtype=float),
                )
                for model in all_models
            }

    eligible_models = [name for name in MODEL_NAMES if by_model[name]["count"]]
    selected_model = min(
        eligible_models,
        key=lambda name: (by_model[name]["mae"], MODEL_NAMES.index(name)),
        default=None,
    )
    return {
        "target": target,
        "evaluation_years": [int(year) for year in evaluation_years],
        "minimum_history_years": minimum_history_years,
        "selected_model": selected_model,
        "selection_rule": "lowest pooled rolling-origin MAE among non-persistence candidates; deterministic simplicity tie break",
        "model_metrics": by_model,
        "fold_metrics": by_year,
        "prediction_count": int(by_model[selected_model]["count"]) if selected_model else 0,
        "group_count": (
            int(predictions.loc[predictions["model"].eq(selected_model), "group"].nunique())
            if selected_model and not predictions.empty
            else 0
        ),
    }


def causal_mask_backtest(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
    target: str,
    *,
    minimum_history_years: int = 3,
) -> dict[str, Any]:
    """Compare candidate estimates at observed rows using past data only; never imputes."""
    methods = ("Persistence", "PastMedian", "LinearTrend")
    predictions: dict[str, list[float]] = {method: [] for method in methods}
    actuals: dict[str, list[float]] = {method: [] for method in methods}
    group_counts: dict[str, set[tuple[str, ...]]] = {method: set() for method in methods}
    for group_values, group in frame.groupby(list(group_columns), sort=False, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        group_key = tuple(str(value) for value in group_values)
        group = group.sort_values("year")
        for _, row in group.iterrows():
            if pd.isna(row[target]):
                continue
            history = group.loc[group["year"].lt(row["year"])].dropna(subset=[target])
            if history["year"].nunique() < minimum_history_years:
                continue
            values = history[target].to_numpy(dtype=float)
            predictions["Persistence"].append(float(values[-1]))
            predictions["PastMedian"].append(float(np.median(values)))
            years = history["year"].to_numpy(dtype=float)
            coefficients = np.polyfit(years, values, deg=1)
            predictions["LinearTrend"].append(float(np.polyval(coefficients, row["year"])))
            for method in methods:
                actuals[method].append(float(row[target]))
                group_counts[method].add(group_key)

    metrics: dict[str, Any] = {}
    for method in methods:
        metrics[method] = _metrics(
            np.asarray(actuals[method], dtype=float),
            np.asarray(predictions[method], dtype=float),
        )
        metrics[method]["group_count"] = len(group_counts[method])
    return {
        "target": target,
        "minimum_history_years": minimum_history_years,
        "methodology": "chronological masked-observation simulation; only earlier observed values are used",
        "metrics": metrics,
        "imputed_rows": 0,
    }
