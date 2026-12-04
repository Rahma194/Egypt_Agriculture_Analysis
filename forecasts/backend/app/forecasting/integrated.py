from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:  # Optional in development; selection metadata reports the blocker.
    XGBRegressor = None


MODEL_VERSION = "integrated-adaptive-v3"
FORECAST_YEARS = (2025, 2026, 2027, 2028, 2029, 2030)
EVALUATION_HORIZONS = (1, 2, 3, 4)
FORECAST_FILE = "integrated_crop_forecasts_2025_2030.csv"
EVALUATION_FILE = "integrated_crop_forecast_evaluation_2025_2030.csv"
PANEL_KEYS = ("crop_normalized", "gov_normalized", "season_normalized")
FORECAST_METHODS = ("Median3", "DampedTrend", "ETS", "Ridge", "XGBoost")
BENCHMARK_METHODS = ("Persistence",)
MIN_HISTORY_ROWS = 8
MIN_RIDGE_TRAINING_ROWS = 20
MIN_RELATIVE_IMPROVEMENT = 0.02
XGBOOST_AVAILABLE = XGBRegressor is not None
VALIDATION_HOLDOUT_YEARS = 2
FACTOR_SOURCES = (
    "agricultural_data.csv",
    "crop_water_data.csv",
    "crop_consumption_data.csv",
    "crop_trade_data.csv",
    "governorate_water_data.csv",
    "climate_data.csv",
    "national_data.csv",
)


def _factor_name(prefix: str, column: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", column.lower()).strip("_")
    return f"{prefix}__{normalized}"


def _eligible_crops(directory: Path, agriculture: pd.DataFrame) -> list[str]:
    sets = [set(agriculture["crop_normalized"].dropna().astype(str))]
    for file_name, value_columns in (
        ("crop_water_data.csv", ("water_consumption",)),
        ("crop_consumption_data.csv", ("avg_per_capita",)),
        ("crop_trade_data.csv", ("imports", "exports", "imports_value", "exports_value")),
    ):
        frame = pd.read_csv(directory / file_name)
        if "crop_normalized" not in frame or not set(value_columns).issubset(frame.columns):
            raise ValueError(f"{file_name} is missing the crop key or required factor columns.")
        values = frame[list(value_columns)].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
        sets.append(set(frame.loc[values, "crop_normalized"].dropna().astype(str)))
    crops = sorted(set.intersection(*sets))
    if not crops:
        raise ValueError("No crops have values across agriculture, crop-water, consumption, and trade datasets.")
    return crops


def _source_frame(directory: Path, file_name: str, *, year_limit: int) -> pd.DataFrame:
    frame = pd.read_csv(directory / file_name)
    if "year" not in frame:
        raise ValueError(f"{file_name} is missing the year key.")
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    return frame.loc[frame["year"].le(year_limit)].copy()


def _joined_history(directory: Path) -> tuple[pd.DataFrame, list[str], dict[str, tuple[str, ...]]]:
    year_limit = 2024
    agriculture = _source_frame(directory, "agricultural_data.csv", year_limit=year_limit)
    eligible = _eligible_crops(directory, agriculture)
    agriculture = agriculture.loc[agriculture["crop_normalized"].isin(eligible)]
    agriculture["year"] = agriculture["year"].astype(int)
    panel = agriculture[
        ["crop", "gov", "season", "crop_normalized", "gov_normalized", "season_normalized", "year", "area", "production", "yield"]
    ].rename(columns={column: _factor_name("agriculture", column) for column in ("area", "production", "yield")})
    panel = panel.groupby(
        ["crop", "gov", "season", *PANEL_KEYS, "year"],
        as_index=False,
        dropna=False,
    ).mean(numeric_only=True)

    scope_by_factor: dict[str, tuple[str, ...]] = {
        _factor_name("agriculture", column): PANEL_KEYS
        for column in ("area", "production", "yield")
    }

    crop_water = _source_frame(directory, "crop_water_data.csv", year_limit=year_limit)
    crop_water = crop_water.loc[crop_water["crop_normalized"].isin(eligible)]
    factor = _factor_name("crop_water", "water_consumption")
    crop_water = crop_water.groupby(
        ["crop_normalized", "season_normalized", "year"], as_index=False
    )["water_consumption"].mean().rename(columns={"water_consumption": factor})
    panel = panel.merge(crop_water, on=["crop_normalized", "season_normalized", "year"], how="left", validate="many_to_one")
    scope_by_factor[factor] = ("crop_normalized", "season_normalized")

    consumption = _source_frame(directory, "crop_consumption_data.csv", year_limit=year_limit)
    consumption = consumption.loc[consumption["crop_normalized"].isin(eligible)]
    factor = _factor_name("consumption", "avg_per_capita")
    consumption = consumption.groupby(["crop_normalized", "year"], as_index=False)["avg_per_capita"].mean().rename(columns={"avg_per_capita": factor})
    panel = panel.merge(consumption, on=["crop_normalized", "year"], how="left", validate="many_to_one")
    scope_by_factor[factor] = ("crop_normalized",)

    trade = _source_frame(directory, "crop_trade_data.csv", year_limit=year_limit)
    trade = trade.loc[trade["crop_normalized"].isin(eligible)]
    trade_values = ("imports", "exports", "imports_value", "exports_value")
    trade = trade.groupby(["crop_normalized", "year"], as_index=False)[list(trade_values)].mean()
    trade = trade.rename(columns={column: _factor_name("trade", column) for column in trade_values})
    panel = panel.merge(trade, on=["crop_normalized", "year"], how="left", validate="many_to_one")
    scope_by_factor.update({
        _factor_name("trade", column): ("crop_normalized",)
        for column in trade_values
    })

    governorate_water = _source_frame(directory, "governorate_water_data.csv", year_limit=year_limit)
    governorate_water["factor"] = governorate_water["water_source_normalized"].map(
        lambda value: _factor_name("governorate_water", str(value))
    )
    governorate_water = governorate_water.pivot_table(
        index=["gov_normalized", "season_normalized", "year"],
        columns="factor",
        values="water_consumption",
        aggfunc="mean",
    ).reset_index()
    water_factors = [column for column in governorate_water.columns if str(column).startswith("governorate_water__")]
    panel = panel.merge(governorate_water, on=["gov_normalized", "season_normalized", "year"], how="left", validate="many_to_one")
    scope_by_factor.update({column: ("gov_normalized", "season_normalized") for column in water_factors})

    climate = _source_frame(directory, "climate_data.csv", year_limit=year_limit)
    climate_values = [
        column for column in climate.select_dtypes(include="number").columns
        if column not in {"year", "month"}
    ]
    aggregations = {column: ("sum" if column == "precipitation" else "mean") for column in climate_values}
    climate = climate.groupby(["governorate_normalized", "year"], as_index=False).agg(aggregations)
    climate = climate.rename(columns={column: _factor_name("climate", column) for column in climate_values})
    panel = panel.merge(climate, left_on=["gov_normalized", "year"], right_on=["governorate_normalized", "year"], how="left", validate="many_to_one")
    panel = panel.drop(columns=["governorate_normalized"])
    climate_factors = [_factor_name("climate", column) for column in climate_values]
    scope_by_factor.update({column: ("gov_normalized",) for column in climate_factors})

    national = _source_frame(directory, "national_data.csv", year_limit=year_limit)
    national_values = [column for column in national.select_dtypes(include="number").columns if column != "year"]
    national = national.groupby("year", as_index=False)[national_values].mean()
    national = national.rename(columns={column: _factor_name("national", column) for column in national_values})
    panel = panel.merge(national, on="year", how="left", validate="many_to_one")
    national_factors = [_factor_name("national", column) for column in national_values]
    scope_by_factor.update({column: () for column in national_factors})

    factors = [column for column in panel.columns if "__" in column]
    if not factors:
        raise ValueError("The integrated factor table contains no numeric factors.")
    panel = _impute_factors(panel, factors, scope_by_factor)

    return panel, factors, scope_by_factor


def _impute_factors(
    panel: pd.DataFrame,
    factors: list[str],
    scope_by_factor: dict[str, tuple[str, ...]],
) -> pd.DataFrame:
    result = panel.copy().sort_values([*PANEL_KEYS, "year"]).reset_index(drop=True)
    result["imputed_factor_count"] = 0

    for factor in factors:
        result[factor] = pd.to_numeric(result[factor], errors="coerce")
        was_missing = result[factor].isna()
        result["imputed_factor_count"] += was_missing.astype(int)
        scope = scope_by_factor[factor]
        ordered = result.sort_values(["year", *scope])
        filled = (
            ordered.groupby(list(scope), sort=False, dropna=False)[factor].ffill()
            if scope else ordered[factor].ffill()
        )
        yearly_medians = ordered.groupby("year", sort=True)[factor].median()
        historical_medians = yearly_medians.expanding().median().ffill()
        filled = filled.fillna(ordered["year"].map(historical_medians))

        observed_medians = yearly_medians.dropna()
        if observed_medians.empty:
            raise ValueError(f"No source values are available to impute factor {factor!r}.")
        filled = filled.fillna(float(observed_medians.iloc[0]))
        result.loc[ordered.index, factor] = filled
        result[f"imputed__{factor}"] = was_missing
        if result[factor].isna().any():
            raise ValueError(f"Factor imputation left missing values in {factor!r}.")

    return result


def _factor_history(rows: list[dict[str, Any]], factor: str) -> list[dict[str, Any]]:
    observed = [row for row in rows if not bool(row.get(f"imputed__{factor}", False))]
    return observed or rows


def _forecast_factor_one_step(
    history: list[dict[str, Any]],
    factor: str,
    method: str,
    forecast_origin: int,
) -> float:
    if not history:
        return float("nan")
    recent = history[-5:]
    values = np.asarray([float(row[factor]) for row in recent], dtype=float)
    latest = float(values[-1])

    if method == "Median3":
        return float(np.median(values[-3:]))
    if method == "ETS":
        if len(values) < 2:
            return float("nan")
        alpha, beta, phi = 0.3, 0.1, 0.8
        level = float(values[0])
        trend = float((values[1] - values[0]))
        for value in values[1:]:
            previous_level = level
            level = alpha * float(value) + (1 - alpha) * (level + phi * trend)
            trend = beta * (level - previous_level) + (1 - beta) * phi * trend
        return float(level + phi * trend)
    if method != "DampedTrend":
        raise ValueError(f"Unknown integrated forecast method: {method!r}.")
    if len(recent) < 2:
        return latest

    years = np.asarray([int(row["year"]) for row in recent], dtype=float)
    centered_years = years - years.mean()
    denominator = float(centered_years @ centered_years)
    if denominator == 0:
        return latest
    slope = float(centered_years @ (values - values.mean()) / denominator)
    forecast_steps = sum(int(row["year"]) > forecast_origin for row in history)
    return latest + slope * 0.5**forecast_steps


def _ridge_input(previous: dict[str, Any], target_year: int, factor_names: list[str]) -> dict[str, Any]:
    for name in factor_names:
        value = previous.get(name)
        if value is None or not np.isfinite(float(value)):
            raise ValueError(f"Forecast feature {name!r} is unavailable at year {previous.get('year')}.")
    item: dict[str, Any] = {
        "crop_normalized": previous["crop_normalized"],
        "gov_normalized": previous["gov_normalized"],
        "season_normalized": previous["season_normalized"],
        "forecast_year": target_year,
        "years_since_previous": target_year - int(previous["year"]),
    }
    item.update({f"lag__{name}": float(previous[name]) for name in factor_names})
    return item


def _fit_ridge_models(
    panel: pd.DataFrame,
    factor_names: list[str],
    origin: int,
) -> dict[str, tuple[ColumnTransformer, Ridge, StandardScaler] | None]:
    feature_rows: list[dict[str, Any]] = []
    target_rows: dict[str, list[float | None]] = {factor: [] for factor in factor_names}
    for _, group in panel.groupby(list(PANEL_KEYS), sort=False, dropna=False):
        records = group.sort_values("year").to_dict(orient="records")
        for previous, current in zip(records, records[1:]):
            if int(current["year"]) > origin:
                continue
            feature_rows.append(_ridge_input(previous, int(current["year"]), factor_names))
            for factor in factor_names:
                target_rows[factor].append(
                    None if bool(current.get(f"imputed__{factor}", False)) else float(current[factor])
                )

    numeric_features = [f"lag__{factor}" for factor in factor_names] + [
        "forecast_year",
        "years_since_previous",
    ]
    categorical_features = list(PANEL_KEYS)
    models: dict[str, tuple[ColumnTransformer, Ridge, StandardScaler] | None] = {}
    if not feature_rows:
        return {factor: None for factor in factor_names}
    training_features = pd.DataFrame(feature_rows)
    transformer = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ],
        sparse_threshold=1.0,
    )
    transformed_features = transformer.fit_transform(
        training_features[numeric_features + categorical_features]
    )
    for factor in factor_names:
        targets = target_rows[factor]
        valid = np.asarray([target is not None for target in targets])
        if int(valid.sum()) < MIN_RIDGE_TRAINING_ROWS:
            models[factor] = None
            continue
        target_scaler = StandardScaler()
        y = target_scaler.fit_transform(
            np.asarray([target for target in targets if target is not None]).reshape(-1, 1)
        ).ravel()
        model = Ridge(alpha=10.0, solver="lsqr", max_iter=200, tol=1e-3)
        model.fit(transformed_features[valid], y)
        models[factor] = (transformer, model, target_scaler)
    return models


def _ridge_predictions(
    models: dict[str, tuple[ColumnTransformer, Ridge, StandardScaler] | None],
    previous: dict[str, Any],
    target_year: int,
    factor_names: list[str],
) -> dict[str, float]:
    if any(
        previous.get(factor) is None or not np.isfinite(float(previous[factor]))
        for factor in factor_names
    ):
        return {factor: float("nan") for factor in factor_names}
    features = pd.DataFrame([_ridge_input(previous, target_year, factor_names)])
    transformer = next((bundle[0] for bundle in models.values() if bundle is not None), None)
    transformed = transformer.transform(features) if transformer is not None else None
    predictions: dict[str, float] = {}
    for factor in factor_names:
        bundle = models[factor]
        if bundle is None:
            predictions[factor] = float("nan")
            continue
        _, model, target_scaler = bundle
        if transformed is None:
            raise ValueError(f"Ridge forecast features are unavailable for factor {factor!r}.")
        standardized = model.predict(transformed).reshape(-1, 1)
        predictions[factor] = float(target_scaler.inverse_transform(standardized)[0, 0])
    return predictions


def _fit_xgboost_models(
    panel: pd.DataFrame,
    factor_names: list[str],
    origin: int,
) -> dict[str, tuple[ColumnTransformer, Any, StandardScaler] | None]:
    if XGBRegressor is None:
        return {factor: None for factor in factor_names}
    feature_rows: list[dict[str, Any]] = []
    target_rows: dict[str, list[float | None]] = {factor: [] for factor in factor_names}
    for _, group in panel.groupby(list(PANEL_KEYS), sort=False, dropna=False):
        records = group.sort_values("year").to_dict(orient="records")
        for previous, current in zip(records, records[1:]):
            if int(current["year"]) > origin:
                continue
            feature_rows.append(_ridge_input(previous, int(current["year"]), factor_names))
            for factor in factor_names:
                target_rows[factor].append(
                    None if bool(current.get(f"imputed__{factor}", False)) else float(current[factor])
                )
    if not feature_rows:
        return {factor: None for factor in factor_names}
    numeric_features = [f"lag__{factor}" for factor in factor_names] + ["forecast_year", "years_since_previous"]
    categorical_features = list(PANEL_KEYS)
    transformer = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        sparse_threshold=1.0,
    )
    features = pd.DataFrame(feature_rows)[numeric_features + categorical_features]
    transformed = transformer.fit_transform(features)
    models: dict[str, tuple[ColumnTransformer, Any, StandardScaler] | None] = {}
    for factor in factor_names:
        targets = target_rows[factor]
        valid = np.asarray([value is not None for value in targets])
        if int(valid.sum()) < MIN_RIDGE_TRAINING_ROWS:
            models[factor] = None
            continue
        scaler = StandardScaler()
        y = scaler.fit_transform(np.asarray([value for value in targets if value is not None]).reshape(-1, 1)).ravel()
        model = XGBRegressor(
            n_estimators=140,
            max_depth=3,
            learning_rate=0.035,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=10.0,
            random_state=42,
            n_jobs=1,
            tree_method="hist",
            objective="reg:squarederror",
        )
        model.fit(transformed[valid], y)
        models[factor] = (transformer, model, scaler)
    return models


def _evaluation_metrics(records: list[tuple[float, float]]) -> dict[str, Any]:
    if not records:
        return {"count": 0, "wape_fraction": None, "mae": None, "rmse": None}
    actual = np.asarray([pair[0] for pair in records], dtype=float)
    predicted = np.asarray([pair[1] for pair in records], dtype=float)
    absolute_errors = np.abs(actual - predicted)
    denominator = float(np.abs(actual).sum())
    return {
        "count": int(actual.size),
        "wape_fraction": float(absolute_errors.sum() / denominator) if denominator > 0 else None,
        "mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt(np.mean((actual - predicted) ** 2))),
    }


def _select_factor_methods(
    panel: pd.DataFrame,
    factor_names: list[str],
) -> tuple[dict[tuple[int, str], str | None], dict[tuple[int, str], dict[str, Any]]]:
    latest_year = int(panel["year"].max())
    calibration_end = latest_year - VALIDATION_HOLDOUT_YEARS
    first_origin = int(panel["year"].min()) + MIN_HISTORY_ROWS - 1
    active_methods = tuple(method for method in FORECAST_METHODS if method != "XGBoost" or XGBOOST_AVAILABLE)
    origins = sorted({first_origin, first_origin + 1})
    samples: dict[tuple[int, str, str], dict[tuple[int, int, tuple[str, ...]], tuple[float, float]]] = {}
    benchmark_samples: dict[tuple[int, str], dict[tuple[int, int, tuple[str, ...]], tuple[float, float]]] = {}

    for origin in origins:
        ridge_models = _fit_ridge_models(panel, factor_names, origin)
        xgb_models = _fit_xgboost_models(panel, factor_names, origin) if XGBOOST_AVAILABLE else {}
        for group_values, group in panel.groupby(list(PANEL_KEYS), sort=False, dropna=False):
            records = group.sort_values("year").to_dict(orient="records")
            history_rows = [row for row in records if int(row["year"]) <= origin]
            if len(history_rows) < MIN_HISTORY_ROWS:
                continue
            future_rows = {int(row["year"]): row for row in records if origin < int(row["year"]) <= calibration_end}
            if not future_rows:
                continue
            states = {
                method: {
                    factor: list(_factor_history(history_rows, factor))
                    for factor in factor_names
                }
                for method in active_methods if method in {"Median3", "ETS", "DampedTrend"}
            }
            ridge_state = [dict(row) for row in history_rows]
            xgb_state = [dict(row) for row in history_rows]
            last_observed = {
                factor: _factor_history(history_rows, factor)[-1].get(factor)
                if _factor_history(history_rows, factor) else None
                for factor in factor_names
            }
            for horizon in range(1, min(max(EVALUATION_HORIZONS), calibration_end - origin) + 1):
                target_year = origin + horizon
                actual_row = future_rows.get(target_year)
                ridge_prediction = _ridge_predictions(ridge_models, ridge_state[-1], target_year, factor_names)
                xgb_prediction = (
                    _ridge_predictions(xgb_models, xgb_state[-1], target_year, factor_names)
                    if XGBOOST_AVAILABLE else {}
                )
                predictions: dict[str, dict[str, float]] = {}
                for method, method_states in states.items():
                    predictions[method] = {
                        factor: _forecast_factor_one_step(method_states[factor], factor, method, origin)
                        for factor in factor_names
                    }
                if "Ridge" in active_methods:
                    predictions["Ridge"] = ridge_prediction
                if XGBOOST_AVAILABLE:
                    predictions["XGBoost"] = xgb_prediction

                if actual_row is not None:
                    for factor in factor_names:
                        if bool(actual_row.get(f"imputed__{factor}", False)):
                            continue
                        actual = float(actual_row[factor])
                        record_key = (origin, target_year, tuple(str(value) for value in group_values))
                        for method in active_methods:
                            predicted_value = predictions[method].get(factor, float("nan"))
                            if np.isfinite(predicted_value):
                                samples.setdefault((horizon, factor, method), {})[record_key] = (actual, float(predicted_value))
                        previous_value = last_observed.get(factor)
                        if previous_value is not None and np.isfinite(float(previous_value)):
                            benchmark_samples.setdefault((horizon, factor), {})[record_key] = (actual, float(previous_value))

                for method, method_states in states.items():
                    for factor in factor_names:
                        value = predictions[method][factor]
                        if np.isfinite(value):
                            method_states[factor].append({"year": target_year, factor: value, f"imputed__{factor}": False})
                ridge_state.append({**ridge_state[-1], **ridge_prediction, "year": target_year})
                if XGBOOST_AVAILABLE:
                    xgb_state.append({**xgb_state[-1], **xgb_prediction, "year": target_year})

    selected: dict[tuple[int, str], str | None] = {}
    evaluations: dict[tuple[int, str], dict[str, Any]] = {}
    for horizon in EVALUATION_HORIZONS:
        for factor in factor_names:
            supported = [
                method for method in active_methods
                if len(samples.get((horizon, factor, method), {})) >= MIN_HISTORY_ROWS
            ]
            common_keys = (
                set.intersection(*(set(samples[(horizon, factor, method)]) for method in supported))
                if supported else set()
            )
            eligible = supported if len(common_keys) >= MIN_HISTORY_ROWS else []
            model_metrics = {
                method: _evaluation_metrics([
                    samples[(horizon, factor, method)][key]
                    for key in sorted(common_keys)
                ]) if method in eligible else _evaluation_metrics([])
                for method in FORECAST_METHODS
            }
            common_benchmark = benchmark_samples.get((horizon, factor), {})
            model_metrics["Persistence"] = _evaluation_metrics([
                common_benchmark[key] for key in sorted(common_keys) if key in common_benchmark
            ])
            best = min(eligible, key=lambda method: model_metrics[method]["wape_fraction"]) if eligible else None
            if best is not None:
                best_wape = model_metrics[best]["wape_fraction"]
                near_ties = [
                    method for method in eligible
                    if model_metrics[method]["wape_fraction"] <= best_wape * (1 + MIN_RELATIVE_IMPROVEMENT)
                ]
                best = next((method for method in FORECAST_METHODS if method in near_ties), best)
            selected[(horizon, factor)] = best
            metrics = model_metrics.get(best, {}) if best is not None else {}
            evaluations[(horizon, factor)] = {
                "selected_model": best,
                "selection_status": "selected" if best else "insufficient_evaluation_data",
                "selection_reason": (
                    f"Lowest WAPE on {metrics.get('count', 0)} common chronological predictions; simpler method preferred within 2%."
                    if best else f"Fewer than {MIN_HISTORY_ROWS} comparable out-of-sample predictions."
                ),
                "model_metrics": model_metrics,
                "evaluation_count": int(metrics.get("count", 0)),
                "xgboost_status": (
                    "evaluated" if XGBOOST_AVAILABLE and model_metrics["XGBoost"]["count"]
                    else "insufficient_training_data" if XGBOOST_AVAILABLE
                    else "dependency_unavailable"
                ),
            }
    return selected, evaluations

def _reconcile_shared_scopes(
    forecast: pd.DataFrame,
    scope_by_factor: dict[str, tuple[str, ...]],
) -> pd.DataFrame:
    result = forecast.copy()
    for factor, scope in scope_by_factor.items():
        keys = [*scope, "year"]
        result[factor] = result.groupby(keys, dropna=False)[factor].transform("mean") if scope else result.groupby("year")[factor].transform("mean")
    return result


def build_integrated_forecasts(directory: Path) -> pd.DataFrame:
    panel, factor_names, scope_by_factor = _joined_history(directory)
    selected_methods, evaluations = _select_factor_methods(panel, factor_names)
    evaluation_rows: list[dict[str, Any]] = []
    for (horizon, factor), evaluation in evaluations.items():
        selected = evaluation["selected_model"]
        for method, metrics in evaluation["model_metrics"].items():
            evaluation_rows.append({
                "model_version": MODEL_VERSION,
                "indicator": factor,
                "horizon_years": horizon,
                "method": method,
                "selected": method == selected,
                **metrics,
                "selection_status": evaluation["selection_status"],
                "selection_explanation": evaluation["selection_reason"],
                "xgboost_status": evaluation["xgboost_status"],
            })
    histories: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key, group in panel.groupby(list(PANEL_KEYS), sort=False, dropna=False):
        histories[tuple(str(value) for value in key)] = group.sort_values("year").to_dict(orient="records")

    forecasts: list[dict[str, Any]] = []
    model_histories = {key: [dict(row) for row in rows] for key, rows in histories.items()}
    forecast_origin = int(panel["year"].max())
    selection_cutoff_year = forecast_origin - VALIDATION_HOLDOUT_YEARS
    ridge_models = _fit_ridge_models(panel, factor_names, forecast_origin)
    xgb_models = _fit_xgboost_models(panel, factor_names, forecast_origin) if XGBOOST_AVAILABLE else {}
    for horizon, year in enumerate(FORECAST_YEARS, start=1):
        eligible_keys = [
            key for key, history in model_histories.items()
            if len(history) >= MIN_HISTORY_ROWS and int(history[-1]["year"]) >= forecast_origin - 1
        ]
        latest_rows = [model_histories[key][-1] for key in eligible_keys]
        current_rows: list[dict[str, Any]] = []
        for key, previous in zip(eligible_keys, latest_rows, strict=True):
            if horizon <= max(EVALUATION_HORIZONS):
                ridge_prediction = _ridge_predictions(ridge_models, previous, year, factor_names)
                xgb_prediction = _ridge_predictions(xgb_models, previous, year, factor_names) if XGBOOST_AVAILABLE else {}
            else:
                ridge_prediction = {}
                xgb_prediction = {}
            prediction: dict[str, float] = {}
            metadata: dict[str, Any] = {}
            for factor in factor_names:
                evaluation = evaluations.get((horizon, factor))
                method = selected_methods.get((horizon, factor)) if evaluation else None
                source_history = [
                    row for row in model_histories[key]
                    if int(row["year"]) <= forecast_origin
                    and not bool(row.get(f"imputed__{factor}", False))
                    and pd.notna(row.get(factor))
                    and np.isfinite(float(row[factor]))
                ]
                projected_history = [
                    row for row in model_histories[key]
                    if int(row["year"]) > forecast_origin
                    and pd.notna(row.get(factor))
                    and np.isfinite(float(row[factor]))
                ]
                factor_history = source_history + projected_history
                value = float("nan")
                status = "unavailable"
                if horizon > max(EVALUATION_HORIZONS):
                    reason = "This horizon exceeds the four-year out-of-sample evaluation range."
                elif method is None:
                    reason = evaluation["selection_reason"] if evaluation else "No evaluation evidence is available for this horizon."
                elif len(source_history) < MIN_HISTORY_ROWS:
                    reason = "This exact crop-governorate-season group has fewer than eight valid observed values."
                elif method == "Ridge":
                    value = ridge_prediction.get(factor, float("nan"))
                    reason = evaluation["selection_reason"]
                elif method == "XGBoost":
                    value = xgb_prediction.get(factor, float("nan"))
                    reason = evaluation["selection_reason"]
                else:
                    value = _forecast_factor_one_step(factor_history, factor, method, forecast_origin)
                    reason = evaluation["selection_reason"]
                if np.isfinite(value) and value >= 0:
                    status = "available"
                else:
                    value = float("nan")
                    if method is not None and horizon <= max(EVALUATION_HORIZONS) and not reason:
                        reason = "The selected model did not produce a finite non-negative estimate."
                prediction[factor] = value
                metadata[f"forecast_method__{factor}"] = method if status == "available" else None
                metadata[f"forecast_horizon__{factor}"] = horizon
                metadata[f"forecast_evaluation_wape__{factor}"] = evaluation["model_metrics"][method]["wape_fraction"] if method and evaluation else None
                metadata[f"forecast_evaluation_mae__{factor}"] = evaluation["model_metrics"][method]["mae"] if method and evaluation else None
                metadata[f"forecast_evaluation_rmse__{factor}"] = evaluation["model_metrics"][method]["rmse"] if method and evaluation else None
                metadata[f"forecast_evaluation_count__{factor}"] = evaluation["evaluation_count"] if evaluation and method else 0
                metadata[f"forecast_selection_explanation__{factor}"] = reason
                metadata[f"forecast_availability_status__{factor}"] = status
                metadata[f"forecast_input_imputed__{factor}"] = bool(not source_history)
            row = {
                **{column: previous[column] for column in ("crop", "gov", "season", *PANEL_KEYS)},
                "year": year,
                **prediction,
                **metadata,
                **{f"imputed__{factor}": False for factor in factor_names},
                "record_origin": "model_forecast" if any(np.isfinite(value) for value in prediction.values()) else "unavailable",
                "imputed_factor_count": 0,
                "forecast_model": MODEL_VERSION,
                "forecast_method_selection_cutoff_year": selection_cutoff_year,
            }
            current_rows.append(row)
        current_frame = _reconcile_shared_scopes(pd.DataFrame(current_rows), scope_by_factor)
        for row in current_frame.to_dict(orient="records"):
            key = tuple(str(row[name]) for name in PANEL_KEYS)
            forecasts.append(row)
            if horizon <= max(EVALUATION_HORIZONS) and row["record_origin"] == "model_forecast":
                model_histories[key].append(row)

    historical = panel.copy()
    historical["record_origin"] = "observed"
    historical["forecast_model"] = None
    result = pd.concat([historical, pd.DataFrame(forecasts)], ignore_index=True, sort=False)
    result["integrated_model_version"] = MODEL_VERSION
    evaluation_destination = directory / EVALUATION_FILE
    evaluation_temporary = evaluation_destination.with_suffix(".csv.tmp")
    pd.DataFrame(evaluation_rows).to_csv(evaluation_temporary, index=False)
    evaluation_temporary.replace(evaluation_destination)
    destination = directory / FORECAST_FILE
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".csv.tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(destination)
    return result

def load_or_build_integrated_forecasts(directory: Path) -> pd.DataFrame:
    destination = directory / FORECAST_FILE
    evaluation_destination = directory / EVALUATION_FILE
    sources = [directory / name for name in FACTOR_SOURCES]
    if destination.exists() and evaluation_destination.exists() and all(path.exists() and path.stat().st_mtime <= destination.stat().st_mtime for path in sources):
        cached = pd.read_csv(destination, low_memory=False)
        versions = set(cached.get("integrated_model_version", pd.Series(dtype=str)).dropna().astype(str))
        if versions == {MODEL_VERSION}:
            return cached
    return build_integrated_forecasts(directory)
