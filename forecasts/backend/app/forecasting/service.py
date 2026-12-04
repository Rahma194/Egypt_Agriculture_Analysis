from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from .evaluation import _predict, _valid_history, rolling_origin_backtest


ROOT = Path(__file__).resolve().parents[3]
AGRICULTURAL_PATH = ROOT / "processed" / "agricultural_data.csv"
GROUP_KEYS = ("crop_normalized", "gov_normalized", "season_normalized")
FORECAST_TARGETS = ("production", "area", "yield")
SCENARIO_YEARS = ()
INTEGRATED_FORECAST_YEARS = (2025, 2026, 2027)
OUTLOOK_YEARS = INTEGRATED_FORECAST_YEARS
MODEL_FORECAST_YEARS = INTEGRATED_FORECAST_YEARS
YIELD_VALIDITY_RULE = "area > 0 and production > 0 and stored yield > 0"


class ForecastInputError(ValueError):
    """Raised when an outlook request is outside the configured forecast horizon."""


def _python_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _factor_name_for_service(prefix: str, column: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", column.lower()).strip("_")
    return f"{prefix}__{normalized}"


def _series_mean_forecasts(
    forecasts_by_source: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for year in INTEGRATED_FORECAST_YEARS:
        values = [
            source_forecasts[str(year)]["value"]
            for source_forecasts in forecasts_by_source.values()
            if source_forecasts[str(year)]["status"] == "available"
            and source_forecasts[str(year)]["value"] is not None
        ]
        results[str(year)] = {
            "value": float(np.mean(values)) if values else None,
            "status": "available" if values else "unavailable",
            "method": "IntegratedAdaptive",
            "record_origin": "model_forecast" if values else "unavailable",
        }
    return results


def _series_response(
    *,
    name: str,
    scope: str,
    source: str,
    unit_status: str,
    rows: list[dict[str, Any]],
    value_columns: tuple[str, ...] = ("value",),
    unavailable_reason: str | None = None,
    forecasts_by_year: dict[str, dict[str, Any]] | None = None,
    forecasts_by_source: dict[str, dict[str, dict[str, Any]]] | None = None,
    forecast_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "scope": scope,
        "source_dataset": source,
        "unit_status": unit_status,
        "status": (
            "observed" if any(row.get("status") == "observed" for row in rows)
            else "missing" if rows
            else "unavailable"
        ),
        "records": rows,
        "value_columns": list(value_columns),
        "unavailable_reason": None if rows else unavailable_reason,
        "forecast_status": "available" if ((forecasts_by_year and any(row.get("status") == "available" for row in forecasts_by_year.values())) or (forecasts_by_source and any(item.get("status") == "available" for source in forecasts_by_source.values() for item in source.values()))) else "unavailable",
        "forecast_reason": forecast_reason or ("Estimate unavailable: at least eight recorded years are needed." if rows else unavailable_reason or "No matching historical records are available."),
        "forecasts_by_year": forecasts_by_year or {},
        "forecasts_by_source": forecasts_by_source or {},
    }


def _series_forecast(
    records: list[dict[str, Any]],
    years: tuple[int, ...] = OUTLOOK_YEARS,
    *,
    agricultural_history: dict[int, dict[str, float]] | None = None,
    future_agricultural_history: dict[int, dict[str, float]] | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Keep scenario values distinct; select future models using source records only."""
    model_history = sorted(
        ({"year": int(row["year"]), "value": float(row["value"])} for row in records if row.get("value") is not None),
        key=lambda row: row["year"],
    )
    source_history = sorted(
        ({"year": int(row["year"]), "value": float(row["value"])} for row in records if row.get("value") is not None and row.get("record_origin", "observed") == "observed"),
        key=lambda row: row["year"],
    )

    direct_values = {
        int(row["year"]): row for row in records
        if int(row["year"]) in SCENARIO_YEARS and row.get("value") is not None
    }
    results: dict[str, dict[str, Any]] = {}
    reason = None
    if len(source_history) < 8:
        reason = f"Only {len(source_history)} source observations are available; generated scenario rows do not count toward model selection."

    names = ("Median3", "DampedTrend", "ETS")
    baseline_targets: list[dict[str, float]] = []
    if len(source_history) >= 8:
        first_test = max(5, len(source_history) - 5)
        baseline_targets = [
            {"year": float(actual["year"]), "value": actual["value"]}
            for actual in source_history[first_test:]
        ]
    errors: dict[str, list[tuple[float, float]]] = {name: [] for name in names}
    for target in baseline_targets:
        history = [row for row in source_history if row["year"] < target["year"]]
        for name in names:
            predicted = _univariate_predict(history, name, int(target["year"]))
            if np.isfinite(predicted):
                errors[name].append((float(target["value"]), float(predicted)))

    def wape(values: list[tuple[float, float]]) -> float:
        denominator = sum(abs(actual) for actual, _prediction in values)
        return sum(abs(actual - prediction) for actual, prediction in values) / denominator if denominator else float("inf")

    if len(source_history) >= 8:
        selected = min(
            names,
            key=lambda name: (wape(errors[name]), names.index(name)),
        )
    else:
        selected = None

    for year in years:
        scenario_row = direct_values.get(year)
        if scenario_row is not None:
            results[str(year)] = {
                "value": float(scenario_row["value"]),
                "status": "available",
                "method": "Scenario estimate" if scenario_row.get("record_origin") == "scenario_estimate" else "Source data",
                "record_origin": scenario_row.get("record_origin", "observed"),
            }
            continue
        if year < 2027 or len(source_history) < 8 or not model_history or selected is None:
            results[str(year)] = {"value": None, "status": "unavailable", "method": selected, "record_origin": "unavailable"}
            continue
        value = _univariate_predict(model_history, selected, year)
        if not np.isfinite(value) or value < 0:
            results[str(year)] = {"value": None, "status": "unavailable", "method": selected, "record_origin": "unavailable"}
        else:
            results[str(year)] = {"value": float(value), "status": "available", "method": selected, "record_origin": "model_forecast"}
    return results, reason


def _univariate_predict(history: list[dict[str, Any]], method: str, year: int) -> float:
    values = [row["value"] for row in history]
    if method == "Median3":
        return float(np.median(values[-3:]))
    recent = history[-5:]
    if len(recent) < 2:
        return float("nan")
    if method == "ETS":
        alpha, beta, phi = 0.3, 0.1, 0.8
        level, trend = float(recent[0]["value"]), float(recent[1]["value"] - recent[0]["value"])
        for row in recent[1:]:
            old_level = level
            level = alpha * float(row["value"]) + (1 - alpha) * (level + phi * trend)
            trend = beta * (level - old_level) + (1 - beta) * phi * trend
        steps = max(1, year - int(recent[-1]["year"]))
        return float(level + sum((phi ** step) * trend for step in range(1, steps + 1)))
    if method != "DampedTrend":
        return float("nan")
    recent_years = np.asarray([row["year"] for row in recent], dtype=float)
    recent_values = np.asarray([row["value"] for row in recent], dtype=float)
    slope = float(np.polyfit(recent_years, recent_values, 1)[0])
    steps = max(1, year - int(recent[-1]["year"]))
    return float(recent_values[-1] + sum(slope * (0.8 ** step) for step in range(steps)))


class CropOutlookService:
    """Separate forecasting/readiness service over the existing processed datasets."""

    def __init__(
        self,
        agricultural_data: pd.DataFrame | None = None,
        *,
        processed_directory: Path | None = None,
    ) -> None:
        directory = processed_directory or ROOT / "processed"
        self._data = (
            agricultural_data.copy(deep=True)
            if agricultural_data is not None
            else pd.read_csv(directory / "agricultural_data.csv")
        )
        self._processed_directory = directory
        scenario_path = directory / "scenario_2025_2026" / "agricultural_data.csv"
        self._scenario_data = (
            pd.read_csv(scenario_path)
            if agricultural_data is None and scenario_path.exists()
            else self._data.copy(deep=True)
        )
        self._validate_agricultural_data()
        self._first_year = int(self._data["year"].min())
        self._latest_year = int(self._data["year"].max())
        self._scenario_latest_year = int(self._scenario_data["year"].max())
        self._backtests: dict[str, dict[str, Any]] = {}
        self._integrated_enabled = agricultural_data is None
        self._integrated_forecasts: pd.DataFrame | None = None
        self._recommendation_forecasts: pd.DataFrame | None = None
        self._group_forecast_cache: dict[tuple[str, ...], dict[str, Any]] = {}
        self._integrated_crops: set[str] | None = None

    def _integrated_data(self) -> pd.DataFrame:
        if self._integrated_forecasts is None:
            self._integrated_forecasts = self._recommendation_data()
        return self._integrated_forecasts

    def _recommendation_data(self) -> pd.DataFrame:
        """Load the integrated forecast file requested for governorate ranking display."""
        if self._recommendation_forecasts is None:
            path = self._processed_directory / "integrated_crop_forecasts_2025_2027.csv"
            self._recommendation_forecasts = pd.read_csv(path, low_memory=False)
        return self._recommendation_forecasts

    def _integrated_forecast_row(
        self,
        year: int,
        *,
        crop: str | None = None,
        governorate: str | None = None,
        season: str | None = None,
    ) -> dict[str, Any] | None:
        if not self._integrated_enabled or year not in INTEGRATED_FORECAST_YEARS:
            return None
        frame = self._integrated_data()
        selected = frame.loc[
            frame["year"].eq(year)
            & frame["record_origin"].isin(("model_forecast", "unavailable"))
        ]
        for column, value in (
            ("crop_normalized", crop),
            ("gov_normalized", governorate),
            ("season_normalized", season),
        ):
            if value is not None:
                selected = selected.loc[selected[column].eq(value)]
        if selected.empty:
            return None
        return selected.iloc[0].to_dict()

    def _group_adaptive_forecast(
        self,
        crop: str,
        governorate: str,
        season: str,
        target: str,
        forecast_year: int,
    ) -> dict[str, Any] | None:
        factor = _factor_name_for_service("agriculture", target)
        return self._scoped_adaptive_forecast(
            factor,
            crop=crop,
            governorate=governorate,
            season=season,
            forecast_year=forecast_year,
            target_name=target,
        )

    def _scoped_adaptive_forecast(
        self,
        factor: str,
        *,
        crop: str | None = None,
        governorate: str | None = None,
        season: str | None = None,
        forecast_year: int,
        target_name: str | None = None,
    ) -> dict[str, Any] | None:
        """Forecast any integrated factor at its native scope with a Persistence baseline."""
        prefix = factor.split("__", 1)[0]
        scope_by_prefix = {
            "agriculture": ("crop_normalized", "gov_normalized", "season_normalized"),
            "crop_water": ("crop_normalized", "season_normalized"),
            "consumption": ("crop_normalized",),
            "trade": ("crop_normalized",),
            "governorate_water": ("gov_normalized", "season_normalized"),
            "climate": ("gov_normalized",),
            "national": (),
        }
        scope_columns = scope_by_prefix.get(prefix, ())
        scope_values = {
            "crop_normalized": crop,
            "gov_normalized": governorate,
            "season_normalized": season,
        }
        applied_scope = tuple((column, scope_values[column]) for column in scope_columns if scope_values[column] is not None)
        target = target_name or factor
        key = (factor, *(item for pair in applied_scope for item in pair))
        selected = self._group_forecast_cache.get(key)
        if selected is None:
            frame = self._integrated_data()
            imputed_column = f"imputed__{factor}"
            group = frame.loc[
                frame["record_origin"].eq("observed") & frame["year"].le(self._latest_year)
            ].copy()
            for column, value in applied_scope:
                group = group.loc[group[column].eq(value)]
            if factor not in group:
                self._group_forecast_cache[key] = {}
                return None

            values = pd.to_numeric(group[factor], errors="coerce")
            valid = values.notna() & np.isfinite(values)
            if imputed_column in group:
                valid &= ~group[imputed_column].fillna(False).astype(bool)
            if factor == "agriculture__yield":
                valid &= (
                    pd.to_numeric(group["agriculture__area"], errors="coerce").gt(0)
                    & pd.to_numeric(group["agriculture__production"], errors="coerce").gt(0)
                    & values.gt(0)
                )
            history = pd.DataFrame({"year": group.loc[valid, "year"].astype(int), target: values.loc[valid].astype(float)})
            # Shared-scope factors are repeated across panel rows; collapse to one value per source year.
            if prefix != "agriculture":
                history = history.groupby("year", as_index=False)[target].mean()
            history = history.sort_values("year").drop_duplicates("year", keep="last")
            if history.empty or (prefix == "agriculture" and int(history["year"].max()) != self._latest_year):
                self._group_forecast_cache[key] = {}
                return None
            models = ("Persistence", "Median3", "DampedTrend", "LogTrend")
            folds: dict[str, list[tuple[float, float]]] = {model: [] for model in models}
            eligible_years = [
                int(year) for year in history["year"].tolist()
                if int((history["year"] < year).sum()) >= 8
            ][-5:]
            for test_year in eligible_years:
                prior = history.loc[history["year"].lt(test_year)]
                actual_row = history.loc[history["year"].eq(test_year)]
                if prior.empty or actual_row.empty:
                    continue
                actual = float(actual_row.iloc[-1][target])
                for model in models:
                    if model == "Persistence":
                        prediction = float(prior.iloc[-1][target])
                    elif model == "LogTrend":
                        log_prior = prior.loc[pd.to_numeric(prior[target], errors="coerce").gt(0)]
                        if len(log_prior) < 2:
                            continue
                        slope, intercept = np.polyfit(
                            log_prior["year"].to_numpy(dtype=float),
                            np.log(log_prior[target].to_numpy(dtype=float)),
                            1,
                        )
                        prediction = float(np.exp(intercept + slope * test_year))
                    else:
                        prediction = _predict(prior, target, model, test_year)
                    if np.isfinite(prediction) and prediction >= 0:
                        folds[model].append((actual, float(prediction)))

            def metrics(points: list[tuple[float, float]]) -> dict[str, Any]:
                if not points:
                    return {"count": 0, "wape_fraction": None, "mae": None, "rmse": None}
                actuals = np.asarray([actual for actual, _ in points], dtype=float)
                predictions = np.asarray([prediction for _, prediction in points], dtype=float)
                errors = np.abs(actuals - predictions)
                denominator = float(np.abs(actuals).sum())
                return {
                    "count": len(points),
                    "wape_fraction": float(errors.sum() / denominator) if denominator else None,
                    "mae": float(errors.mean()),
                    "rmse": float(np.sqrt(np.mean((actuals - predictions) ** 2))),
                }

            model_metrics = {model: metrics(points) for model, points in folds.items()}
            supported = [model for model in models if model_metrics[model]["count"] >= 3]
            selected_model = min(
                supported,
                key=lambda model: (
                    model_metrics[model]["wape_fraction"]
                    if model_metrics[model]["wape_fraction"] is not None else float("inf"),
                    model_metrics[model]["mae"] if model_metrics[model]["mae"] is not None else float("inf"),
                    models.index(model),
                ),
                default=None,
            )
            selection_rule = "Lowest-WAPE supported method; Persistence is retained as a benchmark. A varying nonnegative trend path is preferred to provide year-specific estimates."
            if selected_model is not None:
                variation_tolerance = max(abs(float(history.iloc[-1][target])) * 1e-9, 1e-9)
                damped_path = [
                    _predict(history, target, "DampedTrend", year)
                    for year in INTEGRATED_FORECAST_YEARS
                ]
                log_history = history.loc[history[target].gt(0)]
                if len(log_history) >= 2:
                    log_slope, log_intercept = np.polyfit(
                        log_history["year"].to_numpy(dtype=float),
                        np.log(log_history[target].to_numpy(dtype=float)),
                        1,
                    )
                    log_path = [float(np.exp(log_intercept + log_slope * year)) for year in INTEGRATED_FORECAST_YEARS]
                else:
                    log_path = []
                damped_valid = "DampedTrend" in supported and all(np.isfinite(value) and value >= 0 for value in damped_path)
                damped_varies = damped_valid and np.ptp(damped_path) > variation_tolerance
                log_varies = (
                    "LogTrend" in supported
                    and len(log_path) == len(INTEGRATED_FORECAST_YEARS)
                    and all(np.isfinite(value) and value >= 0 for value in log_path)
                    and np.ptp(log_path) > variation_tolerance
                )
                if damped_varies:
                    selected_model = "DampedTrend"
                elif log_varies:
                    selected_model = "LogTrend"
            selected = {
                "history": history,
                "model": selected_model,
                "selection_rule": selection_rule,
                "metrics": model_metrics,
                "evaluation_count": model_metrics[selected_model]["count"] if selected_model else 0,
            }
            self._group_forecast_cache[key] = selected

        history = selected.get("history")
        model = selected.get("model")
        if history is None or history.empty or model is None:
            return None
        if model == "Persistence":
            value = float(history.iloc[-1][target])
        elif model == "LogTrend":
            log_history = history.loc[history[target].gt(0)]
            slope, intercept = np.polyfit(
                log_history["year"].to_numpy(dtype=float),
                np.log(log_history[target].to_numpy(dtype=float)),
                1,
            )
            value = float(np.exp(intercept + slope * forecast_year))
        else:
            value = _predict(history, target, model, forecast_year)
        if not np.isfinite(value) or value < 0:
            return None
        return {
            "value": float(value),
            "model": model,
            "selection_rule": selected["selection_rule"],
            "metrics": selected["metrics"],
            "evaluation_count": selected["evaluation_count"],
            "history_count": int(len(history)),
            "latest_observed_year": int(history["year"].max()),
        }

    def _integrated_series_forecasts(
        self,
        factor: str,
        *,
        crop: str | None = None,
        governorate: str | None = None,
        season: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not self._integrated_enabled:
            return {}
        results: dict[str, dict[str, Any]] = {}
        for year in INTEGRATED_FORECAST_YEARS:
            row = self._integrated_forecast_row(year, crop=crop, governorate=governorate, season=season)
            local_forecast = self._scoped_adaptive_forecast(
                factor,
                crop=crop,
                governorate=governorate,
                season=season,
                forecast_year=year,
            ) if row is not None else None
            available = local_forecast is not None
            method = local_forecast["model"] if local_forecast else None
            selected_metrics = local_forecast["metrics"].get(method, {}) if local_forecast and method else {}
            results[str(year)] = {
                "value": local_forecast["value"] if available else None,
                "status": "available" if available else "unavailable",
                "method": method,
                "strategy": method,
                "record_origin": "model_forecast" if available else "unavailable",
                "forecast_horizon": year - local_forecast["latest_observed_year"] if local_forecast else None,
                "latest_observed_year": local_forecast["latest_observed_year"] if local_forecast else None,
                "evaluation_wape_fraction": selected_metrics.get("wape_fraction"),
                "evaluation_mae": selected_metrics.get("mae"),
                "evaluation_rmse": selected_metrics.get("rmse"),
                "evaluation_observation_count": local_forecast["evaluation_count"] if local_forecast else 0,
                "selection_explanation": local_forecast["selection_rule"] if local_forecast else None,
            }
        return results

    def governorate_crop_recommendations(
        self,
        governorate: str,
        *,
        forecast_year: int | None = None,
        start_year: int | None = None,
        end_year: int | None = None,
        season: str | None = None,
    ) -> dict[str, Any]:
        if not self._integrated_enabled:
            raise ForecastInputError("Governorate crop recommendations require the integrated forecast dataset.")
        if governorate not in set(self._data["gov_normalized"].dropna().astype(str)):
            raise ForecastInputError(f"Unknown governorate: {governorate!r}.")
        if forecast_year is not None and (start_year is not None or end_year is not None):
            raise ForecastInputError("Choose either forecast_year or a start_year/end_year range, not both.")
        single_year = forecast_year is not None
        if forecast_year is not None:
            start_year = end_year = forecast_year
        elif start_year is None or end_year is None:
            raise ForecastInputError("Choose a forecast_year or provide both start_year and end_year.")
        if start_year < self._first_year or end_year > max(INTEGRATED_FORECAST_YEARS):
            raise ForecastInputError(
                f"Years must be between {self._first_year} and {max(INTEGRATED_FORECAST_YEARS)}."
            )
        if start_year > end_year:
            raise ForecastInputError("start_year must be less than or equal to end_year.")
        if season is not None and season not in set(self._data["season_normalized"].dropna().astype(str)):
            raise ForecastInputError(f"Unknown season: {season!r}.")

        selected_years = tuple(range(start_year, end_year + 1))
        future_years = tuple(year for year in selected_years if year > self._latest_year)
        frame = self._recommendation_data()
        source_mask = (
            (frame["record_origin"].eq("observed") & frame["year"].le(self._latest_year))
            | (frame["record_origin"].eq("model_forecast") & frame["year"].gt(self._latest_year))
        )
        selected = frame.loc[
            source_mask
            & frame["year"].isin(selected_years)
            & frame["gov_normalized"].eq(governorate)
        ].copy()
        if season is not None:
            selected = selected.loc[selected["season_normalized"].eq(season)]
        for row_index, forecast_row in selected.loc[
            selected["record_origin"].eq("model_forecast")
        ].iterrows():
            crop_name = str(forecast_row["crop_normalized"])
            governorate_name = str(forecast_row["gov_normalized"])
            season_name = str(forecast_row["season_normalized"])
            forecast_year_value = int(forecast_row["year"])
            for target in FORECAST_TARGETS:
                forecast = self._group_adaptive_forecast(
                    crop_name,
                    governorate_name,
                    season_name,
                    target,
                    forecast_year_value,
                )
                factor = _factor_name_for_service("agriculture", target)
                if forecast is not None:
                    selected.at[row_index, factor] = forecast["value"]
                    method_column = f"forecast_method__{factor}"
                    if method_column in selected:
                        selected.at[row_index, method_column] = forecast["model"]
            water_forecast = self._scoped_adaptive_forecast(
                "crop_water__water_consumption",
                crop=crop_name,
                season=season_name,
                forecast_year=forecast_year_value,
            )
            if water_forecast is not None:
                selected.at[row_index, "crop_water__water_consumption"] = water_forecast["value"]
        if selected.empty:
            raise ForecastInputError(
                f"No crop data are available for {governorate!r} in {start_year}-{end_year}."
            )

        common_crops = set(self.crops_with_records_in_all_crop_tables())
        production_factor = "agriculture__production"
        area_factor = "agriculture__area"
        yield_factor = "agriculture__yield"
        production_imputed = f"imputed__{production_factor}"
        area_imputed = f"imputed__{area_factor}"
        yield_imputed = f"imputed__{yield_factor}"
        forecasts = selected.loc[selected["crop_normalized"].isin(common_crops)]
        if forecasts.empty:
            raise ForecastInputError(
                "No crops with data in all required source tables are available for this governorate and period."
            )
        observed = frame.loc[
            frame["record_origin"].eq("observed")
            & frame["year"].le(self._latest_year)
            & frame["gov_normalized"].eq(governorate)
            & ~frame[production_imputed].fillna(True).astype(bool)
        ]
        if season is not None:
            observed = observed.loc[observed["season_normalized"].eq(season)]
        history_year_count = max(1, self._latest_year - self._first_year + 1)
        candidate_records: list[dict[str, Any]] = []
        for crop, crop_period in forecasts.groupby("crop_normalized", sort=True):
            forecast_rows = crop_period.loc[crop_period["year"].gt(self._latest_year)]
            if future_years and set(forecast_rows["year"].astype(int)) != set(future_years):
                continue

            history = observed.loc[observed["crop_normalized"].eq(crop)]
            annual_history_production = history.groupby("year")[production_factor].sum(min_count=1).dropna()
            mean_production = (
                float(annual_history_production.mean()) if not annual_history_production.empty else None
            )
            production_cv = None
            if len(annual_history_production) >= 2 and mean_production is not None and mean_production > 0:
                production_cv = float(annual_history_production.std(ddof=1) / mean_production)

            historical_period_rows = crop_period.loc[crop_period["record_origin"].eq("observed")].copy()
            forecast_period_rows = crop_period.loc[crop_period["record_origin"].eq("model_forecast")].copy()
            valid_production = pd.concat([
                historical_period_rows.loc[~historical_period_rows[production_imputed].fillna(True).astype(bool)],
                forecast_period_rows,
            ])
            valid_area = pd.concat([
                historical_period_rows.loc[~historical_period_rows[area_imputed].fillna(True).astype(bool)],
                forecast_period_rows,
            ])
            annual_production = pd.to_numeric(valid_production[production_factor], errors="coerce").groupby(valid_production["year"]).sum(min_count=1).dropna()
            annual_area = pd.to_numeric(valid_area[area_factor], errors="coerce").groupby(valid_area["year"]).sum(min_count=1).dropna()
            if annual_production.empty:
                continue
            period_production = float(annual_production.mean())
            period_area = float(annual_area.mean()) if not annual_area.empty else None

            valid_yield = pd.concat([
                historical_period_rows.loc[
                    ~historical_period_rows[yield_imputed].fillna(True).astype(bool)
                    & pd.to_numeric(historical_period_rows[area_factor], errors="coerce").gt(0)
                    & pd.to_numeric(historical_period_rows[yield_factor], errors="coerce").gt(0)
                ],
                forecast_period_rows.loc[
                    pd.to_numeric(forecast_period_rows[area_factor], errors="coerce").gt(0)
                    & pd.to_numeric(forecast_period_rows[yield_factor], errors="coerce").gt(0)
                ],
            ])
            yield_area = pd.to_numeric(valid_yield[area_factor], errors="coerce")
            period_yield = pd.to_numeric(valid_yield[yield_factor], errors="coerce")
            projected_yield = (
                float((period_yield * yield_area).sum() / yield_area.sum())
                if not yield_area.empty and yield_area.sum() > 0 else None
            )
            if projected_yield is None:
                continue

            water_factor = "crop_water__water_consumption"
            water_imputed = f"imputed__{water_factor}"
            water_rows = forecast_rows.loc[forecast_rows["year"].isin(future_years)].copy()
            if water_factor in water_rows:
                water_values = pd.to_numeric(water_rows[water_factor], errors="coerce")
                valid_water = water_values.notna() & np.isfinite(water_values) & water_values.gt(0)
                if water_imputed in water_rows:
                    valid_water &= ~water_rows[water_imputed].fillna(True).astype(bool)
                annual_water = (
                    water_rows.loc[valid_water, ["year", water_factor]]
                    .drop_duplicates("year")
                    .groupby("year")[water_factor]
                    .mean()
                )
                projected_water = float(annual_water.mean()) if not annual_water.empty else None
            else:
                projected_water = None
            water_efficiency = (
                period_production / projected_water
                if projected_water is not None and projected_water > 0 else None
            )

            methods = sorted(
                str(value)
                for value in forecast_rows[f"forecast_method__{production_factor}"].dropna().unique()
            ) if not forecast_rows.empty else []
            imputation_columns = [
                f"forecast_input_imputed__{production_factor}",
                f"forecast_input_imputed__{area_factor}",
                f"forecast_input_imputed__{yield_factor}",
            ]
            forecast_imputed = (
                bool(forecast_rows[imputation_columns].fillna(False).astype(bool).any(axis=None))
                if not forecast_rows.empty else False
            )
            candidate_records.append({
                "crop": str(crop),
                "forecast_production": period_production,
                "forecast_yield": projected_yield,
                "forecast_area": period_area,
                "forecast_water_consumption": projected_water,
                "water_output_ratio": water_efficiency,
                "forecast_years": list(future_years) if future_years else list(selected_years),
                "seasons_included": sorted(crop_period["season_normalized"].astype(str).unique()),
                "forecast_methods": methods,
                "forecast_input_imputed": forecast_imputed,
                "historical_observed_years": int(annual_history_production.size),
                "historical_year_coverage": float(min(annual_history_production.size / history_year_count, 1.0)),
                "historical_mean_production": mean_production,
                "historical_production_cv": production_cv,
            })

        if not candidate_records:
            raise ForecastInputError(
                f"No complete crop records are available for {governorate!r} in {start_year}-{end_year}."
            )

        candidates = pd.DataFrame(candidate_records)
        production_percentile = candidates["forecast_production"].rank(pct=True)
        yield_percentile = candidates["forecast_yield"].rank(pct=True)
        stability_percentile = candidates["historical_production_cv"].rank(
            ascending=False,
            pct=True,
        ).fillna(0.5)
        coverage_percentile = candidates["historical_year_coverage"].rank(pct=True)
        water_percentile = (
            candidates["water_output_ratio"].rank(pct=True).fillna(0.5)
            if candidates["water_output_ratio"].notna().any()
            else pd.Series(0.5, index=candidates.index)
        )
        candidates["production_score"] = production_percentile * 100
        candidates["yield_score"] = yield_percentile * 100
        candidates["stability_score"] = stability_percentile * 100
        candidates["coverage_score"] = coverage_percentile * 100
        candidates["water_score"] = water_percentile * 100
        candidates["cost_data_available"] = False
        candidates["comparison_score"] = (
            production_percentile * 35
            + yield_percentile * 20
            + stability_percentile * 15
            + coverage_percentile * 10
            + water_percentile * 20
        )
        ranked = candidates.sort_values(
            ["comparison_score", "forecast_production", "forecast_yield"],
            ascending=[False, False, False],
            kind="stable",
        ).head(5)
        recommendations = [
            {
                **record,
                "rank": rank,
                "comparison_score": float(record["comparison_score"]),
                "score_components": {
                    "production_percentile": float(record["production_score"]),
                    "yield_percentile": float(record["yield_score"]),
                    "historical_stability_percentile": float(record["stability_score"]),
                    "historical_coverage_percentile": float(record["coverage_score"]),
                    "water_efficiency_percentile": float(record["water_score"]),
                },
            }
            for rank, record in enumerate(ranked.to_dict(orient="records"), start=1)
        ]

        return {
            "scenario": "governorate_crop_recommendations",
            "governorate": governorate,
            "season": season,
            "forecast_year": start_year if single_year else None,
            "start_year": start_year,
            "end_year": end_year,
            "forecast_years": list(future_years),
            "historical_cutoff_year": self._latest_year,
            "source_file": "processed/integrated_crop_forecasts_2025_2027.csv",
            "common_crop_count": len(common_crops),
            "candidate_count": len(candidates),
            "ranking_is_certified_suitability": False,
            "cost_data_available": False,
            "land_capacity_data_available": False,
            "recommendation_objective": "Rank expected output, yield, history coverage, stability and source water-output ratio; no crop cost or unused land capacity source is available.",
            "ranking_weights": {
                "forecast_production_percentile": 35,
                "forecast_yield_percentile": 20,
                "historical_production_stability_percentile": 15,
                "historical_year_coverage_percentile": 10,
                "water_output_ratio_percentile": 20,
            },
            "production_aggregation": "Average annual production over the selected years; years without records are not treated as zero.",
            "yield_aggregation": "Area-weighted yield across available observations and recorded seasons.",
            "recommendations": recommendations,
        }

    def crops_with_records_in_all_crop_tables(self) -> list[str]:
        """Return exact crop categories present with values in every crop-level table."""
        if self._integrated_crops is not None:
            return sorted(self._integrated_crops)
        source_specs = (
            ("crop_water_data.csv", "crop_normalized", ("water_consumption",)),
            ("crop_consumption_data.csv", "crop_normalized", ("avg_per_capita",)),
            ("crop_trade_data.csv", "crop_normalized", ("imports", "exports", "imports_value", "exports_value")),
        )
        available_sets = [set(self._data["crop_normalized"].dropna().astype(str))]
        for file_name, crop_column, value_columns in source_specs:
            path = self._processed_directory / file_name
            frame = pd.read_csv(path)
            if crop_column not in frame or not set(value_columns).issubset(frame.columns):
                self._integrated_crops = set()
                return []
            has_value = frame[list(value_columns)].notna().any(axis=1)
            available_sets.append(set(frame.loc[has_value, crop_column].dropna().astype(str)))
        self._integrated_crops = set.intersection(*available_sets)
        return sorted(self._integrated_crops)

    def _validate_agricultural_data(self) -> None:
        required = {*GROUP_KEYS, "year", "crop", "gov", "season", "area", "production", "yield"}
        missing = sorted(required - set(self._data.columns))
        if missing:
            raise ValueError(f"Processed agricultural data is missing columns: {missing}")
        if self._data.empty:
            raise ValueError("Processed agricultural data contains no rows.")
        if self._data[list(GROUP_KEYS) + ["year"]].isna().any(axis=None):
            raise ValueError("Forecast group keys and year must not be missing.")
        if self._data.duplicated([*GROUP_KEYS, "year"]).any():
            raise ValueError("Duplicate crop-governorate-season-year rows are not supported.")
        for target in FORECAST_TARGETS:
            if not pd.api.types.is_numeric_dtype(self._data[target]):
                raise ValueError(f"Forecast target {target!r} must be numeric.")

    def _backtest(self, target: str) -> dict[str, Any]:
        if target not in self._backtests:
            self._backtests[target] = rolling_origin_backtest(
                self._data,
                target,
                GROUP_KEYS,
                evaluation_years=tuple(range(2018, 2024)),
                minimum_history_years=8,
            )
        return self._backtests[target]

    @staticmethod
    def _observed_agricultural_history(group: pd.DataFrame, cutoff_year: int) -> list[dict[str, Any]]:
        columns = ["year", "crop", "gov", "season", "area", "production", "yield"]
        columns += [column for column in ("record_origin", "scenario_method") if column in group]
        rows: list[dict[str, Any]] = []
        for record in group.loc[group["year"].le(cutoff_year), columns].sort_values("year").to_dict(orient="records"):
            item = {key: _python_value(value) for key, value in record.items()}
            item["status"] = "simulated" if item.get("record_origin") == "scenario_estimate" else "observed"
            rows.append(item)
        return rows

    def _forecast_indicator(
        self,
        group: pd.DataFrame,
        *,
        target: str,
        forecast_year: int,
    ) -> dict[str, Any]:
        source_group = group.loc[group.get("record_origin", pd.Series("observed", index=group.index)).eq("observed")]
        history = _valid_history(group.loc[group["year"].lt(forecast_year)], target)
        years = sorted(int(year) for year in history["year"].unique())
        actual_history = _valid_history(source_group.loc[source_group["year"].lt(forecast_year)], target)
        actual_years = sorted(int(year) for year in actual_history["year"].unique())
        latest_year = actual_years[-1] if actual_years else None
        latest_value = float(actual_history.iloc[-1][target]) if actual_years else None
        cutoff = latest_year
        backtest = self._backtest(target)
        selected_model = backtest["selected_model"]
        model = str(selected_model) if selected_model else None
        status = "available" if model else "unavailable"
        reasons: list[str] = []
        forecast_value: float | None = None
        direct_match = group.loc[group["year"].eq(forecast_year)] if forecast_year in SCENARIO_YEARS else group.iloc[0:0]

        if not direct_match.empty and direct_match.iloc[-1].get("record_origin") == "scenario_estimate":
            forecast_value = float(direct_match.iloc[-1][target])
            model = "Scenario estimate"
        elif not years:
            status = "unavailable"
            reasons.append("No valid observed values exist for this exact group.")
        elif len(actual_years) < 8:
            status = "ineligible"
            reasons.append("At least eight distinct valid years strictly before the forecast year are required.")
        elif latest_year is None or latest_year < self._latest_year - 1:
            status = "ineligible"
            reasons.append(
                f"The latest valid observation is {latest_year}; this group needs a more recent recorded year to estimate the outlook."
            )
        elif model is None:
            status = "unavailable"
            reasons.append("No alternative method has enough historical evaluation evidence for this estimate.")
        else:
            forecast_value = _predict(history, target, model, forecast_year)
            if not np.isfinite(forecast_value) or forecast_value < 0:
                status = "unavailable"
                reasons.append("The selected model produced a non-finite or negative result; no clipping was applied.")
                forecast_value = None

        warnings = [
            "Source units are undocumented; the numeric forecast is in the source field's unverified scale."
        ]
        if forecast_year in SCENARIO_YEARS and latest_year is not None and forecast_year > latest_year:
            warnings.append(f"{forecast_year} is a generated scenario estimate based on source history through {self._latest_year}; it is not an observed value.")
        elif forecast_year >= 2027:
            warnings.append(f"This extrapolation extends the recorded source history through {self._latest_year}; future accuracy is not established for this horizon.")
        if self._latest_year == 2024:
            warnings.append("2024 coverage is partial at dataset level; absent group-year rows remain unknown, not zero.")
        if latest_year is not None and latest_year < self._latest_year:
            warnings.append(f"This crop group uses its latest recorded value from {latest_year}; no value is assumed for the missing year {self._latest_year}.")
        if forecast_value is not None and (not np.isfinite(forecast_value) or forecast_value < 0):
            forecast_value = None
            status = "unavailable"
            reasons.append("The generated or selected estimate was invalid; no value is shown.")
        if forecast_value is not None and status == "available" and model != "Scenario estimate":
            warnings.append("Estimate extends the available history; original source records remain unchanged.")
        if status != "available":
            warnings.extend(reasons)

        selected_metrics = backtest["model_metrics"].get(str(selected_model), {}) if selected_model else {}
        return {
            "target": target,
            "value": forecast_value,
            "status": status,
            "unit": None,
            "unit_status": "undocumented",
            "data_scope": "Exact crop-governorate-season annual group",
            "source_dataset": "processed/agricultural_data.csv",
            "forecast_year": forecast_year,
            "historical_cutoff_year": cutoff,
            "model": model if status == "available" else None,
            "record_origin": "scenario_estimate" if model == "Scenario estimate" else "model_forecast",
            "eligibility": {
                "minimum_valid_historical_years": 8,
                "distinct_valid_historical_years": len(actual_years),
                "latest_valid_observed_year": latest_year,
                "latest_valid_observed_value": latest_value,
                "validity_rule": YIELD_VALIDITY_RULE if target == "yield" else "Recorded numeric target, including observed zero values",
                "strictly_before_forecast_year": True,
            },
            "backtest": {
                "selected_model": str(selected_model) if selected_model else "",
                "selection_rule": backtest["selection_rule"],
                "evaluation_years": backtest["evaluation_years"],
                "prediction_count": backtest["prediction_count"],
                "group_count": backtest["group_count"],
                "selected_model_metrics": selected_metrics,
                "model_metrics": {name: metrics for name, metrics in backtest["model_metrics"].items() if name != "Persistence"},
                "prediction_interval": None,
                "interval_status": "unsupported",
            },
            "warnings": warnings,
            "limitations": [
                "Historical rolling-origin performance is not a guarantee of future accuracy.",
                "No calibrated prediction interval is supported by this evaluation.",
            ],
        }

    @staticmethod
    def _clean_record(record: dict[str, Any]) -> dict[str, Any]:
        return {key: _python_value(value) for key, value in record.items()}

    def _crop_water(self, crop: str, season: str) -> dict[str, Any]:
        path = self._processed_directory / "crop_water_data.csv"
        data = pd.read_csv(path)
        if "record_origin" not in data: data["record_origin"] = "observed"
        selected = data.loc[
            data["crop_normalized"].eq(crop) & data["season_normalized"].eq(season)
        ].sort_values("year")
        reference_series = selected.empty
        if reference_series:
            # For crops absent from the water file, expose a clearly labeled
            # cross-crop reference so the page can still use the available data.
            # If the selected agricultural season is absent from the water file
            # (for example, Perennial), use all recorded crop-season categories.
            reference_source = data.loc[data["season_normalized"].eq(season)]
            if reference_source.empty:
                reference_source = data
            selected = (
                reference_source
                .groupby("year", as_index=False)
                .agg(
                    water_consumption=("water_consumption", "mean"),
                    record_origin=("record_origin", lambda values: "scenario_estimate" if values.eq("scenario_estimate").any() else "observed"),
                )
                .sort_values("year")
            )
        records = [
            {
                "year": int(row.year),
                "value": _python_value(row.water_consumption),
                "record_origin": getattr(row, "record_origin", "observed"),
                "status": "missing" if pd.isna(row.water_consumption) else "simulated" if getattr(row, "record_origin", "observed") == "scenario_estimate" else "observed",
                "crop": str(getattr(row, "crop", "Cross-crop reference")),
                "season": str(getattr(row, "season", season)),
            }
            for row in selected.itertuples(index=False)
        ]
        source_agriculture = (
            self._data.loc[
                self._data["crop_normalized"].eq(crop)
                & self._data["season_normalized"].eq(season)
            ]
            .groupby("year", as_index=False)
            .agg(area=("area", "sum"), production=("production", "sum"))
        )
        scenario_agriculture = (
            self._scenario_data.loc[
                self._scenario_data["crop_normalized"].eq(crop)
                & self._scenario_data["season_normalized"].eq(season)
            ]
            .groupby("year", as_index=False)
            .agg(area=("area", "sum"), production=("production", "sum"))
            .sort_values("year")
        )
        agricultural_history = {
            int(row["year"]): {
                "area": float(row["area"]),
                "production": float(row["production"]),
            }
            for row in source_agriculture.to_dict(orient="records")
        }
        future_agricultural_history = {
            int(row["year"]): {
                "area": float(row["area"]),
                "production": float(row["production"]),
            }
            for row in scenario_agriculture.loc[
                scenario_agriculture["year"].ge(2025)
            ].to_dict(orient="records")
        }
        latest_driver_rows = scenario_agriculture.tail(2).to_dict(orient="records")
        if len(latest_driver_rows) == 2:
            earlier_driver, latest_driver = latest_driver_rows
            year_delta = int(latest_driver["year"]) - int(earlier_driver["year"])
            if year_delta > 0:
                for driver_year in range(int(latest_driver["year"]) + 1, max(OUTLOOK_YEARS)):
                    years_after_latest = driver_year - int(latest_driver["year"])
                    future_agricultural_history[driver_year] = {
                        "area": float(latest_driver["area"])
                        + (float(latest_driver["area"]) - float(earlier_driver["area"]))
                        / year_delta
                        * years_after_latest,
                        "production": float(latest_driver["production"])
                        + (float(latest_driver["production"]) - float(earlier_driver["production"]))
                        / year_delta
                        * years_after_latest,
                    }
        forecasts, forecast_reason = _series_forecast(
            records,
            agricultural_history=agricultural_history,
            future_agricultural_history=future_agricultural_history,
        )
        response = _series_response(
            name="Crop water consumption reference" if reference_series else "Crop water consumption",
            scope="National reference average across recorded crop-season categories; not crop-specific or governorate-specific" if reference_series else "National crop-season-year; not governorate-specific",
            source="processed/crop_water_data.csv",
            unit_status="undocumented",
            rows=records,
            unavailable_reason="No exact crop and season category match exists in the crop-water source.",
            forecasts_by_year=forecasts,
            forecast_reason=forecast_reason,
        )
        integrated_forecasts = self._integrated_series_forecasts(
            "crop_water__water_consumption",
            crop=crop,
            season=season,
        )
        if integrated_forecasts:
            response.update(
                forecasts_by_year=integrated_forecasts,
                forecast_status="available" if any(item["status"] == "available" for item in integrated_forecasts.values()) else "unavailable",
                forecast_reason="Factor-specific adaptive forecasts are generated from the integrated crop dataset.",
            )
        return response | {
            "crop_specific": not reference_series,
            "governorate_specific": False,
            "reference_series": reference_series,
            "interpretation_limit": "The source meaning and unit are undocumented; these are historical source values, not water requirements or an efficiency measure.",
        }

    def _governorate_water(self, governorate: str | None, season: str) -> dict[str, Any]:
        path = self._processed_directory / "governorate_water_data.csv"
        data = pd.read_csv(path)
        if "record_origin" not in data: data["record_origin"] = "observed"
        selected = data.loc[data["season_normalized"].eq(season)]
        if governorate is not None:
            selected = selected.loc[selected["gov_normalized"].eq(governorate)]
        selected = selected.sort_values(["water_source_normalized", "year"])
        if governorate is None and not selected.empty:
            selected = selected.groupby(
                ["year", "water_source_normalized"],
                as_index=False,
                sort=True,
            ).agg(
                water_consumption=("water_consumption", "mean"),
                record_origin=(
                    "record_origin",
                    lambda values: "scenario_estimate" if values.eq("scenario_estimate").any() else "observed",
                ),
                gov=("gov", lambda values: "Egypt"),
                season=("season", "first"),
            )
        records = [
            {
                "year": int(row.year),
                "value": _python_value(row.water_consumption),
                "record_origin": getattr(row, "record_origin", "observed"),
                "status": "missing" if pd.isna(row.water_consumption) else "simulated" if getattr(row, "record_origin", "observed") == "scenario_estimate" else "observed",
                "governorate": str(row.gov),
                "water_source": str(row.water_source_normalized),
                "season": str(row.season),
            }
            for row in selected.itertuples(index=False)
        ]
        sources = sorted(selected["water_source_normalized"].astype(str).unique())
        forecasts_by_source: dict[str, dict[str, dict[str, Any]]] = {}
        reasons: list[str] = []
        for source in sources:
            source_rows = [row for row in records if row["water_source"] == source]
            source_forecasts, reason = _series_forecast(source_rows)
            forecasts_by_source[source] = source_forecasts
            if reason:
                reasons.append(f"{source}: {reason}")
        response = _series_response(
            name="Mean governorate water consumption" if governorate is None else "Governorate water consumption",
            scope=(
                "Average across governorates by season and water source; not crop-specific"
                if governorate is None
                else "Governorate-season-year, separated by water source; not crop-specific"
            ),
            source="processed/governorate_water_data.csv",
            unit_status="undocumented",
            rows=records,
            value_columns=("value", "water_source"),
            unavailable_reason=(
                "No governorate-water records exist for this season."
                if governorate is None
                else "No exact governorate and season combination exists in the governorate-water source."
            ),
            forecasts_by_source=forecasts_by_source,
            forecast_reason=" ".join(reasons) if reasons else None,
        )
        if self._integrated_enabled:
            integrated_by_source = {
                source: self._integrated_series_forecasts(
                    _factor_name_for_service("governorate_water", source),
                    governorate=governorate,
                    season=season,
                )
                for source in sources
            }
            if integrated_by_source:
                forecasts_by_source = integrated_by_source
                response.update(
                    forecasts_by_year=_series_mean_forecasts(integrated_by_source),
                    forecasts_by_source=integrated_by_source,
                    forecast_status="available" if any(
                        item["status"] == "available"
                        for source_forecasts in integrated_by_source.values()
                        for item in source_forecasts.values()
                    ) else "unavailable",
                    forecast_reason="Governorate water factors use adaptive forecasts from the integrated crop dataset.",
                )
        return response | {
            "crop_specific": False,
            "governorate_specific": governorate is not None,
            "water_sources_kept_separate": True,
            "available_sources": sources,
            "interpretation_limit": (
                "This is an unweighted average across governorates for the selected season, separated by water source; it is not crop-specific. Its unit is undocumented."
                if governorate is None
                else "The series is for this governorate and season, separated by water source; it is not crop-specific. Its unit is undocumented."
            ),
        }

    def _national_series(
        self,
        *,
        crop: str,
        file_name: str,
        value_column: str,
        display_name: str,
        source_name: str,
        interpretation_limit: str,
    ) -> dict[str, Any]:
        path = self._processed_directory / file_name
        data = pd.read_csv(path)
        if "record_origin" not in data: data["record_origin"] = "observed"
        selected = data.loc[data["crop_normalized"].eq(crop)].sort_values("year")
        records = [
            {
                "year": int(row.year),
                "value": _python_value(getattr(row, value_column)),
                "record_origin": getattr(row, "record_origin", "observed"),
                "status": "missing" if pd.isna(getattr(row, value_column)) else "simulated" if getattr(row, "record_origin", "observed") == "scenario_estimate" else "observed",
                "crop": str(row.crop),
            }
            for row in selected.itertuples(index=False)
        ]
        forecasts, forecast_reason = _series_forecast(records)
        response = _series_response(
            name=display_name,
            scope="National crop-year",
            source=source_name,
            unit_status="undocumented",
            rows=records,
            unavailable_reason="No exact crop category match exists; crop names are not merged or distributed.",
            forecasts_by_year=forecasts,
            forecast_reason=forecast_reason,
        )
        integrated_forecasts = self._integrated_series_forecasts(
            _factor_name_for_service("consumption" if file_name == "crop_consumption_data.csv" else "trade", value_column),
            crop=crop,
        )
        if integrated_forecasts:
            response.update(
                forecasts_by_year=integrated_forecasts,
                forecast_status="available" if any(item["status"] == "available" for item in integrated_forecasts.values()) else "unavailable",
                forecast_reason="Crop-level factors use adaptive forecasts from the integrated dataset.",
            )
        return response | {
            "crop_specific": True,
            "governorate_specific": False,
            "interpretation_limit": interpretation_limit,
        }

    def _aggregate_context(self, file_name: str, governorate: str | None = None) -> dict[str, Any]:
        path = self._processed_directory / file_name
        data = pd.read_csv(path)
        if governorate is not None and "governorate_normalized" in data:
            data = data.loc[data["governorate_normalized"].eq(governorate)]
        data = data.loc[data["year"].le(self._latest_year)]
        if data.empty:
            return {"records": [], "value_columns": [], "status": "unavailable", "forecast_status": "unavailable"}
        numeric_columns = [column for column in data.select_dtypes(include=[np.number]).columns if column not in {"year", "month"}]
        rows = []
        for year, group in data.groupby("year", sort=True):
            values = {column: _python_value(group[column].mean()) for column in numeric_columns}
            rows.append({"year": int(year), "values": values, "status": "observed", "record_origin": "observed", "row_count": int(len(group))})

        prefix = "climate" if file_name == "climate_data.csv" else "national"
        for year in INTEGRATED_FORECAST_YEARS:
            forecast_row = self._integrated_forecast_row(year, governorate=governorate)
            if forecast_row is None:
                continue
            values: dict[str, Any] = {}
            forecast_details: dict[str, dict[str, Any]] = {}
            for column in numeric_columns:
                factor = _factor_name_for_service(prefix, column)
                forecast = self._scoped_adaptive_forecast(
                    factor,
                    governorate=governorate,
                    forecast_year=year,
                )
                is_available = forecast is not None
                strategy = forecast["model"] if forecast else None
                selected_metrics = forecast["metrics"].get(strategy, {}) if forecast and strategy else {}
                values[column] = forecast["value"] if is_available else None
                forecast_details[column] = {
                    "value": forecast["value"] if is_available else None,
                    "status": "available" if is_available else "unavailable",
                    "method": strategy,
                    "strategy": strategy,
                    "record_origin": "model_forecast" if is_available else "unavailable",
                    "forecast_horizon": year - forecast["latest_observed_year"] if forecast else None,
                    "latest_observed_year": forecast["latest_observed_year"] if forecast else None,
                    "evaluation_wape_fraction": selected_metrics.get("wape_fraction"),
                    "evaluation_mae": selected_metrics.get("mae"),
                    "evaluation_rmse": selected_metrics.get("rmse"),
                    "evaluation_observation_count": forecast["evaluation_count"] if forecast else 0,
                    "selection_explanation": forecast["selection_rule"] if forecast else None,
                }
            is_forecast_available = any(detail["status"] == "available" for detail in forecast_details.values())
            rows.append({
                "year": year,
                "values": values,
                "status": "simulated" if is_forecast_available else "unavailable",
                "record_origin": "model_forecast" if is_forecast_available else "unavailable",
                "row_count": 1,
                "forecast_details": forecast_details,
            })
        return {
            "records": rows,
            "value_columns": numeric_columns,
            "status": "observed" if any(row["status"] == "observed" for row in rows) else "simulated",
            "forecast_status": "available" if any(row["status"] == "simulated" for row in rows) else "unavailable",
        }

    def _countrywide_outlook(
        self,
        crop: str,
        season: str,
        forecast_year: int,
    ) -> dict[str, Any]:
        if not self._integrated_enabled:
            raise ForecastInputError("Country-wide outlook requires the integrated forecast dataset.")

        source_group = self._data.loc[
            self._data["crop_normalized"].eq(crop)
            & self._data["season_normalized"].eq(season)
        ].sort_values("year")
        if source_group.empty:
            raise ForecastInputError("No exact crop-season records exist across the country.")

        governorates = sorted(source_group["gov_normalized"].dropna().astype(str).unique())
        if not governorates:
            raise ForecastInputError("No governorate records exist for this crop and season.")
        reference = governorates[0]
        base = self.outlook(crop, reference, season, forecast_year)

        history = (
            source_group.groupby("year", as_index=False)
            .agg(
                area=("area", lambda values: values.sum(min_count=1)),
                production=("production", lambda values: values.sum(min_count=1)),
            )
            .sort_values("year")
        )
        history["yield"] = np.where(
            history["area"].gt(0) & history["production"].ge(0),
            history["production"] / history["area"],
            np.nan,
        )
        cutoff = self._latest_year
        expected_governorates = int(
            source_group.loc[source_group["year"].eq(cutoff), "gov_normalized"].nunique()
        )
        if expected_governorates == 0:
            expected_governorates = len(governorates)

        scope_forecasts: dict[str, dict[str, Any]] = {}
        coverage_by_year: dict[str, dict[str, int]] = {}
        for year in INTEGRATED_FORECAST_YEARS:
            regional_values: list[tuple[str, float, float, dict[str, Any], dict[str, Any]]] = []
            for governorate in governorates:
                integrated_row = self._integrated_forecast_row(
                    year,
                    crop=crop,
                    governorate=governorate,
                    season=season,
                )
                if integrated_row is None or integrated_row.get("record_origin") != "model_forecast":
                    continue
                production = self._group_adaptive_forecast(
                    crop, governorate, season, "production", year
                )
                area = self._group_adaptive_forecast(
                    crop, governorate, season, "area", year
                )
                if (
                    production is None
                    or area is None
                    or production["latest_observed_year"] != cutoff
                    or area["latest_observed_year"] != cutoff
                ):
                    continue
                regional_values.append((governorate, production["value"], area["value"], production, area))

            total_production = sum(item[1] for item in regional_values)
            total_area = sum(item[2] for item in regional_values)
            national_yield = total_production / total_area if total_area > 0 else None
            coverage_by_year[str(year)] = {
                "available_governorates": len(regional_values),
                "source_governorates": expected_governorates,
            }
            methods = sorted({
                result["model"]
                for item in regional_values
                for result in item[3:5]
                if result.get("model")
            })
            method_summary = ", ".join(methods) if methods else "no supported regional method"
            totals = {
                "production": total_production if regional_values else None,
                "area": total_area if regional_values else None,
                "yield": national_yield,
            }
            year_forecasts: dict[str, Any] = {}
            for target, value in totals.items():
                indicator = deepcopy(base["forecasts_by_year"][str(year)][target])
                historical_values = history.loc[
                    history["year"].lt(year)
                    & history[target].notna()
                    & (history[target].gt(0) if target == "yield" else True),
                    ["year", target],
                ]
                latest_observed = (
                    historical_values.iloc[-1]
                    if not historical_values.empty
                    else None
                )
                status = "available" if value is not None and np.isfinite(value) else "unavailable"
                indicator.update(
                    value=float(value) if status == "available" else None,
                    status=status,
                    unit=None,
                    unit_status="undocumented",
                    data_scope="Egypt-wide crop-season total aggregated from available governorate forecasts",
                    source_dataset="processed/integrated_crop_forecasts_2025_2027.csv",
                    forecast_year=year,
                    historical_cutoff_year=cutoff,
                    model="Sum of governorate forecasts" if target != "yield" else "National production / area",
                    forecast_strategy=None,
                    forecast_horizon=year - cutoff,
                    latest_observed_year=int(latest_observed["year"]) if latest_observed is not None else None,
                    evaluation_wape_fraction=None,
                    evaluation_mae=None,
                    evaluation_rmse=None,
                    evaluation_observation_count=0,
                    historical_observations_used=int(historical_values["year"].nunique()),
                    selection_explanation=(
                        f"Aggregated {len(regional_values)} governorate forecasts using {method_summary}. "
                        "Country-level accuracy has not been separately backtested."
                    ),
                    record_origin="model_forecast" if status == "available" else "unavailable",
                    eligibility={
                        "minimum_valid_historical_years": 8,
                        "distinct_valid_historical_years": int(historical_values["year"].nunique()),
                        "latest_valid_observed_year": int(latest_observed["year"]) if latest_observed is not None else None,
                        "latest_valid_observed_value": (
                            float(latest_observed[target]) if latest_observed is not None else None
                        ),
                        "validity_rule": (
                            "National yield is total forecast production divided by total forecast area."
                            if target == "yield"
                            else "Sum of available numeric governorate forecasts."
                        ),
                        "strictly_before_forecast_year": True,
                    },
                    backtest={
                        "selected_model": "",
                        "selection_rule": "Country-level aggregate accuracy has not been separately evaluated.",
                        "evaluation_years": [],
                        "prediction_count": 0,
                        "group_count": 0,
                        "selected_model_metrics": {
                            "count": 0,
                            "mae": None,
                            "rmse": None,
                            "r2": None,
                            "wape_fraction": None,
                            "mape_positive_fraction": None,
                            "mape_positive_count": 0,
                        },
                        "model_metrics": {},
                        "prediction_interval": None,
                        "interval_status": "unsupported",
                    },
                    warnings=[
                        "Source units are undocumented; the numeric forecast uses the source fields' unverified scale.",
                        (
                            f"The total includes forecasts from {len(regional_values)} of "
                            f"{expected_governorates} governorates with source records; unsupported groups are omitted, not treated as zero."
                        ),
                    ],
                    limitations=[
                        "Country-level aggregate accuracy has not been separately backtested.",
                        "Governorate forecasts without a supported value are excluded from totals, not assumed to be zero.",
                        "No calibrated prediction interval is supported.",
                    ],
                )
                year_forecasts[target] = indicator
            scope_forecasts[str(year)] = year_forecasts

        result = deepcopy(base)
        source_governorate_names = sorted(source_group["gov"].dropna().astype(str).unique())
        result.update(
            governorate=None,
            geographic_scope="egypt",
            countrywide_forecast_coverage=coverage_by_year,
            source_categories={
                **base["source_categories"],
                "governorate": source_governorate_names,
            },
            forecasting_scope_warning=(
                "Production and area sum the supported governorate forecasts for this crop and season. "
                "Yield is total production divided by total area; national aggregate accuracy has not been separately backtested."
            ),
            forecasts_by_year=scope_forecasts,
            forecasts=scope_forecasts[str(forecast_year)],
            agricultural_history=[
                {
                    "year": int(row["year"]),
                    "crop": str(source_group["crop"].iloc[0]),
                    "gov": "Egypt",
                    "season": str(source_group["season"].iloc[0]),
                    "area": _python_value(row["area"]),
                    "production": _python_value(row["production"]),
                    "yield": _python_value(row["yield"]),
                    "status": "observed",
                    "record_origin": "observed",
                }
                for row in history.to_dict(orient="records")
            ],
            historical_context={
                **base["historical_context"],
                "governorate_water": self._governorate_water(None, season),
                "climate": {
                    **self._aggregate_context("climate_data.csv"),
                    "forecast_status": "available",
                    "reason": "Climate values are annual averages across available governorates; they are contextual and not crop- or season-specific.",
                    "source_dataset": "processed/climate_data.csv",
                },
            },
            limitations=[
                *base["limitations"],
                "The Egypt-wide forecast sums supported governorate-level forecasts; unsupported groups are excluded, not treated as zero.",
                "Forecast accuracy has not been separately backtested for the country-level aggregate.",
            ],
        )
        return result

    def outlook(
        self,
        crop: str,
        governorate: str | None,
        season: str,
        forecast_year: int,
    ) -> dict[str, Any]:
        if not isinstance(forecast_year, int) or isinstance(forecast_year, bool):
            raise ForecastInputError("forecast_year must be an integer.")
        if forecast_year not in OUTLOOK_YEARS:
            raise ForecastInputError(
                f"forecast_year must be between {OUTLOOK_YEARS[0]} and {OUTLOOK_YEARS[-1]}."
            )
        for column, value, label in (
            ("crop_normalized", crop, "crop"),
            ("season_normalized", season, "season"),
        ):
            if value not in set(self._data[column].astype(str)):
                raise ForecastInputError(f"Unknown {label}: {value!r}.")
        if governorate is not None and governorate not in set(self._data["gov_normalized"].astype(str)):
            raise ForecastInputError(f"Unknown governorate: {governorate!r}.")
        if self._integrated_enabled:
            if self._integrated_crops is None:
                self._integrated_crops = set(self.crops_with_records_in_all_crop_tables())
            if crop not in self._integrated_crops:
                raise ForecastInputError("This crop does not have values across all crop-level datasets required by the integrated forecast.")
        if governorate is None:
            return self._countrywide_outlook(crop, season, forecast_year)

        source_group = self._data.loc[
            self._data["crop_normalized"].eq(crop)
            & self._data["gov_normalized"].eq(governorate)
            & self._data["season_normalized"].eq(season)
        ].sort_values("year")
        scenario_source = self._processed_directory / "scenario_2025_2026" / "agricultural_data.csv"
        scenario_frame = pd.read_csv(scenario_source) if scenario_source.exists() and self._scenario_data is self._data else self._scenario_data
        group = scenario_frame.loc[
            scenario_frame["crop_normalized"].eq(crop)
            & scenario_frame["gov_normalized"].eq(governorate)
            & scenario_frame["season_normalized"].eq(season)
        ].sort_values("year")
        if group.empty:
            raise ForecastInputError("No exact crop-governorate-season records exist.")
        source_crops = sorted(source_group["crop"].astype(str).unique())
        source_governorates = sorted(source_group["gov"].astype(str).unique())
        source_seasons = sorted(source_group["season"].astype(str).unique())
        cutoff = self._latest_year
        def forecast_indicator(year: int, target: str) -> dict[str, Any]:
            indicator = self._forecast_indicator(group, target=target, forecast_year=year)
            integrated_row = self._integrated_forecast_row(
                year,
                crop=crop,
                governorate=governorate,
                season=season,
            )
            factor = _factor_name_for_service("agriculture", target)
            if self._integrated_enabled:
                local_forecast = self._group_adaptive_forecast(crop, governorate, season, target, year)
                eligible = (
                    integrated_row is not None
                    and integrated_row.get("record_origin") == "model_forecast"
                    and indicator["eligibility"]["latest_valid_observed_year"] == cutoff
                )
                selected_model = local_forecast.get("model") if local_forecast else None
                selected_metrics = (
                    local_forecast["metrics"].get(selected_model, {})
                    if local_forecast and selected_model else {}
                )
                available = eligible and local_forecast is not None
                value = local_forecast["value"] if available else None
                method = str(selected_model) if selected_model else None
                evaluation_metrics = {
                    name: local_forecast["metrics"][name]
                    for name in ("Persistence", "Median3", "DampedTrend")
                } if local_forecast else {}
                explanation = (
                    f"Persistence is evaluated as the latest recorded value. {method} was selected using {local_forecast['selection_rule']} The comparison uses {local_forecast['evaluation_count']} chronological tests for this exact crop, governorate, and season."
                    if local_forecast and method else
                    "This group does not have enough unfilled historical records to support a forecast."
                )
                indicator["backtest"] = {
                    **indicator["backtest"],
                    "selected_model": method,
                    "selection_rule": local_forecast["selection_rule"] if local_forecast else "No supported group-level comparison is available.",
                    "model_metrics": evaluation_metrics,
                    "selected_model_metrics": selected_metrics,
                    "prediction_count": local_forecast["evaluation_count"] if local_forecast else 0,
                    "group_count": 1 if local_forecast else 0,
                }
                indicator.update(
                    value=float(value) if available else None,
                    status="available" if available else "unavailable",
                    model=method,
                    forecast_strategy=method,
                    forecast_horizon=year - self._latest_year,
                    evaluation_wape_fraction=selected_metrics.get("wape_fraction"),
                    evaluation_mae=selected_metrics.get("mae"),
                    evaluation_rmse=selected_metrics.get("rmse"),
                    evaluation_observation_count=local_forecast["evaluation_count"] if local_forecast else 0,
                    historical_observations_used=indicator["eligibility"]["distinct_valid_historical_years"],
                    selection_explanation=str(explanation),
                    record_origin=integrated_row.get("record_origin", "unavailable") if integrated_row else "unavailable",
                    warnings=[
                        warning for warning in indicator["warnings"]
                        if "scenario" not in warning.lower() and "extrapolation" not in warning.lower()
                    ] + ([f"{method} was selected using chronological tests for this exact crop, governorate, season, and indicator; Persistence was included as a baseline."] if method else []),
                )
            return indicator

        forecast_table = {
            str(year): {
                target: forecast_indicator(year, target)
                for target in FORECAST_TARGETS
            }
            for year in OUTLOOK_YEARS
        }
        return {
            "scenario": "multi_dimensional_crop_outlook",
            "crop": crop,
            "governorate": governorate,
            "geographic_scope": "governorate",
            "season": season,
            "source_categories": {
                "crop": source_crops,
                "governorate": source_governorates,
                "season": source_seasons,
            },
            "data_period": {
                "first_year": self._first_year,
                "latest_year": self._latest_year,
                "historical_cutoff_year": cutoff,
                "forecast_year": forecast_year,
                "forecast_years": [year for year in OUTLOOK_YEARS if year <= forecast_year],
                "source_file": "processed/integrated_crop_forecasts_2025_2027.csv",
                "supported_horizon": "Forecast records are available through 2027 in the selected integrated dataset",
                "later_horizons_status": "unavailable_after_available_data",
            },
            "forecasting_scope_warning": "This outlook displays the forecast records available in the selected integrated dataset through 2027.",
            "forecasts_by_year": forecast_table,
            "forecasts": {
                target: forecast_indicator(forecast_year, target)
                for target in FORECAST_TARGETS
            },
            "agricultural_history": self._observed_agricultural_history(group, self._latest_year),
            "historical_context": {
                "crop_water": self._crop_water(crop, season),
                "governorate_water": self._governorate_water(governorate, season),
                "national_per_capita": self._national_series(
                    crop=crop,
                    file_name="crop_consumption_data.csv",
                    value_column="avg_per_capita",
                    display_name="avg_per_capita",
                    source_name="processed/crop_consumption_data.csv",
                    interpretation_limit="The field name suggests a per-capita average, but its definition, unit, and population basis are undocumented.",
                ),
                "national_trade": {
                    "imports": self._national_series(
                        crop=crop,
                        file_name="crop_trade_data.csv",
                        value_column="imports",
                        display_name="Imports quantity field",
                        source_name="processed/crop_trade_data.csv",
                        interpretation_limit="Trade records are national; quantity units and reporting definition are undocumented.",
                    ),
                    "exports": self._national_series(
                        crop=crop,
                        file_name="crop_trade_data.csv",
                        value_column="exports",
                        display_name="Exports quantity field",
                        source_name="processed/crop_trade_data.csv",
                        interpretation_limit="Trade records are national; quantity units and reporting definition are undocumented.",
                    ),
                    "imports_value": self._national_series(
                        crop=crop,
                        file_name="crop_trade_data.csv",
                        value_column="imports_value",
                        display_name="Imports value field",
                        source_name="processed/crop_trade_data.csv",
                        interpretation_limit="Trade records are national; currency and valuation basis are undocumented.",
                    ),
                    "exports_value": self._national_series(
                        crop=crop,
                        file_name="crop_trade_data.csv",
                        value_column="exports_value",
                        display_name="Exports value field",
                        source_name="processed/crop_trade_data.csv",
                        interpretation_limit="Trade records are national; currency and valuation basis are undocumented.",
                    ),
                },
                "climate": {
                    **self._aggregate_context("climate_data.csv", governorate),
                    "forecast_status": "available",
                    "reason": "Monthly climate factors are summarized by governorate and year, then forecast independently as shared context; they are not crop- or season-specific.",
                    "source_dataset": "processed/climate_data.csv",
                },
                "national_indicators": {
                    **self._aggregate_context("national_data.csv"),
                    "reason": "National indicators are forecast independently as shared year-level context; they are not crop- or governorate-specific.",
                    "source_dataset": "processed/national_data.csv",
                },
            },
            "limitations": [
                "Production, area, yield, water, consumption, and trade units are undocumented in the available project sources.",
                "Missing factor values are imputed by scope-aware forward fill, expanding historical medians, and an overall historical median fallback; imputation flags are saved in the integrated output.",
                "Factor-specific methods are selected by historical rolling-origin WAPE; Persistence is retained only as an offline benchmark, and this does not establish accuracy on future years.",
                "No prediction interval or probability of agricultural success is reported.",
                "Production from area multiplied by yield is not substituted for the direct production forecast.",
                "Historical water, consumption, and trade values are not forecasts and are not a verified supply-demand balance.",
            ],
        }
