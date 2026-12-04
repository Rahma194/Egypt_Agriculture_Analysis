from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app.api import create_app
from app.forecasting import CropOutlookService
from app.forecasting.evaluation import causal_mask_backtest, rolling_origin_backtest
from app.forecasting.integrated import _impute_factors


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "processed"
GROUP_KEYS = ["crop_normalized", "gov_normalized", "season_normalized"]


def _client(service: CropOutlookService):
    app = create_app(forecast_service=service, allowed_origins=())
    app.config.update(TESTING=True)
    return app.test_client()


def test_integrated_imputation_is_numeric_scope_aware_and_does_not_use_future_years():
    panel = pd.DataFrame([
        {"crop_normalized": "Wheat", "gov_normalized": "Giza", "season_normalized": "Winter", "year": 2020, "factor": 10},
        {"crop_normalized": "Wheat", "gov_normalized": "Giza", "season_normalized": "Winter", "year": 2021, "factor": "invalid"},
        {"crop_normalized": "Wheat", "gov_normalized": "Giza", "season_normalized": "Winter", "year": 2022, "factor": 1000},
        {"crop_normalized": "Wheat", "gov_normalized": "Delta", "season_normalized": "Winter", "year": 2020, "factor": 20},
        {"crop_normalized": "Wheat", "gov_normalized": "Delta", "season_normalized": "Winter", "year": 2021, "factor": 30},
        {"crop_normalized": "Wheat", "gov_normalized": "Delta", "season_normalized": "Winter", "year": 2022, "factor": None},
        {"crop_normalized": "Rice", "gov_normalized": "Giza", "season_normalized": "Winter", "year": 2020, "factor": None},
        {"crop_normalized": "Rice", "gov_normalized": "Giza", "season_normalized": "Winter", "year": 2021, "factor": None},
        {"crop_normalized": "Rice", "gov_normalized": "Giza", "season_normalized": "Winter", "year": 2022, "factor": 10000},
    ])

    result = _impute_factors(panel, ["factor"], {"factor": GROUP_KEYS})
    values = result.set_index(["crop_normalized", "gov_normalized", "year"])["factor"]
    imputed = result.set_index(["crop_normalized", "gov_normalized", "year"])["imputed__factor"]
    counts = result.set_index(["crop_normalized", "gov_normalized", "year"])["imputed_factor_count"]

    assert values[("Wheat", "Giza", 2021)] == 10
    assert values[("Wheat", "Delta", 2022)] == 30
    assert values[("Rice", "Giza", 2020)] == 15
    assert values[("Rice", "Giza", 2021)] == 22.5
    assert bool(imputed[("Wheat", "Giza", 2021)])
    assert counts[("Wheat", "Giza", 2021)] == 1


def test_rolling_backtest_uses_only_strictly_prior_observations():
    rows = [
        {
            "crop_normalized": "Wheat",
            "gov_normalized": "Giza",
            "season_normalized": "Winter",
            "year": year,
            "production": float(year - 2000),
            "area": float(year - 2000),
            "yield": 2.0,
        }
        for year in range(2010, 2021)
    ]
    frame = pd.DataFrame(rows)
    result = rolling_origin_backtest(
        frame,
        "production",
        GROUP_KEYS,
        evaluation_years=(2018, 2019, 2020),
        minimum_history_years=8,
    )

    assert result["prediction_count"] == 3
    assert result["group_count"] == 1
    assert result["selected_model"] in {"Median3", "DampedTrend", "ETS"}
    assert result["fold_metrics"]["2018"]["Persistence"]["mae"] == 1.0
    assert result["model_metrics"]["Median3"]["count"] == 3
    assert result["selected_model"] != "Persistence"
    changed_future = frame.copy()
    changed_future.loc[changed_future["year"].gt(2018), "production"] *= 100
    first_fold = rolling_origin_backtest(
        frame, "production", GROUP_KEYS, evaluation_years=(2018,), minimum_history_years=8,
    )
    changed_fold = rolling_origin_backtest(
        changed_future, "production", GROUP_KEYS, evaluation_years=(2018,), minimum_history_years=8,
    )
    assert first_fold["model_metrics"] == changed_fold["model_metrics"]


def test_outlook_exposes_forecast_statuses_and_nonforecast_history_separately():
    client = _client(CropOutlookService())
    response = client.get(
        "/api/v1/outlook",
        query_string={
            "crop": "Wheat",
            "governorate": "Beheira",
            "season": "Winter",
            "forecast_year": "2027",
        },
    )

    assert response.status_code == 200
    payload = response.json
    assert payload["scenario"] == "multi_dimensional_crop_outlook"
    assert payload["data_period"]["latest_year"] == 2024
    assert payload["data_period"]["historical_cutoff_year"] == 2024
    assert payload["data_period"]["forecast_year"] == 2027
    assert payload["data_period"]["forecast_years"] == [2025, 2026, 2027]
    assert payload["data_period"]["source_file"] == "processed/integrated_crop_forecasts_2025_2027.csv"
    assert set(payload["forecasts_by_year"]) == {"2025", "2026", "2027"}
    assert set(payload["forecasts"]) == {"production", "area", "yield"}
    for target in ("production", "area", "yield"):
        assert payload["forecasts"][target]["status"] == "available"
        assert payload["forecasts"][target]["model"] in {"Median3", "DampedTrend", "LogTrend", "ETS", "Ridge", "XGBoost", "Persistence"}
        assert payload["forecasts"][target]["forecast_strategy"] in {
            "Median3", "DampedTrend", "LogTrend", "ETS", "Ridge", "XGBoost", "Persistence",
        }
        assert payload["forecasts"][target]["selection_explanation"]
        assert payload["forecasts"][target]["historical_observations_used"] >= 8
        assert payload["forecasts"][target]["backtest"]["prediction_interval"] is None
        assert payload["forecasts"][target]["unit_status"] == "undocumented"
    assert payload["forecasts"]["production"]["record_origin"] == "model_forecast"
    assert payload["forecasts"]["production"]["value"] == payload["forecasts_by_year"]["2027"]["production"]["value"]
    assert payload["historical_context"]["crop_water"]["forecast_status"] == "available"
    assert set(payload["historical_context"]["crop_water"]["forecasts_by_year"]) == {"2025", "2026", "2027"}
    assert set(payload["historical_context"]["national_trade"]["imports"]["forecasts_by_year"]) == {"2025", "2026", "2027"}
    assert payload["historical_context"]["governorate_water"]["water_sources_kept_separate"] is True
    assert payload["historical_context"]["climate"]["records"]
    assert payload["historical_context"]["national_indicators"]["records"]
    assert payload["forecasts_by_year"]["2025"]["production"]["record_origin"] == "model_forecast"
    assert payload["forecasts_by_year"]["2026"]["production"]["record_origin"] == "model_forecast"
    assert payload["forecasts_by_year"]["2025"]["production"]["status"] == "available"
    assert payload["forecasts_by_year"]["2026"]["production"]["status"] == "available"
    assert payload["historical_context"]["climate"]["forecast_status"] == "available"
    assert payload["historical_context"]["national_indicators"]["records"][-1]["record_origin"] == "model_forecast"
    for context_name in ("climate", "national_indicators"):
        future_records = [record for record in payload["historical_context"][context_name]["records"] if record["year"] >= 2025]
        available_details = [
            detail
            for record in future_records
            for detail in record.get("forecast_details", {}).values()
            if detail["status"] == "available"
        ]
        assert available_details
        assert all(detail["strategy"] in {"Persistence", "Median3", "DampedTrend", "LogTrend"} for detail in available_details)
    assert "through 2027" in payload["forecasting_scope_warning"]


def test_outlook_without_governorate_returns_countrywide_totals_and_weighted_yield():
    service = CropOutlookService()
    response = _client(service).get(
        "/api/v1/outlook",
        query_string={"crop": "Wheat", "season": "Winter", "forecast_year": "2027"},
    )

    assert response.status_code == 200
    payload = response.json
    assert payload["geographic_scope"] == "egypt"
    assert payload["governorate"] is None
    assert payload["countrywide_forecast_coverage"]["2027"] == {
        "available_governorates": 27,
        "source_governorates": 28,
    }

    source_group = service._data.loc[
        service._data["crop_normalized"].eq("Wheat")
        & service._data["season_normalized"].eq("Winter")
    ]
    regional_forecasts = []
    for governorate in source_group["gov_normalized"].dropna().unique():
        integrated_row = service._integrated_forecast_row(
            2027, crop="Wheat", governorate=governorate, season="Winter"
        )
        if integrated_row is None or integrated_row.get("record_origin") != "model_forecast":
            continue
        production = service._group_adaptive_forecast("Wheat", governorate, "Winter", "production", 2027)
        area = service._group_adaptive_forecast("Wheat", governorate, "Winter", "area", 2027)
        if (
            production is not None
            and area is not None
            and production["latest_observed_year"] == service._latest_year
            and area["latest_observed_year"] == service._latest_year
        ):
            regional_forecasts.append((production["value"], area["value"]))

    production_total = sum(production for production, _area in regional_forecasts)
    area_total = sum(area for _production, area in regional_forecasts)
    assert payload["forecasts"]["production"]["value"] == pytest.approx(production_total)
    assert payload["forecasts"]["area"]["value"] == pytest.approx(area_total)
    assert payload["forecasts"]["yield"]["value"] == pytest.approx(production_total / area_total)
    assert payload["forecasts"]["yield"]["backtest"]["prediction_count"] == 0
    assert payload["historical_context"]["governorate_water"]["governorate_specific"] is False
    assert "not been separately backtested" in payload["forecasting_scope_warning"]


def test_outlook_crop_choices_require_values_in_all_crop_level_tables():
    service = CropOutlookService()
    crops = service.crops_with_records_in_all_crop_tables()

    assert crops == [
        "Barley", "Beans", "Garlic", "Lentil", "Onion", "Peanuts", "Rice",
        "Sesame", "Sorghum", "Soybean", "Sugar Beet", "Sugar Cane",
        "Sunflower", "Wheat",
    ]


def test_active_integrated_forecast_uses_adaptive_methods_and_withholds_unsupported_horizons():
    result = CropOutlookService().outlook("Wheat", "Beheira", "Winter", 2027)
    entries = [result["forecasts_by_year"][str(year)]["production"] for year in range(2025, 2028)]

    assert all(entry["value"] is not None for entry in entries)
    assert all(entry["forecast_strategy"] in {"Persistence", "Median3", "DampedTrend", "LogTrend", "ETS", "Ridge", "XGBoost"} for entry in entries)
    assert all(entry["record_origin"] == "model_forecast" for entry in entries)
    integrated = pd.read_csv(PROCESSED / "integrated_crop_forecasts_2025_2027.csv", low_memory=False)
    forecast_records = integrated.loc[integrated["record_origin"].eq("model_forecast")]
    assert set(forecast_records["year"]) == {2025, 2026, 2027}
    assert set(forecast_records["forecast_method_selection_cutoff_year"]) == {2022}
    method_columns = [column for column in integrated.columns if column.startswith("forecast_method__")]
    assert len(method_columns) == 36
    assert all(
        set(forecast_records[column].dropna()).issubset(
            {"Persistence", "Median3", "DampedTrend", "LogTrend", "ETS", "Ridge", "XGBoost"}
        )
        for column in method_columns
    )
    assert len([column for column in integrated.columns if "__" in column]) >= 30

    limited_outlook = CropOutlookService().outlook("Wheat", "Beheira", "Winter", 2027)
    assert limited_outlook["data_period"]["forecast_years"] == [2025, 2026, 2027]
    assert limited_outlook["data_period"]["source_file"] == "processed/integrated_crop_forecasts_2025_2027.csv"


def test_outlook_accepts_2026_integrated_horizon():
    client = _client(CropOutlookService())
    response = client.get(
        "/api/v1/outlook",
        query_string={
            "crop": "Wheat",
            "governorate": "Beheira",
            "season": "Winter",
            "forecast_year": "2026",
        },
    )

    assert response.status_code == 200
    assert response.json["data_period"]["forecast_years"] == [2025, 2026]
    assert response.json["forecasts"]["production"]["record_origin"] == "model_forecast"


def test_group_forecast_keeps_persistence_baseline_and_uses_supported_trend_when_it_varies():
    result = CropOutlookService().outlook("Rice", "Dakahlia", "Summer", 2027)
    years = (2025, 2026, 2027)
    production = [result["forecasts_by_year"][str(year)]["production"] for year in years]
    area = [result["forecasts_by_year"][str(year)]["area"] for year in years]
    yield_values = [result["forecasts_by_year"][str(year)]["yield"] for year in years]

    assert len({entry["value"] for entry in production}) == 3
    assert len({entry["value"] for entry in area}) == 3
    assert len({entry["value"] for entry in yield_values}) == 3
    assert all(entry["forecast_strategy"] == "DampedTrend" for entry in production + area + yield_values)
    assert all("Persistence" in entry["backtest"]["model_metrics"] for entry in production + area + yield_values)
    crop_water = result["historical_context"]["crop_water"]["forecasts_by_year"]
    water_exports = [crop_water[str(year)]["value"] for year in years]
    assert len(set(water_exports)) == 3
    export_series = result["historical_context"]["national_trade"]["exports"]["forecasts_by_year"]
    export_values = [export_series[str(year)]["value"] for year in years]
    assert all(export_series[str(year)]["status"] == "available" for year in years)
    assert len(set(export_values)) == 3


def test_outlook_returns_requested_one_to_three_year_horizon():
    client = _client(CropOutlookService())
    response = client.get(
        "/api/v1/outlook",
        query_string={
            "crop": "Wheat",
            "governorate": "Beheira",
            "season": "Winter",
            "forecast_year": "2027",
        },
    )

    assert response.status_code == 200
    assert response.json["data_period"]["forecast_years"] == [2025, 2026, 2027]
    assert response.json["forecasts"]["production"]["forecast_year"] == 2027
    assert response.json["forecasts"]["production"]["value"] == response.json["forecasts_by_year"]["2027"]["production"]["value"]


def test_recent_group_without_2024_uses_latest_observation_without_filling_gap():
    data = pd.read_csv(PROCESSED / "agricultural_data.csv")
    group = next(
        group
        for _, group in data.groupby(GROUP_KEYS, sort=False)
        if group["year"].nunique() >= 8 and int(group["year"].max()) == 2023
    )
    service = CropOutlookService(data)
    result = service.outlook(
        str(group["crop_normalized"].iloc[0]),
        str(group["gov_normalized"].iloc[0]),
        str(group["season_normalized"].iloc[0]),
        2027,
    )

    assert result["forecasts"]["production"]["status"] == "available"
    assert result["forecasts"]["production"]["eligibility"]["latest_valid_observed_year"] == 2023
    assert result["forecasts"]["production"]["historical_cutoff_year"] == 2023
    assert any("no value is assumed" in warning for warning in result["forecasts"]["production"]["warnings"])


def test_recorded_zero_is_not_missing_and_yield_uses_a_positive_active_rule():
    records = []
    for year in range(2010, 2021):
        records.append({
            "crop": "Wheat",
            "gov": "Giza",
            "season": "Winter",
            "crop_normalized": "Wheat",
            "gov_normalized": "Giza",
            "season_normalized": "Winter",
            "year": year,
            "area": 10.0,
            "production": 20.0,
            "yield": 2.0,
        })
    records[-1]["production"] = 0.0
    records[-1]["yield"] = 0.0
    service = CropOutlookService(pd.DataFrame(records))
    result = service.outlook("Wheat", "Giza", "Winter", 2027)

    assert result["forecasts"]["production"]["status"] == "available"
    assert result["forecasts"]["production"]["value"] is not None
    assert result["forecasts"]["production"]["model"] != "Persistence"
    assert result["forecasts"]["yield"]["status"] == "available"
    assert result["forecasts"]["yield"]["value"] == 2.0
    assert result["agricultural_history"][-1]["production"] == 0.0
    assert result["agricultural_history"][-1]["status"] == "observed"
    assert result["forecasts"]["production"]["eligibility"]["latest_valid_observed_value"] == 0.0


def test_water_missing_values_remain_missing_and_no_imputation_is_claimed():
    service = CropOutlookService()
    series = service._crop_water("Alfalfa", "Summer")
    missing = [row for row in series["records"] if row["status"] == "missing"]

    assert len(missing) == 8
    assert all(row["value"] is None for row in missing)
    assert series["forecast_status"] == "unavailable"
    assert all(entry["status"] == "unavailable" for entry in series["forecasts_by_year"].values())

    data = pd.read_csv(PROCESSED / "crop_water_data.csv")
    backtest = causal_mask_backtest(
        data,
        ["crop_normalized", "season_normalized"],
        "water_consumption",
    )
    assert backtest["imputed_rows"] == 0
    assert backtest["metrics"]["Persistence"]["count"] > 0


def test_crop_without_exact_water_category_gets_labeled_cross_crop_reference():
    series = CropOutlookService()._crop_water("Apple", "Perennial")

    assert series["reference_series"] is True
    assert series["crop_specific"] is False
    assert "not crop-specific" in series["scope"]
    assert series["forecast_status"] == "unavailable"
    assert set(series["forecasts_by_year"]) == {"2025", "2026", "2027"}


def test_outlook_rejects_forecast_years_after_available_file_horizon():
    response = _client(CropOutlookService()).get(
        "/api/v1/outlook",
        query_string={
            "crop": "Wheat",
            "governorate": "Beheira",
            "season": "Winter",
            "forecast_year": "2028",
        },
    )

    assert response.status_code == 400
    assert "2025 and 2027" in response.json["error"]["message"]


def test_wheat_water_forecast_uses_integrated_ml_factors():
    series = CropOutlookService()._crop_water("Wheat", "Winter")
    forecast_entries = [series["forecasts_by_year"][str(year)] for year in range(2025, 2028)]
    values = [entry["value"] for entry in forecast_entries]

    assert all(entry["method"] in {"Persistence", "Median3", "DampedTrend", "LogTrend"} for entry in forecast_entries)
    assert all(entry["strategy"] in {"Persistence", "Median3", "DampedTrend", "LogTrend"} for entry in forecast_entries)
    assert all(value is not None for value in values)
    assert series["forecasts_by_year"]["2025"]["record_origin"] == "model_forecast"
