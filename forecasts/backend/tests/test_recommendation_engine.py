from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.recommendations import (
    HistoricalRecommendationEngine,
    RecommendationDataError,
    RecommendationInputError,
    RecommendationNoDataError,
)


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "processed"


def frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    defaults = {
        "crop": "Wheat",
        "gov": "Cairo",
        "year": 2020,
        "season": "Winter",
        "area": 10.0,
        "production": 20.0,
        "yield": 2.0,
        "crop_normalized": "Wheat",
        "gov_normalized": "Cairo",
        "season_normalized": "Winter",
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def engine_for(rows: list[dict[str, object]]) -> HistoricalRecommendationEngine:
    return HistoricalRecommendationEngine(data=frame(rows))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_dataset_dimensions_and_category_separation():
    engine = HistoricalRecommendationEngine()
    summary = engine.dataset_summary()
    assert summary["rows"] == 18998
    assert summary["crop_count"] == 58
    assert summary["governorate_count"] == 28
    assert summary["season_count"] == 3
    assert (summary["first_year"], summary["latest_year"]) == (2010, 2024)
    assert summary["crop_governorate_season_groups"] == 1624
    assert summary["distinct_seasons_per_crop"] == {crop: 1 for crop in engine.crops}
    assert all(len(seasons) == 1 for seasons in engine.seasons_by_crop().values())
    assert engine.seasons_by_crop()["Wheat"] == ["Winter"]
    assert {"White Maize", "Yellow Maize"} <= set(engine.crops)
    assert "Maize" not in engine.crops
    assert summary["zero_counts"] == {"area": 4795, "production": 4852, "yield": 4884}
    assert summary["missing_counts"] == {"area": 0, "production": 0, "yield": 0}
    assert summary["partial_2024_coverage_warning"] is True
    asyut_rice = next(
        row for row in engine.crop_to_governorates("Rice", season="Summer")["records"]
        if row["governorate"] == "Asyut"
    )
    coverage = asyut_rice["coverage"]
    assert coverage["number_of_active_years"] == 3
    assert coverage["record_year_coverage_complete"] is True
    assert coverage["active_year_coverage_complete"] is False
    assert any("Positive-active observations" in warning for warning in coverage["coverage_warnings"])
    annual_counts = engine.annual_record_counts()
    assert annual_counts[-1] == {"year": 2024, "record_count": 392}
    assert all(item["record_count"] == 1624 for item in annual_counts if 2021 <= item["year"] <= 2023)


def test_reported_totals_include_zero_and_preserve_missing():
    engine = engine_for([
        {"year": 2020, "area": 10.0, "production": 20.0, "yield": 2.0},
        {"year": 2021, "area": 0.0, "production": 0.0, "yield": 0.0},
        {"year": 2022, "area": np.nan, "production": np.nan, "yield": np.nan},
    ])
    result = engine.crop_governorate_analysis("Wheat", "Cairo", season="Winter")["seasons"][0]["metrics"]
    assert result["reported_production"]["value"] == 20.0
    assert result["reported_production"]["missing_records"] == 1
    assert result["recorded_area"]["value"] == 10.0
    assert result["recorded_area"]["missing_records"] == 1
    assert result["coverage"]["zero_counts"] == {"area": 1, "production": 1, "yield": 1}
    assert result["coverage"]["missing_counts"] == {"area": 1, "production": 1, "yield": 1}


def test_weighted_yield_uses_exact_positive_filter_and_discloses_exclusions():
    engine = engine_for([
        {"year": 2020, "area": 10.0, "production": 20.0, "yield": 2.0},
        {"year": 2021, "area": 0.0, "production": 0.0, "yield": 0.0},
        {"year": 2022, "area": 20.0, "production": 30.0, "yield": 1.5},
        {"year": 2023, "area": np.nan, "production": 1.0, "yield": 1.0},
    ])
    summary = engine.crop_governorate_analysis("Wheat", "Cairo", season="Winter")["seasons"][0]["metrics"]
    metric = summary["active_weighted_yield"]
    assert metric["value"] == pytest.approx(50 / 30)
    assert metric["included_records"] == 2
    assert metric["excluded_zero_or_invalid_records"] == 1
    assert metric["missing_records"] == 1
    assert metric["filter"] == "area > 0 and production > 0 and yield > 0"


def test_all_missing_weighted_yield_is_unavailable_not_zero():
    engine = engine_for([
        {"year": 2020, "area": np.nan, "production": np.nan, "yield": np.nan},
    ])
    metric = engine.crop_governorate_analysis("Wheat", "Cairo")["seasons"][0]["metrics"]["active_weighted_yield"]
    assert metric["value"] is None
    assert metric["missing_records"] == 1


def test_year_coverage_and_recent_history_do_not_fill_missing_years():
    engine = engine_for([
        {"year": 2019},
        {"year": 2021},
        {"year": 2024},
    ])
    result = engine.crop_governorate_analysis("Wheat", "Cairo", recent_limit=2)["seasons"][0]
    coverage = result["metrics"]["coverage"]
    assert coverage["distinct_observed_years"] == [2019, 2021, 2024]
    assert coverage["first_observed_year"] == 2019
    assert coverage["latest_observed_year"] == 2024
    assert [row["year"] for row in result["metrics"]["recent_history"]] == [2024, 2021]
    assert [row["year"] for row in result["observed_history"]] == [2019, 2021, 2024]
    restricted = engine.crop_governorate_analysis(
        "Wheat", "Cairo", start_year=2019, end_year=2021
    )["seasons"][0]["metrics"]["coverage"]
    assert restricted["dataset_distinct_year_count"] == 2
    assert restricted["record_year_coverage_complete"] is True
    assert restricted["active_year_coverage_fraction"] == 1.0


def test_partial_latest_year_warning_uses_dataset_coverage_not_filtered_group_size():
    rows = [
        {"crop": "Wheat", "crop_normalized": "Wheat", "gov": "Cairo", "gov_normalized": "Cairo", "year": year}
        for year in (2020, 2021, 2024)
    ] + [
        {"crop": "Rice", "crop_normalized": "Rice", "gov": "Giza", "gov_normalized": "Giza", "year": year}
        for year in (2020, 2021, 2024)
    ]
    engine = engine_for(rows)
    assert engine.dataset_summary()["partial_2024_coverage_warning"] is False
    wheat = engine.crop_governorate_analysis("Wheat", "Cairo")["seasons"][0]["metrics"]["coverage"]
    assert wheat["total_source_rows"] == 3
    assert wheat["partial_2024_coverage_warning"] is False


def test_partial_latest_year_warning_is_derived_from_global_counts():
    engine = engine_for([
        {"crop": "Wheat", "crop_normalized": "Wheat", "gov": "Cairo", "gov_normalized": "Cairo", "year": 2020},
        {"crop": "Rice", "crop_normalized": "Rice", "gov": "Giza", "gov_normalized": "Giza", "year": 2020},
        {"crop": "Wheat", "crop_normalized": "Wheat", "gov": "Cairo", "gov_normalized": "Cairo", "year": 2021},
        {"crop": "Rice", "crop_normalized": "Rice", "gov": "Giza", "gov_normalized": "Giza", "year": 2024},
    ])
    assert engine.dataset_summary()["partial_2024_coverage_warning"] is True
    wheat = engine.crop_governorate_analysis("Wheat", "Cairo")["seasons"][0]["metrics"]["coverage"]
    assert wheat["partial_2024_coverage_warning"] is True


def test_stability_uses_annual_values_and_sample_standard_deviation():
    engine = engine_for([
        {"year": 2020, "area": 10.0, "production": 20.0, "yield": 2.0},
        {"year": 2021, "area": 0.0, "production": 0.0, "yield": 0.0},
        {"year": 2022, "area": 20.0, "production": 30.0, "yield": 1.5},
    ])
    result = engine.crop_governorate_analysis("Wheat", "Cairo")["seasons"][0]["metrics"]["stability"]
    production = result["production"]
    assert production["annual_observation_count"] == 3
    assert production["annual_mean"] == pytest.approx(50 / 3)
    assert production["sample_standard_deviation"] == pytest.approx(np.std([20, 0, 30], ddof=1))
    assert production["coefficient_of_variation"] == pytest.approx(np.std([20, 0, 30], ddof=1) / (50 / 3))

    yield_stability = result["yield"]
    assert yield_stability["annual_observation_count"] == 2
    assert yield_stability["annual_mean"] == pytest.approx(1.75)
    assert yield_stability["sample_standard_deviation"] == pytest.approx(np.std([2.0, 1.5], ddof=1))


def test_stability_unavailable_for_one_annual_observation():
    result = engine_for([{"year": 2020}]).crop_governorate_analysis("Wheat", "Cairo")["seasons"][0]["metrics"]["stability"]
    assert result["production"]["coefficient_of_variation"] is None
    assert result["production"]["unavailable_reason"] == "At least two valid annual observations are required."


def test_scenario_a_returns_only_governorate_crops_and_separate_sort():
    engine = engine_for([
        {"crop": "Wheat", "crop_normalized": "Wheat", "gov": "Cairo", "gov_normalized": "Cairo", "year": 2020, "production": 20.0},
        {"crop": "Rice", "crop_normalized": "Rice", "gov": "Cairo", "gov_normalized": "Cairo", "year": 2020, "season": "Summer", "season_normalized": "Summer", "production": 40.0},
        {"crop": "Barley", "crop_normalized": "Barley", "gov": "Giza", "gov_normalized": "Giza", "year": 2020},
    ])
    result = engine.governorate_to_crops("Cairo", sort_by="production")
    assert {row["crop"] for row in result["records"]} == {"Wheat", "Rice"}
    assert result["records"][0]["crop"] == "Rice"
    assert result["ranking_is_suitability"] is False
    assert engine.governorate_to_crops("Cairo", season="Winter")["records"][0]["crop"] == "Wheat"


def test_scenario_b_holds_crop_and_season_constant():
    engine = engine_for([
        {"year": 2020, "gov": "Cairo", "gov_normalized": "Cairo", "production": 20.0},
        {"year": 2020, "gov": "Giza", "gov_normalized": "Giza", "production": 40.0},
        {"year": 2020, "gov": "Aswan", "gov_normalized": "Aswan", "season": "Summer", "season_normalized": "Summer", "production": 50.0},
    ])
    result = engine.crop_to_governorates("Wheat", season="Winter", sort_by="production")
    assert [row["governorate"] for row in result["records"]] == ["Giza", "Cairo"]
    assert all(row["crop"] == "Wheat" and row["season"] == "Winter" for row in result["records"])
    assert result["comparison_holds_crop_and_season_constant"] is True


def test_scenario_b_requires_season_if_future_data_contains_multiple_crop_seasons():
    engine = engine_for([
        {},
        {"year": 2021, "season": "Summer", "season_normalized": "Summer"},
    ])
    with pytest.raises(RecommendationInputError, match="Specify one season"):
        engine.crop_to_governorates("Wheat")
    assert engine.crop_to_governorates("Wheat", season="Winter")["records"][0]["season"] == "Winter"


def test_scenario_c_keeps_seasons_separate_and_returns_annual_series():
    engine = engine_for([
        {"year": 2020, "production": 20.0},
        {"year": 2021, "season": "Summer", "season_normalized": "Summer", "production": 50.0},
    ])
    result = engine.crop_governorate_analysis("Wheat", "Cairo")
    assert result["seasons_kept_separate"] is True
    assert {item["season"] for item in result["seasons"]} == {"Winter", "Summer"}
    assert all(len(item["observed_history"]) == 1 for item in result["seasons"])


def test_crop_season_comparison_explicitly_unsupported():
    engine = engine_for([
        {},
        {
            "crop": "Rice", "crop_normalized": "Rice", "gov": "Giza", "gov_normalized": "Giza",
            "season": "Summer", "season_normalized": "Summer",
        },
    ])
    result = engine.compare_crop_seasons("Wheat", ["Winter", "Summer"])
    assert result["status"] == "unsupported"
    assert result["observed_seasons"] == ["Winter"]
    assert result["additional_data_required"] is True


def test_maize_categories_are_never_combined():
    engine = engine_for([
        {"crop": "Maize", "crop_normalized": "Maize"},
        {"crop": "White Maize", "crop_normalized": "White Maize"},
        {"crop": "Yellow Maize", "crop_normalized": "Yellow Maize"},
    ])
    assert set(engine.crops) == {"Maize", "White Maize", "Yellow Maize"}
    assert {row["crop"] for row in engine.governorate_to_crops("Cairo")["records"]} == set(engine.crops)


def test_unknown_inputs_invalid_ranges_and_empty_results_are_explicit():
    engine = engine_for([{}])
    with pytest.raises(RecommendationInputError, match="Unknown crop"):
        engine.crop_to_governorates("Unknown")
    with pytest.raises(RecommendationInputError, match="Unknown governorate"):
        engine.governorate_to_crops("Unknown")
    with pytest.raises(RecommendationInputError, match="Unsupported season"):
        engine.governorate_to_crops("Cairo", season="Nile")
    with pytest.raises(RecommendationInputError, match="start_year"):
        engine.crop_to_governorates("Wheat", start_year=2022, end_year=2020)
    with pytest.raises(RecommendationNoDataError, match="No historical observations"):
        engine.crop_to_governorates("Wheat", start_year=2030)


def test_sorting_uses_only_requested_metric_and_rejects_unknown_sort():
    engine = engine_for([
        {"year": 2020, "production": 20.0, "area": 10.0, "yield": 2.0},
        {"year": 2021, "crop": "Rice", "crop_normalized": "Rice", "production": 40.0, "area": 20.0, "yield": 2.0},
    ])
    result = engine.governorate_to_crops("Cairo", sort_by="production")
    assert result["records"][0]["crop"] == "Rice"
    with pytest.raises(RecommendationInputError, match="Unsupported sort_by"):
        engine.governorate_to_crops("Cairo", sort_by="suitability")


def test_forecast_requires_eight_prior_valid_years_and_excludes_future():
    rows = [{"year": year, "production": float(year - 2000)} for year in range(2010, 2019)]
    engine = engine_for(rows)
    forecast = engine.persistence_forecast("Wheat", "Cairo", "Winter", 2018, historical_cutoff_year=2017)
    assert forecast["eligibility_status"] == "eligible"
    assert forecast["distinct_valid_historical_years"] == 8
    assert forecast["latest_observed_year"] == 2017
    assert forecast["latest_observed_value"] == 17.0
    assert forecast["forecast_value"] == 17.0
    assert forecast["label"] == "Forecast — Persistence baseline."
    assert forecast["is_forecast"] is True
    assert forecast["forecast_year"] == 2018
    assert all(row["year"] < 2018 for row in forecast["historical_observations"])


def test_forecast_seven_prior_years_is_ineligible_and_does_not_fallback():
    engine = engine_for([{"year": year, "production": float(year)} for year in range(2011, 2018)])
    result = engine.persistence_forecast("Wheat", "Cairo", "Winter", 2018, historical_cutoff_year=2017)
    assert result["eligibility_status"] == "ineligible"
    assert result["forecast_value"] is None
    assert result["display_status"] == "Insufficient historical support."


def test_forecast_never_shares_history_across_groups():
    rows = [
        {"year": year, "production": float(year), "gov": "Cairo", "gov_normalized": "Cairo"}
        for year in range(2010, 2018)
    ] + [
        {"year": year, "production": 9999.0, "gov": "Giza", "gov_normalized": "Giza"}
        for year in range(2010, 2015)
    ]
    engine = engine_for(rows)
    result = engine.persistence_forecast("Wheat", "Giza", "Winter", 2015, historical_cutoff_year=2014)
    assert result["distinct_valid_historical_years"] == 5
    assert result["latest_observed_value"] == 9999.0
    assert result["forecast_value"] is None


def test_forecast_supports_zero_production_but_not_invalid_yield():
    rows = [{"year": year, "area": 0.0, "production": 0.0, "yield": 0.0} for year in range(2010, 2018)]
    engine = engine_for(rows)
    production = engine.persistence_forecast("Wheat", "Cairo", "Winter", 2018, target="production")
    yield_result = engine.persistence_forecast("Wheat", "Cairo", "Winter", 2018, target="yield")
    assert production["eligibility_status"] == "eligible"
    assert production["forecast_value"] == 0.0
    assert yield_result["eligibility_status"] == "ineligible"
    assert yield_result["latest_observed_value"] is None


def test_forecast_unknown_and_unsupported_combinations_have_clear_status():
    engine = engine_for([
        {},
        {
            "crop": "Rice", "crop_normalized": "Rice", "gov": "Giza", "gov_normalized": "Giza",
            "season": "Summer", "season_normalized": "Summer",
        },
    ])
    with pytest.raises(RecommendationInputError, match="forecast_year"):
        engine.persistence_forecast("Wheat", "Cairo", "Winter", 2024.5)
    with pytest.raises(RecommendationInputError, match="one step"):
        engine.persistence_forecast("Wheat", "Cairo", "Winter", 2024, historical_cutoff_year=2020)
    unsupported = engine.persistence_forecast("Wheat", "Cairo", "Summer", 2024)
    assert unsupported["eligibility_status"] == "unsupported"
    assert unsupported["forecast_value"] is None
    no_history = engine.persistence_forecast("Wheat", "Giza", "Winter", 2024)
    assert no_history["eligibility_status"] == "ineligible"
    assert no_history["forecast_value"] is None


def test_forecast_metadata_is_complete():
    engine = engine_for([{"year": year, "production": float(year)} for year in range(2010, 2018)])
    result = engine.persistence_forecast("Wheat", "Cairo", "Winter", 2018)
    for key in (
        "target", "crop", "governorate", "season", "forecast_year",
        "historical_cutoff_year", "latest_observed_value", "latest_observed_year",
        "distinct_valid_historical_years", "eligibility_status", "eligibility_reason",
        "method_name", "source_unit_status", "label", "forecast_value",
    ):
        assert key in result
    assert result["method_name"] == "Persistence"
    assert result["source_unit_status"] == "undocumented"
    assert result["partial_2024_coverage_warning"] is False


def test_constructor_rejects_missing_schema_and_duplicate_grain():
    with pytest.raises(RecommendationDataError, match="missing columns"):
        HistoricalRecommendationEngine(data=pd.DataFrame({"year": [2020]}))
    duplicate = frame([{"year": 2020}, {"year": 2020}])
    with pytest.raises(RecommendationDataError, match="Duplicate"):
        HistoricalRecommendationEngine(data=duplicate)


def test_engine_is_read_only_for_input_files_and_artifacts():
    paths = [
        ROOT / "Data" / "Agricultural_Data_Cleaned.csv",
        PROCESSED / "agricultural_data.csv",
        ROOT / "ml" / "artifacts" / "production" / "production_model.npz",
        ROOT / "ml" / "artifacts" / "yield" / "yield_model.npz",
    ]
    before = {path: sha256(path) for path in paths}
    engine = HistoricalRecommendationEngine()
    engine.governorate_to_crops("Beheira")
    engine.crop_to_governorates("Rice")
    engine.crop_governorate_analysis("Wheat", "Beheira")
    engine.persistence_forecast("Wheat", "Beheira", "Winter", 2024, target="production")
    assert {path: sha256(path) for path in paths} == before


def test_engine_does_not_mutate_injected_dataframe():
    data = frame([{"year": 2020}, {"year": 2021}])
    original = data.copy(deep=True)
    engine = HistoricalRecommendationEngine(data=data)
    engine.governorate_to_crops("Cairo")
    engine.persistence_forecast("Wheat", "Cairo", "Winter", 2021)
    pd.testing.assert_frame_equal(data, original)
