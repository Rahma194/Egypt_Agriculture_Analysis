from __future__ import annotations

import pytest

from app.api import create_app
from app.recommendations import HistoricalRecommendationEngine


@pytest.fixture(scope="module")
def client():
    app = create_app(allowed_origins=("http://127.0.0.1:5173",))
    app.config.update(TESTING=True)
    return app.test_client()


def test_health_and_metadata_use_real_engine_data(client):
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json["status"] == "ok"
    assert health.json["dataset_period"] == {"first_year": 2010, "latest_year": 2024}

    response = client.get("/api/v1/metadata")
    assert response.status_code == 200
    dataset = response.json["dataset"]
    assert dataset["summary"]["rows"] == 18998
    assert dataset["summary"]["crop_count"] == 58
    assert dataset["summary"]["governorate_count"] == 28
    assert dataset["summary"]["season_count"] == 3
    assert dataset["annual_record_counts"][-1] == {"year": 2024, "record_count": 392}
    assert "White Maize" in dataset["crops"]
    assert "Yellow Maize" in dataset["crops"]
    assert "Maize" not in dataset["crops"]
    assert dataset["seasons_by_crop"]["Wheat"] == ["Winter"]


def test_governorate_and_crop_comparison_routes_return_engine_results(client):
    governorate = client.get("/api/v1/governorates/Beheira/crops?sort_by=weighted_yield")
    assert governorate.status_code == 200
    assert governorate.json["scenario"] == "governorate_to_crops"
    assert any(row["crop"] == "Sugar Beet" for row in governorate.json["records"])

    comparison = client.get("/api/v1/crops/Rice/governorates?season=Summer&sort_by=weighted_yield")
    assert comparison.status_code == 200
    assert comparison.json["comparison_holds_crop_and_season_constant"] is True
    assert comparison.json["records"][0]["governorate"] == "Dakahlia"
    assert comparison.json["records"][0]["active_weighted_yield"]["value"] == pytest.approx(4.1486284077)


def test_governorate_crop_recommendations_support_year_and_period_and_filter_common_crops(client):
    response = client.get(
        "/api/v1/governorates/Beheira/crop-recommendations",
        query_string={"forecast_year": "2026"},
    )

    assert response.status_code == 200
    payload = response.json
    assert payload["scenario"] == "governorate_crop_recommendations"
    assert payload["forecast_year"] == 2026
    assert payload["start_year"] == payload["end_year"] == 2026
    assert payload["forecast_years"] == [2026]
    assert payload["source_file"] == "processed/integrated_crop_forecasts_2025_2027.csv"
    assert payload["ranking_is_certified_suitability"] is False
    assert payload["cost_data_available"] is False
    assert payload["land_capacity_data_available"] is False
    assert payload["ranking_weights"] == {
        "forecast_production_percentile": 35,
        "forecast_yield_percentile": 20,
        "historical_production_stability_percentile": 15,
        "historical_year_coverage_percentile": 10,
        "water_output_ratio_percentile": 20,
    }
    assert payload["common_crop_count"] == 14
    assert len(payload["recommendations"]) == min(5, payload["candidate_count"])
    assert len(payload["recommendations"]) == 5
    assert [item["rank"] for item in payload["recommendations"]] == [1, 2, 3, 4, 5]
    assert [item["comparison_score"] for item in payload["recommendations"]] == sorted(
            (item["comparison_score"] for item in payload["recommendations"]),
            reverse=True,
        )
    assert all(item["forecast_production"] is not None for item in payload["recommendations"])
    assert all(item["forecast_years"] == [2026] for item in payload["recommendations"])
    assert all(item["score_components"]["production_percentile"] is not None for item in payload["recommendations"])

    winter = client.get(
        "/api/v1/governorates/Beheira/crop-recommendations",
        query_string={"forecast_year": "2026", "season": "Winter"},
    )
    assert winter.status_code == 200
    assert winter.json["season"] == "Winter"
    assert all(item["seasons_included"] == ["Winter"] for item in winter.json["recommendations"])
    assert all("forecast_water_consumption" in item for item in winter.json["recommendations"])

    period = client.get(
        "/api/v1/governorates/Beheira/crop-recommendations",
        query_string={"start_year": "2025", "end_year": "2027"},
    )
    assert period.status_code == 200
    assert period.json["forecast_year"] is None
    assert period.json["forecast_years"] == [2025, 2026, 2027]
    assert len(period.json["recommendations"]) == 5
    assert all(item["forecast_years"] == [2025, 2026, 2027] for item in period.json["recommendations"])

    invalid = client.get(
        "/api/v1/governorates/Beheira/crop-recommendations",
        query_string={"start_year": "2027", "end_year": "2025"},
    )
    assert invalid.status_code == 400


def test_detail_route_preserves_zero_missing_and_season_separation(client):
    response = client.get(
        "/api/v1/crops/Wheat/governorates/Beheira/history?season=Winter&start_year=2020&end_year=2024"
    )
    assert response.status_code == 200
    assert response.json["seasons_kept_separate"] is True
    detail = response.json["seasons"][0]
    assert detail["season"] == "Winter"
    assert [record["year"] for record in detail["observed_history"]] == [2020, 2021, 2022, 2023, 2024]
    assert detail["metrics"]["coverage"]["partial_2024_coverage_warning"] is True
    assert detail["metrics"]["coverage"]["missing_counts"]["production"] == 0


def test_legacy_persistence_route_now_returns_adaptive_forecast(client):
    response = client.get(
        "/api/v1/forecasts/persistence",
        query_string={
            "crop": "Wheat",
            "governorate": "Beheira",
            "season": "Winter",
            "forecast_year": "2025",
            "target": "production",
        },
    )
    assert response.status_code == 200
    assert response.json["eligibility_status"] == "eligible"
    assert response.json["forecast_year"] == 2025
    assert response.json["historical_cutoff_year"] == 2024
    assert response.json["distinct_valid_historical_years"] == 15
    assert response.json["forecast_value"] is not None
    assert response.json["method_name"] in {"Median3", "DampedTrend", "ETS", "Ridge", "XGBoost"}
    assert response.json["method_name"] != "Persistence"
    assert response.json["evaluation_observation_count"] >= 8
    assert response.json["partial_2024_coverage_warning"] is True


def test_legacy_persistence_route_does_not_generate_unsupported_estimates(client):
    too_early = client.get("/api/v1/forecasts/persistence", query_string={
        "crop": "Wheat", "governorate": "Beheira", "season": "Winter", "forecast_year": "2015",
    })
    assert too_early.status_code == 400

    unsupported = client.get("/api/v1/forecasts/persistence", query_string={
        "crop": "Wheat", "governorate": "Beheira", "season": "Summer", "forecast_year": "2025",
    })
    assert unsupported.status_code == 400


def test_validation_and_no_data_errors_are_consistent_json(client):
    invalid = client.get("/api/v1/forecasts/persistence", query_string={
        "crop": "Wheat", "governorate": "Beheira", "season": "Winter", "forecast_year": "2025.5",
    })
    assert invalid.status_code == 400
    assert invalid.json["error"]["code"] == "invalid_parameter"
    assert invalid.json["error"]["field"] == "forecast_year"
    assert invalid.json["error"]["request_id"]
    assert "Traceback" not in invalid.get_data(as_text=True)

    no_rows = client.get("/api/v1/governorates/Beheira/crops?start_year=2099")
    assert no_rows.status_code == 404
    assert no_rows.json["error"]["code"] == "no_matching_data"

    unknown_route = client.get("/api/v1/does-not-exist")
    assert unknown_route.status_code == 404
    assert unknown_route.json["error"]["code"] == "not_found"


def test_cors_is_restricted_to_explicit_local_frontend_origin(client):
    allowed = client.get("/api/v1/health", headers={"Origin": "http://127.0.0.1:5173"})
    assert allowed.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:5173"
    assert "Origin" in allowed.headers["Vary"]

    denied = client.get("/api/v1/health", headers={"Origin": "https://example.invalid"})
    assert "Access-Control-Allow-Origin" not in denied.headers
    assert "Origin" in denied.headers["Vary"]


def test_engine_addition_does_not_change_existing_calculations():
    engine = HistoricalRecommendationEngine()
    counts = engine.annual_record_counts()
    assert sum(item["record_count"] for item in counts) == engine.dataset_summary()["rows"]
    assert engine.crop_governorate_analysis("Wheat", "Beheira")["seasons"][0]["metrics"]["active_weighted_yield"]["value"] == pytest.approx(2.838616055867177)
