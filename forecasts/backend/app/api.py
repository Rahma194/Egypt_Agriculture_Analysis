from __future__ import annotations

import logging
import math
import os
import re
import uuid
from collections.abc import Mapping
from typing import Any

import numpy as np
from flask import Flask, Response, jsonify, request

from .forecasting import CropOutlookService, ForecastInputError
from .recommendations import (
    HistoricalRecommendationEngine,
    RecommendationInputError,
    RecommendationNoDataError,
)


DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)
YEAR_PATTERN = re.compile(r"-?\d+\Z")


class APIParameterError(ValueError):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"Unsupported JSON response value: {type(value).__name__}")


def _query_integer(name: str, *, required: bool = False) -> int | None:
    raw = request.args.get(name)
    if raw is None:
        if required:
            raise APIParameterError(name, f"{name} is required.")
        return None
    if not YEAR_PATTERN.fullmatch(raw):
        raise APIParameterError(name, f"{name} must be an integer.")
    return int(raw)


def _error_payload(code: str, message: str, *, field: str | None = None) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "field": field,
            "request_id": str(uuid.uuid4()),
        }
    }


def create_app(
    engine: HistoricalRecommendationEngine | None = None,
    allowed_origins: tuple[str, ...] | None = None,
    forecast_service: CropOutlookService | None = None,
) -> Flask:
    recommendation_engine = engine if engine is not None else HistoricalRecommendationEngine()
    crop_outlook_service = forecast_service if forecast_service is not None else CropOutlookService()
    origins = allowed_origins
    if origins is None:
        configured = os.environ.get("CORS_ALLOWED_ORIGINS")
        origins = tuple(
            origin.strip()
            for origin in configured.split(",")
            if origin.strip()
        ) if configured is not None else DEFAULT_CORS_ORIGINS

    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    @app.after_request
    def apply_cors(response: Response) -> Response:
        origin = request.headers.get("Origin")
        if origin is not None:
            response.vary.add("Origin")
            if origin in origins:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
                response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    @app.errorhandler(APIParameterError)
    def handle_parameter_error(error: APIParameterError) -> tuple[Response, int]:
        return jsonify(_error_payload("invalid_parameter", str(error), field=error.field)), 400

    @app.errorhandler(RecommendationInputError)
    def handle_input_error(error: RecommendationInputError) -> tuple[Response, int]:
        return jsonify(_error_payload("invalid_parameter", str(error))), 400

    @app.errorhandler(RecommendationNoDataError)
    def handle_no_data(error: RecommendationNoDataError) -> tuple[Response, int]:
        return jsonify(_error_payload("no_matching_data", str(error))), 404

    @app.errorhandler(ForecastInputError)
    def handle_forecast_input_error(error: ForecastInputError) -> tuple[Response, int]:
        return jsonify(_error_payload("invalid_forecast_request", str(error))), 400

    @app.errorhandler(404)
    def handle_not_found(_error: Any) -> tuple[Response, int]:
        return jsonify(_error_payload("not_found", "The requested API resource does not exist.")), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(_error: Any) -> tuple[Response, int]:
        return jsonify(_error_payload("method_not_allowed", "This API resource only supports GET requests.")), 405

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception) -> tuple[Response, int]:
        app.logger.exception("Unhandled API error", exc_info=error)
        return jsonify(_error_payload("internal_error", "The service could not complete this request.")), 500

    def json_response(payload: Any) -> Response:
        return jsonify(_json_safe(payload))

    @app.get("/api/v1/health")
    def health() -> Response:
        summary = recommendation_engine.dataset_summary()
        return json_response({
            "status": "ok",
            "dataset_available": True,
            "dataset_period": {
                "first_year": summary["first_year"],
                "latest_year": summary["latest_year"],
            },
        })

    @app.get("/api/v1/metadata")
    def metadata() -> Response:
        summary = recommendation_engine.dataset_summary()
        return json_response({
            "api_version": "v1",
            "dataset": {
                "name": "processed agricultural panel",
                "period": {
                    "first_year": summary["first_year"],
                    "latest_year": summary["latest_year"],
                    "years": [item["year"] for item in recommendation_engine.annual_record_counts()],
                },
                "summary": summary,
                "annual_record_counts": recommendation_engine.annual_record_counts(),
                "crops": list(recommendation_engine.crops),
                "outlook_crops": crop_outlook_service.crops_with_records_in_all_crop_tables(),
                "governorates": list(recommendation_engine.governorates),
                "seasons": list(recommendation_engine.seasons),
                "seasons_by_crop": recommendation_engine.seasons_by_crop(),
            },
        })

    @app.get("/api/v1/governorates/<governorate>/crops")
    def governorate_crops(governorate: str) -> Response:
        return json_response(recommendation_engine.governorate_to_crops(
            governorate,
            season=request.args.get("season"),
            start_year=_query_integer("start_year"),
            end_year=_query_integer("end_year"),
            sort_by=request.args.get("sort_by", "production"),
        ))

    @app.get("/api/v1/governorates/<governorate>/crop-recommendations")
    def governorate_crop_recommendations(governorate: str) -> Response:
        forecast_year = _query_integer("forecast_year")
        return json_response(crop_outlook_service.governorate_crop_recommendations(
            governorate,
            forecast_year=forecast_year,
            start_year=_query_integer("start_year"),
            end_year=_query_integer("end_year"),
            season=request.args.get("season"),
        ))

    @app.get("/api/v1/crops/<crop>/governorates")
    def crop_governorates(crop: str) -> Response:
        return json_response(recommendation_engine.crop_to_governorates(
            crop,
            season=request.args.get("season"),
            start_year=_query_integer("start_year"),
            end_year=_query_integer("end_year"),
            sort_by=request.args.get("sort_by", "weighted_yield"),
        ))

    @app.get("/api/v1/crops/<crop>/governorates/<governorate>/history")
    def crop_governorate_history(crop: str, governorate: str) -> Response:
        return json_response(recommendation_engine.crop_governorate_analysis(
            crop,
            governorate,
            season=request.args.get("season"),
            start_year=_query_integer("start_year"),
            end_year=_query_integer("end_year"),
            recent_limit=_query_integer("recent_limit") or 5,
        ))

    @app.get("/api/v1/forecasts/persistence")
    def persistence_forecast() -> Response:
        forecast_year = _query_integer("forecast_year", required=True)
        if forecast_year is None:
            raise APIParameterError("forecast_year", "forecast_year is required.")
        target = request.args.get("target", "production")
        if target not in {"production", "yield"}:
            raise APIParameterError("target", "target must be 'production' or 'yield'.")
        outlook = crop_outlook_service.outlook(
            request.args.get("crop", ""),
            request.args.get("governorate", ""),
            request.args.get("season", ""),
            forecast_year,
        )
        indicator = outlook["forecasts"][target]
        eligibility = indicator["eligibility"]
        latest_year = eligibility["latest_valid_observed_year"]
        valid = indicator["status"] == "available"
        return json_response({
            "target": target,
            "crop": outlook["crop"],
            "governorate": outlook["governorate"],
            "season": outlook["season"],
            "forecast_year": forecast_year,
            "historical_cutoff_year": indicator["historical_cutoff_year"],
            "latest_observed_value": eligibility["latest_valid_observed_value"],
            "latest_observed_year": latest_year,
            "distinct_valid_historical_years": eligibility["distinct_valid_historical_years"],
            "eligibility_status": "eligible" if valid else indicator["status"],
            "eligibility_reason": None if valid else "No supported adaptive model produced an estimate for this indicator and horizon.",
            "method_name": indicator["forecast_strategy"],
            "source_unit_status": indicator["unit_status"],
            "label": f"Adaptive {target} estimate",
            "forecast_value": indicator["value"],
            "is_forecast": valid,
            "partial_2024_coverage_warning": indicator["historical_cutoff_year"] == 2024,
            "coverage_warnings": indicator["warnings"],
            "display_status": "Adaptive estimate available." if valid else "Adaptive estimate unavailable.",
            "historical_observations": outlook["agricultural_history"],
            "forecast_strategy": indicator["forecast_strategy"],
            "forecast_horizon": indicator["forecast_horizon"],
            "evaluation_wape_fraction": indicator["evaluation_wape_fraction"],
            "evaluation_mae": indicator["evaluation_mae"],
            "evaluation_rmse": indicator["evaluation_rmse"],
            "evaluation_observation_count": indicator["evaluation_observation_count"],
            "historical_observations_used": indicator["historical_observations_used"],
            "selection_explanation": indicator["selection_explanation"],
        })

    @app.get("/api/v1/outlook")
    def crop_outlook() -> Response:
        forecast_year = _query_integer("forecast_year", required=True)
        if forecast_year is None:
            raise APIParameterError("forecast_year", "forecast_year is required.")
        return json_response(crop_outlook_service.outlook(
            request.args.get("crop", ""),
            request.args.get("governorate") or None,
            request.args.get("season", ""),
            forecast_year,
        ))

    return app


app = create_app()
