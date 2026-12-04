from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = ROOT / "processed" / "agricultural_data.csv"
GROUP_KEYS = ["crop_normalized", "gov_normalized", "season_normalized"]
REQUIRED_COLUMNS = {
    "crop",
    "gov",
    "year",
    "season",
    "area",
    "production",
    "yield",
    *GROUP_KEYS,
}
ACTIVE_MASK_COLUMNS = ["area", "production", "yield"]
PRODUCTION_LABEL = "Reported production — source unit undocumented."
AREA_LABEL = "Recorded area — source unit undocumented."
WEIGHTED_YIELD_LABEL = "Active weighted yield — source units are undocumented."
FORECAST_LABEL = "Forecast — Persistence baseline."


class RecommendationInputError(ValueError):
    """Raised when a caller supplies invalid category or time inputs."""


class RecommendationNoDataError(ValueError):
    """Raised when valid inputs select no observed records."""


class RecommendationDataError(ValueError):
    """Raised when the processed agricultural dataset is invalid."""


def _is_integer(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _json_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _record_dict(record: dict[str, Any]) -> dict[str, Any]:
    return {key: _json_value(value) for key, value in record.items()}


class HistoricalRecommendationEngine:
    """Read-only historical evidence service over the validated processed panel."""

    def __init__(
        self,
        data: pd.DataFrame | None = None,
        processed_path: Path | None = None,
    ) -> None:
        path = processed_path or DEFAULT_DATASET
        if data is None:
            if not path.is_file():
                raise FileNotFoundError(f"Processed agricultural dataset not found: {path}")
            data = pd.read_csv(path)
        self._data = data.copy(deep=True)
        self._validate_dataset()
        self._dataset_years = tuple(sorted(int(year) for year in self._data["year"].unique()))
        year_counts = self._data.groupby("year").size()
        earlier_counts = year_counts.loc[year_counts.index < 2024]
        self._partial_2024_coverage = bool(
            2024 in year_counts.index
            and not earlier_counts.empty
            and year_counts.loc[2024] < earlier_counts.max()
        )

    def _validate_dataset(self) -> None:
        missing_columns = sorted(REQUIRED_COLUMNS - set(self._data.columns))
        if missing_columns:
            raise RecommendationDataError(f"Processed agricultural data is missing columns: {missing_columns}")
        if self._data.empty:
            raise RecommendationDataError("Processed agricultural data contains no rows.")
        if self._data[GROUP_KEYS + ["year"]].isna().any(axis=None):
            raise RecommendationDataError("Agricultural group keys and year must not be missing.")
        if not pd.api.types.is_integer_dtype(self._data["year"]):
            raise RecommendationDataError("Agricultural year column must contain integers.")
        for column in ("area", "production", "yield"):
            if not pd.api.types.is_numeric_dtype(self._data[column]):
                raise RecommendationDataError(f"Agricultural column {column!r} must be numeric.")
        if self._data.duplicated(GROUP_KEYS + ["year"]).any():
            raise RecommendationDataError("Duplicate crop-governorate-season-year rows are not supported.")

    @property
    def crops(self) -> tuple[str, ...]:
        return tuple(sorted(self._data["crop_normalized"].astype(str).unique()))

    @property
    def governorates(self) -> tuple[str, ...]:
        return tuple(sorted(self._data["gov_normalized"].astype(str).unique()))

    @property
    def seasons(self) -> tuple[str, ...]:
        return tuple(sorted(self._data["season_normalized"].astype(str).unique()))

    def dataset_summary(self) -> dict[str, Any]:
        """Return observed dataset dimensions without using reference constants."""
        return {
            "rows": int(len(self._data)),
            "crop_count": int(self._data["crop_normalized"].nunique()),
            "governorate_count": int(self._data["gov_normalized"].nunique()),
            "season_count": int(self._data["season_normalized"].nunique()),
            "first_year": int(self._data["year"].min()),
            "latest_year": int(self._data["year"].max()),
            "dataset_year_count": len(self._dataset_years),
            "crop_governorate_season_groups": int(self._data[GROUP_KEYS].drop_duplicates().shape[0]),
            "zero_counts": {column: int(self._data[column].eq(0).sum()) for column in ("area", "production", "yield")},
            "missing_counts": {column: int(self._data[column].isna().sum()) for column in ("area", "production", "yield")},
            "partial_2024_coverage_warning": self._partial_2024_coverage,
            "distinct_seasons_per_crop": {
                str(crop): int(count)
                for crop, count in self._data.groupby("crop_normalized")["season_normalized"].nunique().items()
            },
        }

    def annual_record_counts(self) -> list[dict[str, int]]:
        """Return source row counts by observed year without filling absent years."""
        counts = self._data.groupby("year").size()
        return [
            {"year": int(year), "record_count": int(count)}
            for year, count in counts.items()
        ]

    def seasons_by_crop(self) -> dict[str, list[str]]:
        """Return the exact observed seasons for each agricultural crop category."""
        grouped = self._data.groupby("crop_normalized")["season_normalized"].unique()
        return {
            str(crop): sorted(str(season) for season in seasons)
            for crop, seasons in grouped.items()
        }

    def _validate_categories(
        self,
        *,
        crop: str | None = None,
        governorate: str | None = None,
        season: str | None = None,
    ) -> None:
        if crop is not None and crop not in self.crops:
            raise RecommendationInputError(f"Unknown crop: {crop!r}.")
        if governorate is not None and governorate not in self.governorates:
            raise RecommendationInputError(f"Unknown governorate: {governorate!r}.")
        if season is not None and season not in self.seasons:
            raise RecommendationInputError(f"Unsupported season: {season!r}.")

    @staticmethod
    def _validate_year_range(start_year: int | None, end_year: int | None) -> None:
        for label, value in (("start_year", start_year), ("end_year", end_year)):
            if value is not None and not _is_integer(value):
                raise RecommendationInputError(f"{label} must be an integer year.")
        if start_year is not None and end_year is not None and start_year > end_year:
            raise RecommendationInputError("start_year must be less than or equal to end_year.")

    def _filter(
        self,
        *,
        crop: str | None = None,
        governorate: str | None = None,
        season: str | None = None,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> pd.DataFrame:
        self._validate_categories(crop=crop, governorate=governorate, season=season)
        self._validate_year_range(start_year, end_year)
        mask = pd.Series(True, index=self._data.index)
        if crop is not None:
            mask &= self._data["crop_normalized"].eq(crop)
        if governorate is not None:
            mask &= self._data["gov_normalized"].eq(governorate)
        if season is not None:
            mask &= self._data["season_normalized"].eq(season)
        if start_year is not None:
            mask &= self._data["year"].ge(start_year)
        if end_year is not None:
            mask &= self._data["year"].le(end_year)
        selected = self._data.loc[mask].copy()
        if selected.empty:
            raise RecommendationNoDataError("No historical observations match the selected inputs.")
        return selected

    def _expected_years(
        self,
        start_year: int | None,
        end_year: int | None,
    ) -> tuple[int, ...]:
        return tuple(
            year for year in self._dataset_years
            if (start_year is None or year >= start_year)
            and (end_year is None or year <= end_year)
        )

    @staticmethod
    def _active_mask(frame: pd.DataFrame) -> pd.Series:
        return frame[ACTIVE_MASK_COLUMNS].gt(0).all(axis=1)

    @classmethod
    def _sum_with_missing(cls, series: pd.Series) -> float | None:
        result = series.sum(min_count=1)
        return None if pd.isna(result) else float(result)

    @classmethod
    def _weighted_yield(cls, frame: pd.DataFrame) -> dict[str, Any]:
        required = frame[ACTIVE_MASK_COLUMNS]
        missing_mask = required.isna().any(axis=1)
        active_mask = cls._active_mask(frame)
        included = frame.loc[active_mask]
        excluded_zero_or_invalid = int((~missing_mask & ~active_mask).sum())
        denominator = included["area"].sum(min_count=1)
        numerator = included["production"].sum(min_count=1)
        value = None
        if pd.notna(denominator) and denominator > 0 and pd.notna(numerator):
            value = float(numerator / denominator)
        return {
            "label": WEIGHTED_YIELD_LABEL,
            "value": value,
            "included_records": int(len(included)),
            "excluded_zero_or_invalid_records": excluded_zero_or_invalid,
            "missing_records": int(missing_mask.sum()),
            "filter": "area > 0 and production > 0 and yield > 0",
        }

    @classmethod
    def _stability(cls, frame: pd.DataFrame, metric: Literal["production", "yield"]) -> dict[str, Any]:
        if metric == "production":
            annual = frame.groupby("year")["production"].sum(min_count=1).dropna()
            aggregation = "sum of reported production within each observed year, including source zeros"
        else:
            active = frame.loc[cls._active_mask(frame)]
            annual_rows: list[tuple[int, float]] = []
            for year, group in active.groupby("year"):
                area = group["area"].sum(min_count=1)
                production = group["production"].sum(min_count=1)
                if pd.notna(area) and area > 0 and pd.notna(production):
                    annual_rows.append((int(year), float(production / area)))
            annual = pd.Series({year: value for year, value in annual_rows}, dtype="float64")
            aggregation = "annual active weighted yield: sum(production)/sum(area) after the positive-active filter"

        count = int(annual.count())
        mean = float(annual.mean()) if count else None
        std = float(annual.std(ddof=1)) if count >= 2 else None
        cv = float(std / mean) if count >= 2 and mean is not None and mean > 0 and std is not None else None
        if count < 2:
            unavailable_reason = "At least two valid annual observations are required."
        elif mean is None or mean <= 0:
            unavailable_reason = "The annual mean must be positive."
        else:
            unavailable_reason = None
        return {
            "annual_observation_count": count,
            "annual_mean": mean,
            "sample_standard_deviation": std,
            "coefficient_of_variation": cv,
            "annual_aggregation": aggregation,
            "unavailable_reason": unavailable_reason,
        }

    def _summary(
        self,
        frame: pd.DataFrame,
        recent_limit: int = 3,
        expected_years: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        active = self._active_mask(frame)
        valid_years = sorted(int(year) for year in frame["year"].dropna().unique())
        active_years = sorted(int(year) for year in frame.loc[active, "year"].dropna().unique())
        coverage_years = self._dataset_years if expected_years is None else expected_years
        dataset_year_count = len(coverage_years)
        coverage_warnings = []
        if not set(coverage_years).issubset(valid_years):
            coverage_warnings.append(
                "This group has no source row in one or more dataset years in the selected comparison period; the cause is unknown."
            )
        if not set(coverage_years).issubset(active_years):
            coverage_warnings.append(
                "Positive-active observations do not cover every dataset year in the selected comparison period; zero-valued records remain distinct from missing observations."
            )
        missing_counts = {column: int(frame[column].isna().sum()) for column in ("area", "production", "yield")}
        zero_counts = {column: int(frame[column].eq(0).sum()) for column in ("area", "production", "yield")}
        recent = frame.sort_values("year", ascending=False).head(recent_limit)
        history_columns = [
            "year", "crop", "gov", "season", "area", "production", "yield",
            "crop_normalized", "gov_normalized", "season_normalized",
        ]
        history = [_record_dict(record) for record in recent[history_columns].to_dict(orient="records")]
        return {
            "reported_production": {
                "label": PRODUCTION_LABEL,
                "value": self._sum_with_missing(frame["production"]),
                "missing_records": missing_counts["production"],
            },
            "recorded_area": {
                "label": AREA_LABEL,
                "value": self._sum_with_missing(frame["area"]),
                "missing_records": missing_counts["area"],
            },
            "active_weighted_yield": self._weighted_yield(frame),
            "coverage": {
                "distinct_observed_years": valid_years,
                "first_observed_year": valid_years[0] if valid_years else None,
                "latest_observed_year": valid_years[-1] if valid_years else None,
                "number_of_observed_years": len(valid_years),
                "dataset_distinct_year_count": dataset_year_count,
                "record_year_coverage_fraction": len(valid_years) / dataset_year_count if dataset_year_count else None,
                "record_year_coverage_complete": set(coverage_years).issubset(valid_years),
                "active_years": active_years,
                "number_of_active_years": len(active_years),
                "active_year_coverage_fraction": len(active_years) / dataset_year_count if dataset_year_count else None,
                "active_year_coverage_complete": set(coverage_years).issubset(active_years),
                "total_source_rows": int(len(frame)),
                "active_positive_observations": int(active.sum()),
                "zero_counts": zero_counts,
                "missing_counts": missing_counts,
                "coverage_warnings": coverage_warnings,
                "partial_2024_coverage_warning": self._partial_2024_coverage,
            },
            "stability": {
                "production": self._stability(frame, "production"),
                "yield": self._stability(frame, "yield"),
            },
            "recent_history": history,
        }

    @staticmethod
    def _sort_records(
        records: list[dict[str, Any]],
        sort_by: str,
    ) -> list[dict[str, Any]]:
        sort_columns: dict[str, tuple[str, bool]] = {
            "production": ("reported_production.value", False),
            "weighted_yield": ("active_weighted_yield.value", False),
            "observed_years": ("coverage.number_of_observed_years", False),
            "yield_cv_high": ("stability.yield.coefficient_of_variation", False),
            "yield_cv_low": ("stability.yield.coefficient_of_variation", True),
            "production_cv_high": ("stability.production.coefficient_of_variation", False),
            "production_cv_low": ("stability.production.coefficient_of_variation", True),
        }
        if sort_by not in sort_columns:
            raise RecommendationInputError(
                f"Unsupported sort_by {sort_by!r}. Choose one of {sorted(sort_columns)}."
            )
        path, ascending = sort_columns[sort_by]

        def sort_value(record: dict[str, Any]) -> tuple[int, float]:
            value: Any = record
            for part in path.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if value is None or pd.isna(value):
                return (1, 0.0)
            return (0, float(value) if ascending else -float(value))

        return sorted(
            records,
            key=lambda record: (
                sort_value(record),
                str(record.get("crop", "")),
                str(record.get("governorate", "")),
                str(record.get("season", "")),
            ),
        )

    def _decorate_group(
        self,
        record: dict[str, Any],
        group: pd.DataFrame,
        expected_years: tuple[int, ...],
    ) -> dict[str, Any]:
        record["crop"] = str(group["crop_normalized"].iloc[0])
        record["governorate"] = str(group["gov_normalized"].iloc[0])
        record["season"] = str(group["season_normalized"].iloc[0])
        record["source_crop_names"] = sorted(group["crop"].astype(str).unique().tolist())
        record["source_governorate_names"] = sorted(group["gov"].astype(str).unique().tolist())
        record["source_season_names"] = sorted(group["season"].astype(str).unique().tolist())
        record.update(self._summary(group, expected_years=expected_years))
        return record

    def governorate_to_crops(
        self,
        governorate: str,
        season: str | None = None,
        start_year: int | None = None,
        end_year: int | None = None,
        sort_by: str = "production",
    ) -> dict[str, Any]:
        """Return separate historical evidence rows for crops in one governorate."""
        selected = self._filter(
            governorate=governorate,
            season=season,
            start_year=start_year,
            end_year=end_year,
        )
        expected_years = self._expected_years(start_year, end_year)
        records = [
            self._decorate_group({}, group, expected_years)
            for _, group in selected.groupby(["crop_normalized", "season_normalized"], sort=True, dropna=False)
        ]
        return {
            "scenario": "governorate_to_crops",
            "title": "Historical crop performance in this governorate",
            "governorate": governorate,
            "sort_by": sort_by,
            "ranking_is_suitability": False,
            "records": self._sort_records(records, sort_by),
        }

    def crop_to_governorates(
        self,
        crop: str,
        season: str | None = None,
        start_year: int | None = None,
        end_year: int | None = None,
        sort_by: str = "weighted_yield",
    ) -> dict[str, Any]:
        """Compare one crop-season across governorates."""
        selected = self._filter(
            crop=crop,
            season=season,
            start_year=start_year,
            end_year=end_year,
        )
        observed_seasons = sorted(selected["season_normalized"].astype(str).unique())
        if season is None and len(observed_seasons) > 1:
            raise RecommendationInputError(
                f"Specify one season for a valid governorate comparison; observed seasons: {observed_seasons}."
            )
        expected_years = self._expected_years(start_year, end_year)
        records = [
            self._decorate_group({}, group, expected_years)
            for _, group in selected.groupby(["gov_normalized", "season_normalized"], sort=True, dropna=False)
        ]
        return {
            "scenario": "crop_to_governorates",
            "title": "Historical performance by governorate",
            "crop": crop,
            "sort_by": sort_by,
            "comparison_holds_crop_and_season_constant": True,
            "ranking_is_suitability": False,
            "records": self._sort_records(records, sort_by),
        }

    def crop_governorate_analysis(
        self,
        crop: str,
        governorate: str,
        season: str | None = None,
        start_year: int | None = None,
        end_year: int | None = None,
        recent_limit: int = 5,
    ) -> dict[str, Any]:
        """Return annual observed history without combining distinct seasons."""
        self._validate_categories(crop=crop, governorate=governorate, season=season)
        if not _is_integer(recent_limit) or recent_limit < 1:
            raise RecommendationInputError("recent_limit must be a positive integer.")
        selected = self._filter(
            crop=crop,
            governorate=governorate,
            season=season,
            start_year=start_year,
            end_year=end_year,
        )
        expected_years = self._expected_years(start_year, end_year)
        seasons = []
        for season_name, group in selected.groupby("season_normalized", sort=True, dropna=False):
            annual = group.sort_values("year")
            seasons.append({
                "season": str(season_name),
                "metrics": self._summary(
                    annual,
                    recent_limit=recent_limit,
                    expected_years=expected_years,
                ),
                "observed_history": [
                    _record_dict(record)
                    for record in annual[
                        ["year", "area", "production", "yield", "crop", "gov", "season"]
                    ].to_dict(orient="records")
                ],
            })
        return {
            "scenario": "crop_governorate_analysis",
            "crop": crop,
            "governorate": governorate,
            "season_filter": season,
            "seasons_kept_separate": True,
            "seasons": seasons,
        }

    def compare_crop_seasons(
        self,
        crop: str,
        seasons: list[str] | None = None,
    ) -> dict[str, Any]:
        """Explicitly reject unsupported within-crop season comparisons."""
        self._validate_categories(crop=crop)
        if seasons is not None:
            for season in seasons:
                self._validate_categories(season=season)
        observed = sorted(
            self._data.loc[self._data["crop_normalized"].eq(crop), "season_normalized"].unique().tolist()
        )
        return {
            "scenario": "crop_season_comparison",
            "status": "unsupported",
            "crop": crop,
            "observed_seasons": observed,
            "message": (
                "Within-crop season comparison is unsupported: the current agricultural dataset "
                "contains observations for this crop in only the listed season(s)."
            ),
            "additional_data_required": True,
        }

    def persistence_forecast(
        self,
        crop: str,
        governorate: str,
        season: str,
        forecast_year: int,
        target: Literal["production", "yield"] = "production",
        historical_cutoff_year: int | None = None,
    ) -> dict[str, Any]:
        """Forecast the latest valid target for one exact group if Phase 4.2 eligible."""
        self._validate_categories(crop=crop, governorate=governorate, season=season)
        if target not in ("production", "yield"):
            raise RecommendationInputError("target must be 'production' or 'yield'.")
        if not _is_integer(forecast_year):
            raise RecommendationInputError("forecast_year must be an integer.")
        cutoff = forecast_year - 1 if historical_cutoff_year is None else historical_cutoff_year
        if not _is_integer(cutoff):
            raise RecommendationInputError("historical_cutoff_year must be an integer.")
        if forecast_year != cutoff + 1:
            raise RecommendationInputError("Persistence forecast must be one step after historical_cutoff_year.")

        crop_season_exists = self._data[
            self._data["crop_normalized"].eq(crop)
            & self._data["season_normalized"].eq(season)
        ]
        group_exists = self._data[
            self._data["crop_normalized"].eq(crop)
            & self._data["gov_normalized"].eq(governorate)
            & self._data["season_normalized"].eq(season)
        ]
        base = {
            "target": target,
            "crop": crop,
            "governorate": governorate,
            "season": season,
            "forecast_year": int(forecast_year),
            "historical_cutoff_year": int(cutoff),
            "latest_observed_value": None,
            "latest_observed_year": None,
            "distinct_valid_historical_years": 0,
            "eligibility_status": "ineligible",
            "eligibility_reason": None,
            "method_name": "Persistence",
            "source_unit_status": "undocumented",
            "label": FORECAST_LABEL,
            "forecast_value": None,
            "is_forecast": True,
            "partial_2024_coverage_warning": bool(cutoff >= 2024 and self._partial_2024_coverage),
            "coverage_warnings": (
                ["Dataset-level 2024 coverage is partial relative to preceding years; missing group-year observations remain unknown."]
                if cutoff >= 2024 and self._partial_2024_coverage
                else []
            ),
            "display_status": "Forecast unavailable.",
            "historical_observations": [],
        }
        if crop_season_exists.empty:
            base["eligibility_status"] = "unsupported"
            base["eligibility_reason"] = "This crop-season combination has no observations in the agricultural dataset."
            base["display_status"] = "Unsupported crop-season combination."
            return base
        if group_exists.empty:
            base["eligibility_reason"] = "No historical observations exist for this exact governorate and crop-season group."
            base["display_status"] = "Insufficient historical support."
            return base

        history = group_exists.loc[group_exists["year"].le(cutoff)].sort_values("year").copy()
        if target == "yield":
            history = history.loc[self._active_mask(history)].copy()
        else:
            history = history.loc[history[target].notna()].copy()

        base["distinct_valid_historical_years"] = int(history["year"].nunique())
        base["historical_observations"] = [
            _record_dict(record)
            for record in history[
                ["year", "crop", "gov", "season", "area", "production", "yield"]
            ].to_dict(orient="records")
        ]
        if history.empty:
            base["eligibility_reason"] = f"No valid historical {target} observations exist by the cutoff."
            base["display_status"] = "Insufficient historical support."
            return base

        latest = history.iloc[-1]
        base["latest_observed_value"] = float(latest[target])
        base["latest_observed_year"] = int(latest["year"])
        if history["year"].nunique() < 8:
            base["eligibility_reason"] = (
                "Insufficient historical support: at least eight distinct valid years strictly before "
                "the forecast year are required."
            )
            base["display_status"] = "Insufficient historical support."
            return base
        base["eligibility_status"] = "eligible"
        base["eligibility_reason"] = (
            "At least eight distinct valid historical years are available strictly before the forecast year; "
            "the latest valid observation is used."
        )
        base["forecast_value"] = float(latest[target])
        base["display_status"] = FORECAST_LABEL
        return base
