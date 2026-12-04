from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


DATASETS = {
    "agricultural": "Agricultural_Data_Cleaned.csv",
    "climate": "egypt_climate_clean.csv",
    "crop_water": "Water_Consumption_Crops_clean.csv",
    "governorate_water": "Water_Consumption_GOV_clean.csv",
    "consumption": "cleaned_capita.csv",
    "trade": "cleaned_imports_exports.csv",
    "national": "Total.csv",
}

SCHEMAS = {
    "agricultural": ["crop", "gov", "year", "season", "area", "production", "yield"],
    "climate": ["governorate", "year", "month", "temp_mean", "temp_max", "temp_min", "temp_range", "surface_temp", "precipitation", "humidity_2m", "specific_humidity", "precipitable_water", "solar_rad_allsky", "solar_rad_clearsky", "thermal_rad", "wind_speed_2m", "wind_direction_2m", "wind_speed_10m", "surface_pressure", "gwetprof", "gwetroot", "gwettop"],
    "crop_water": ["crop", "season", "year", "water_consumption"],
    "governorate_water": ["gov", "water_source", "season", "year", "water_consumption"],
    "consumption": ["crop", "year", "avg_per_capita"],
    "trade": ["crop", "year", "imports", "exports", "imports_value", "exports_value"],
    "national": ["year", "Cropped Area", "Cultivated Area", "Total Agricultural Water Use", "Irrigation Water Used at Field Level", "Total Agro-Food Exports", "Total Agro-Food Imports"],
}


class DataValidationError(ValueError):
    pass


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if frame.empty:
        raise DataValidationError(f"Dataset is empty: {path}")
    return frame


def validate_schema(frame: pd.DataFrame, dataset_name: str) -> None:
    missing = [column for column in SCHEMAS[dataset_name] if column not in frame.columns]
    extra = [column for column in frame.columns if column not in SCHEMAS[dataset_name]]
    if missing:
        raise DataValidationError(f"{dataset_name} missing columns: {missing}")
    if extra:
        raise DataValidationError(f"{dataset_name} has unexpected columns: {extra}")
    if frame.duplicated().any():
        raise DataValidationError(f"{dataset_name} contains duplicate source rows")


def load_mapping(directory: Path, name: str) -> dict[str, list[str]]:
    path = directory / f"{name}.json"
    with path.open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    if not isinstance(mapping, dict):
        raise DataValidationError(f"Invalid mapping dictionary: {path}")
    return mapping


def normalize_from_mapping(values: Iterable[object], mapping: dict[str, list[str]], fallback_suffix: str = "_normalized") -> pd.Series:
    reverse = {source: normalized for normalized, sources in mapping.items() for source in sources}
    series = pd.Series(list(values), dtype="string")
    normalized = series.map(reverse).fillna(series).astype("string")
    normalized.attrs["mapping_unresolved_note"] = fallback_suffix
    return normalized


def normalize_categories(frame: pd.DataFrame, mappings_dir: Path) -> pd.DataFrame:
    result = frame.copy()
    governorates = load_mapping(mappings_dir, "governorates")
    seasons = load_mapping(mappings_dir, "seasons")
    crops = load_mapping(mappings_dir, "crops")
    sources = load_mapping(mappings_dir, "water_sources")

    if "gov" in result.columns:
        result["gov_normalized"] = normalize_from_mapping(result["gov"], governorates)
    if "governorate" in result.columns:
        result["governorate_normalized"] = normalize_from_mapping(result["governorate"], governorates)
    if "crop" in result.columns:
        result["crop_normalized"] = normalize_from_mapping(result["crop"], crops)
    if "season" in result.columns:
        result["season_normalized"] = normalize_from_mapping(result["season"], seasons)
    if "water_source" in result.columns:
        result["water_source_normalized"] = normalize_from_mapping(result["water_source"], sources)
    return result


def validate_join_keys(left: pd.DataFrame, right: pd.DataFrame, left_keys: list[str], right_keys: list[str]) -> dict[str, object]:
    left_keys_frame = left[left_keys].drop_duplicates()
    right_keys_frame = right[right_keys].drop_duplicates()
    left_count = int(left[left_keys].isna().any(axis=1).sum())
    right_count = int(right[right_keys].isna().any(axis=1).sum())
    left_matched = left_keys_frame.merge(right[right_keys].drop_duplicates(), how="inner", left_on=left_keys, right_on=right_keys)
    left_duplicate_keys = int(left.duplicated(left_keys, keep=False).sum())
    right_duplicate_keys = int(right.duplicated(right_keys, keep=False).sum())
    return {
        "left_rows": int(len(left)),
        "right_rows": int(len(right)),
        "left_key_rows": int(len(left_keys_frame)),
        "right_key_rows": int(len(right[right_keys].drop_duplicates())),
        "left_missing_keys": left_count,
        "right_missing_keys": right_count,
        "matched_left_keys": int(len(left_matched)),
        "unmatched_left_keys": int(len(left_keys_frame.merge(right[right_keys].drop_duplicates(), how="left", left_on=left_keys, right_on=right_keys, indicator=True).loc[lambda d: d["_merge"] == "left_only"])),
        "many_to_many_possible": bool(left_duplicate_keys > 0 or right_duplicate_keys > 0),
    }


def processed_data(root: Path) -> dict[str, pd.DataFrame]:
    data_dir = root / "Data"
    mappings_dir = root / "backend" / "app" / "data_pipeline" / "mappings"
    frames: dict[str, pd.DataFrame] = {}
    for name, filename in DATASETS.items():
        frame = load_csv(data_dir / filename)
        validate_schema(frame, name)
        frames[name] = normalize_categories(frame, mappings_dir)
    return frames
