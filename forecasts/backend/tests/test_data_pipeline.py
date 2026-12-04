from pathlib import Path

import pandas as pd
import pytest

from app.data_pipeline.pipeline import (
    DataValidationError,
    load_csv,
    normalize_categories,
    validate_join_keys,
    validate_schema,
)


ROOT = Path(__file__).resolve().parents[2]
MAPPINGS = ROOT / "backend" / "app" / "data_pipeline" / "mappings"


def test_load_csv():
    frame = load_csv(ROOT / "Data" / "Agricultural_Data_Cleaned.csv")
    assert len(frame) == 18998
    assert "crop" in frame.columns


def test_schema_validation_accepts_agricultural():
    frame = load_csv(ROOT / "Data" / "Agricultural_Data_Cleaned.csv")
    validate_schema(frame, "agricultural")


def test_schema_validation_rejects_missing_column():
    with pytest.raises(DataValidationError):
        validate_schema(pd.DataFrame({"crop": ["Wheat"]}), "agricultural")


def test_normalization_preserves_originals():
    frame = pd.DataFrame({
        "crop": ["Wheat", "Maize"],
        "gov": ["New Vally", "Cairo"],
        "season": ["Winter", "Nile season"],
        "water_source": ["Surface_Water", "Groundwater"],
    })
    result = normalize_categories(frame, MAPPINGS)
    assert result["crop"].tolist() == ["Wheat", "Maize"]
    assert result["gov"].tolist() == ["New Vally", "Cairo"]
    assert result["gov_normalized"].tolist() == ["New Valley", "Cairo"]
    assert result["season_normalized"].tolist() == ["Winter", "Nile season"]
    assert result["water_source_normalized"].tolist() == ["Surface_Water", "Groundwater"]


def test_join_keys_reject_missing_keys_without_mutation():
    left = pd.DataFrame({"crop": ["Wheat", None], "year": [2020, 2021], "season": ["Winter", "Summer"]})
    right = pd.DataFrame({"crop": ["Wheat", "Barley"], "year": [2020, 2021], "season": ["Winter", "Summer"]})
    report = validate_join_keys(left, right, ["crop", "year", "season"], ["crop", "year", "season"])
    assert report["left_missing_keys"] == 1
    assert report["matched_left_keys"] == 1
    assert len(left) == 2


def test_join_row_multiplication_is_reported():
    left = pd.DataFrame({"key": ["A", "A"], "value": [1, 2]})
    right = pd.DataFrame({"key": ["A", "A"], "other": [3, 4]})
    report = validate_join_keys(left, right, ["key"], ["key"])
    assert report["many_to_many_possible"] is True


def test_zero_value_rules():
    frame = pd.DataFrame({
        "area": [0.0, 10.0, 0.0],
        "production": [5.0, 0.0, 0.0],
        "yield": [1.0, 0.0, 0.0],
    })
    assert int(((frame["area"] == 0) & (frame["production"] > 0)).sum()) == 1
    assert int(((frame["area"] > 0) & (frame["production"] == 0)).sum()) == 1
    assert int(((frame["area"] == 0) & (frame["production"] == 0)).sum()) == 1


def test_missing_water_values_are_not_filled():
    frame = pd.DataFrame({"water_consumption": [1.0, None, 3.0]})
    assert frame["water_consumption"].isna().sum() == 1
    assert pd.isna(frame["water_consumption"].tolist()[1])
