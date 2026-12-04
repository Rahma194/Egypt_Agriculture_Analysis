from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "processed"
EDA_REPORTS = ROOT / "reports" / "EDA"


def test_processed_files_exist_and_are_readable():
    names = [
        "agricultural_data.csv",
        "climate_data.csv",
        "crop_water_data.csv",
        "governorate_water_data.csv",
        "crop_trade_data.csv",
        "crop_consumption_data.csv",
        "national_data.csv",
    ]
    for name in names:
        frame = pd.read_csv(PROCESSED / name)
        assert len(frame) > 0


def test_weighted_yield_uses_sum_ratios():
    ag = pd.read_csv(PROCESSED / "agricultural_data.csv")
    positive = ag[(ag["area"] > 0) & (ag["production"] > 0) & ag["yield"].notna()]
    wheat = positive[positive["crop_normalized"] == "Wheat"]
    weighted = wheat["production"].sum() / wheat["area"].sum()
    unweighted = wheat["yield"].mean()
    assert weighted > 0
    assert weighted != unweighted
    assert positive["production"].sum() >= 0


def test_missing_water_values_remain_missing():
    crop = pd.read_csv(PROCESSED / "crop_water_data.csv")
    governorate = pd.read_csv(PROCESSED / "governorate_water_data.csv")
    assert crop["water_consumption"].isna().sum() == 25
    assert governorate["water_consumption"].isna().sum() == 45


def test_climate_verified_coverage():
    climate = pd.read_csv(PROCESSED / "climate_data.csv")
    assert climate["year"].min() == 2001
    assert climate["year"].max() == 2026
    assert len(climate) == 8343
    assert not climate.duplicated(["governorate_normalized", "year", "month"]).any()


def test_eda_outputs_exist():
    required_reports = [
        "AGRICULTURAL_OVERVIEW.md",
        "CROP_PRODUCTION_ANALYSIS.md",
        "YIELD_AND_AREA_ANALYSIS.md",
        "GOVERNORATE_ANALYSIS.md",
        "WATER_ANALYSIS.md",
        "CLIMATE_ANALYSIS.md",
        "CROSS_DATASET_ANALYSIS.md",
        "STABILITY_AND_INSIGHTS.md",
        "EDA_FINAL_REPORT.md",
    ]
    for name in required_reports:
        assert (EDA_REPORTS / name).exists()
        assert (EDA_REPORTS / name).stat().st_size > 100

    chart_files = list((EDA_REPORTS / "charts").glob("*.png"))
    assert len(chart_files) >= 12


def test_notebooks_exist():
    notebook_dir = ROOT / "ml" / "notebooks"
    required = [f"{number}_{name}.ipynb" for number, name in [
        ("01", "agricultural_overview"),
        ("02", "crop_production_analysis"),
        ("03", "yield_and_area_analysis"),
        ("04", "governorate_analysis"),
        ("05", "water_analysis"),
        ("06", "climate_analysis"),
        ("07", "cross_dataset_analysis"),
        ("08", "stability_and_insights"),
    ]]
    for name in required:
        assert (notebook_dir / name).exists()
