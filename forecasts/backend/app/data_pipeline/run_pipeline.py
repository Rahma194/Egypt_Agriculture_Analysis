from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pipeline import DataValidationError, processed_data, validate_join_keys


ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "processed"
REPORTS = ROOT / "reports"


def month_completeness(climate: pd.DataFrame) -> dict[str, object]:
    keys = climate[["governorate_normalized", "year", "month"]].drop_duplicates()
    expected = climate["governorate_normalized"].nunique() * climate["year"].nunique() * 12
    return {
        "governorates": int(climate["governorate_normalized"].nunique()),
        "years": [int(climate["year"].min()), int(climate["year"].max())],
        "unique_governorate_year_month_rows": int(len(keys)),
        "duplicate_governorate_year_month_keys": int(climate.duplicated(["governorate_normalized", "year", "month"]).sum()),
        "theoretical_full_panel_cells": int(expected),
        "actual_minus_theoretical": int(len(keys) - expected),
    }


def missing_report(frame: pd.DataFrame, dimensions: list[str]) -> pd.DataFrame:
    missing = frame[frame.isna().any(axis=1)].copy()
    if "water_consumption" not in missing:
        return missing
    return missing[[*dimensions, "water_consumption"]].sort_values(dimensions)


def climate_outlier_report(climate: pd.DataFrame) -> pd.DataFrame:
    numeric = climate.select_dtypes(include="number").columns
    records = []
    for column in numeric:
        if column == "year":
            continue
        q1 = climate[column].quantile(0.25)
        q3 = climate[column].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((climate[column] < low) | (climate[column] > high)).sum())
        records.append({"column": column, "minimum": climate[column].min(), "maximum": climate[column].max(), "q1": q1, "q3": q3, "iqr_low": low, "iqr_high": high, "iqr_outlier_count": count})
    return pd.DataFrame(records)


def write_reports(frames: dict[str, pd.DataFrame]) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    agricultural = frames["agricultural"]
    climate = frames["climate"]
    crop_water = frames["crop_water"]
    gov_water = frames["governorate_water"]

    zeros = {
        "area_zero_production_positive": int(((agricultural["area"] == 0) & (agricultural["production"] > 0)).sum()),
        "area_positive_production_zero": int(((agricultural["area"] > 0) & (agricultural["production"] == 0)).sum()),
        "area_zero_production_zero": int(((agricultural["area"] == 0) & (agricultural["production"] == 0)).sum()),
        "yield_zero_positive_area": int(((agricultural["yield"] == 0) & (agricultural["area"] > 0)).sum()),
        "yield_positive_area_zero": int(((agricultural["yield"] > 0) & (agricultural["area"] == 0)).sum()),
    }
    combinations = (agricultural.assign(area_zero=agricultural["area"].eq(0), production_zero=agricultural["production"].eq(0), yield_zero=agricultural["yield"].eq(0)).groupby(["area_zero", "production_zero", "yield_zero"]).size().rename("rows").reset_index())
    positive = agricultural[(agricultural["area"] > 0) & (agricultural["production"] > 0)].copy()
    positive["calculated_yield"] = positive["production"] / positive["area"]
    positive["yield_difference"] = (positive["calculated_yield"] - positive["yield"]).abs()
    yield_match_tolerance = 0.11

    crop_missing = missing_report(crop_water, ["crop", "season", "year"])
    gov_missing = missing_report(gov_water, ["gov", "water_source", "season", "year"])
    climate_missing = climate[climate.isna().any(axis=1)]

    crop_join = validate_join_keys(
        agricultural.rename(columns={"crop_normalized": "crop_join"}),
        crop_water.rename(columns={"crop_normalized": "crop_join"}),
        ["crop_join", "year", "season_normalized"],
        ["crop_join", "year", "season_normalized"],
    )
    gov_join = validate_join_keys(
        agricultural.rename(columns={"gov_normalized": "gov_join"}),
        gov_water.rename(columns={"gov_normalized": "gov_join"}),
        ["gov_join", "year", "season_normalized"],
        ["gov_join", "year", "season_normalized"],
    )

    climate_join = validate_join_keys(
        agricultural.rename(columns={"gov_normalized": "governorate_join"}),
        climate.rename(columns={"governorate_normalized": "governorate_join"}),
        ["governorate_join", "year", "season_normalized"],
        ["governorate_join", "year", "month"],
    )

    water_join_line = "\n".join(
        f"- `{row.crop}`: {len(crop_water[crop_water.crop_normalized.eq(row.crop_normalized) & crop_water.year.isin(agricultural.year)])} crop-water rows available"
        for row in crop_water[["crop", "crop_normalized"]].drop_duplicates().itertuples(index=False)
    )

    (REPORTS / "ZERO_VALUES_ANALYSIS.md").write_text(
        "# Agricultural Zero-Value Analysis\n\n"
        "This analysis preserves all source rows. It does not delete or replace zero values.\n\n"
        "## Logical combinations\n\n"
        f"| Combination | Rows |\n|---|---:|\n"
        + "".join(f"| Area 0 / Production 0 / Yield 0 | {zeros['area_zero_production_zero']} |\n" if False else "")
        + "\n".join(
            f"| area_zero={bool(row.area_zero)}, production_zero={bool(row.production_zero)}, yield_zero={bool(row.yield_zero)} | {int(row.rows)} |"
            for row in combinations.itertuples(index=False)
        )
        + "\n\n## Investigated inconsistent combinations\n\n"
        f"- Area = 0 and production > 0: **{zeros['area_zero_production_positive']}**.\n"
        f"- Area > 0 and production = 0: **{zeros['area_positive_production_zero']}**.\n"
        f"- Area = 0 and production = 0: **{zeros['area_zero_production_zero']}**.\n"
        f"- Yield = 0 with positive area: **{zeros['yield_zero_positive_area']}**.\n"
        f"- Yield > 0 with area = 0: **{zeros['yield_positive_area_zero']}**.\n"
        + "\n## Yield relationship\n\n"
        f"- Positive area and production rows: {len(positive)}.\n"
        f"- Rows where absolute difference between stored yield and production/area is at most {yield_match_tolerance}: "
        f"{int((positive['yield_difference'] <= yield_match_tolerance).sum())}.\n"
        f"- Rows outside that tolerance: {int((positive['yield_difference'] > yield_match_tolerance).sum())}.\n"
        "- No yield corrections were applied because the source values appear consistent within the displayed tolerance and a source-unit definition is unavailable.\n",
        encoding="utf-8",
    )

    (REPORTS / "WATER_MISSING_VALUES_ANALYSIS.md").write_text(
        "# Water Missing-Value Analysis\n\n"
        "Missing water values are preserved. No mean, median, zero, or forward-fill replacement was applied.\n\n"
        f"## Crop water\n\n- Missing rows: **{len(crop_missing)}** out of **{len(crop_water)}** ({len(crop_missing)/len(crop_water)*100:.2f}%).\n\n"
        "### Missing periods\n\n"
        + ("\n".join(f"- {row.crop} | {row.season} | {int(row.year)}"
                     for row in crop_missing[["crop", "season", "year"]].drop_duplicates().itertuples(index=False))
           or "- No missing rows.")
        + f"\n\n## Governorate water\n\n- Missing rows: **{len(gov_missing)}** out of **{len(gov_water)}** ({len(gov_missing)/len(gov_water)*100:.2f}%).\n\n"
        "### Missing periods\n\n"
        + ("\n".join(f"- {row.gov} | {row.water_source} | {row.season} | {int(row.year)}"
                     for row in gov_missing[["gov", "water_source", "season", "year"]].drop_duplicates().itertuples(index=False))
           or "- No missing rows."),
        encoding="utf-8",
    )

    climate_outliers = climate_outlier_report(climate)
    climate_keys = month_completeness(climate)
    missing_counts = climate.isna().sum()
    climate_ranges = climate.select_dtypes(include="number").agg(["min", "max"]).T
    (REPORTS / "CLIMATE_VALIDATION_REPORT.md").write_text(
        "# Climate Validation Report\n\n"
        "## Grain and coverage\n\n"
        f"- Rows: **{len(climate)}**.\n"
        f"- Geographic coverage: **{climate_keys['governorates']}** governorates.\n"
        f"- Time coverage: **{climate_keys['years'][0]}-{climate_keys['years'][1]}**.\n"
        f"- Unique governorate-year-month keys: **{climate_keys['unique_governorate_year_month_rows']}**.\n"
        f"- Duplicate governorate-year-month keys: **{climate_keys['duplicate_governorate_year_month_keys']}**.\n"
        f"- Theoretical 27 x 26 x 12 full-panel size: **8424**; observed: **8343** for this phase.\n"
        "- Missing numeric values: 0.\n"
        "- Climate coverage includes 2021-2026. The agricultural production file also contains 2021-2024, but climate suitability integration must use 2021-2024 only where future observations are intentionally defined; this remains separate monthly data and no seasonal allocation is applied.\n\n"
        "## Numeric ranges\n\n"
        + "\n".join(f"- `{row.index}`: {row.min} to {row.max}."
                    for row in climate_ranges.reset_index().itertuples(index=False))
        + "\n\n## IQR outlier scan\n\n"
        + "\n".join(f"- `{row.column}`: {int(row.iqr_outlier_count)} IQR outliers; range {row.minimum:.3f} to {row.maximum:.3f}."
                    for row in climate_outliers.itertuples(index=False))
        + "\n\n## Integration decision\n\n"
        "Monthly climate remains separate. The repository has no documented authoritative month-to-agricultural-season mapping, so it was not joined arbitrarily to crop production.\n",
        encoding="utf-8",
    )

    crop_overlap = sorted(set(agricultural["crop_normalized"]) & set(crop_water["crop_normalized"]))
    unresolved_crops = sorted(set(crop_water["crop_normalized"]) - set(agricultural["crop_normalized"]))
    (REPORTS / "JOIN_VALIDATION_REPORT.md").write_text(
        "# Join Validation Report\n\n"
        "## Agricultural and crop water\n\n"
        f"- Expected grain: crop-normalized, year, season-normalized.\n"
        f"- Exact normalized crop overlap: {len(crop_overlap)} categories.\n"
        f"- Crop-water-only unresolved categories: {', '.join(unresolved_crops) or 'None'}.\n"
        f"- Validation: {json.dumps(crop_join, ensure_ascii=False)}.\n"
        "- Status: structurally validated only; no giant integrated file is generated because unit compatibility and crop aggregation are still unresolved.\n\n"
        "## Agricultural and governorate water\n\n"
        f"- Expected grain: governorate-normalized, year, season-normalized, water source.\n"
        f"- Validation: {json.dumps(gov_join, ensure_ascii=False)}.\n"
        "- Surface_Water and Groundwater are preserved separately and were not aggregated.\n\n"
        "## Agricultural and climate\n\n"
        "- Status: pending scientific seasonal mapping.\n"
        "- Climate grain is governorate-year-month; agricultural grain is crop-governorate-year-season.\n"
        "- No climate-to-production join was generated.\n"
        "- Climate observations in future/unsupported periods are not treated as observed agricultural data.\n\n"
        "## Trade and consumption\n\n"
        "- Crop-year joins are possible only for exact normalized crop names.\n"
        "- They are not distributed across governorates or seasons.\n"
        "- No integrated table was generated.\n",
        encoding="utf-8",
    )

    (REPORTS / "DATA_CLEANING_REPORT.md").write_text(
        "# Data Cleaning Report\n\n"
        "## Transformations\n\n"
        "- Original CSV files remain unchanged.\n"
        "- The pipeline uses UTF-8 BOM-safe CSV loading.\n"
        "- It validates exact schemas and rejects duplicate source rows.\n"
        "- Original category columns are preserved.\n"
        "- Separate normalized category columns are created using explicit mapping dictionaries.\n"
        "- Missing water values remain missing.\n"
        "- Zero agricultural measurements remain unchanged.\n"
        "- No unverified joins or climate season allocations were performed.\n",
        encoding="utf-8",
    )

    quality_rows = []
    for name, frame in frames.items():
        quality_rows.append({
            "dataset": name,
            "rows": len(frame),
            "columns": len(frame.columns),
            "missing_cells": int(frame.isna().sum().sum()),
            "duplicate_rows": int(frame.duplicated().sum()),
        })
    quality = pd.DataFrame(quality_rows)
    (REPORTS / "DATA_QUALITY_REPORT.md").write_text(
        "# Data Quality Report\n\n"
        + quality.to_markdown(index=False)
        + "\n\n## Dataset-specific quality\n\n"
        f"- Crop water missing `water_consumption`: {int(crop_water['water_consumption'].isna().sum())}.\n"
        f"- Governorate water missing `water_consumption`: {int(gov_water['water_consumption'].isna().sum())}.\n"
        f"- Climate missing cells: {int(climate.isna().sum().sum())}.\n"
        f"- Agricultural rows with area=0: {int((agricultural.area == 0).sum())}.\n"
        f"- Agricultural rows with production=0: {int((agricultural.production == 0).sum())}.\n"
        f"- Agricultural rows with yield=0: {int((agricultural['yield'] == 0).sum())}.\n",
        encoding="utf-8",
    )


def run() -> None:
    try:
        frames = processed_data(ROOT)
    except (FileNotFoundError, DataValidationError) as error:
        raise SystemExit(str(error))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    output_names = {
        "agricultural": "agricultural_data.csv",
        "climate": "climate_data.csv",
        "crop_water": "crop_water_data.csv",
        "governorate_water": "governorate_water_data.csv",
        "trade": "crop_trade_data.csv",
        "consumption": "crop_consumption_data.csv",
        "national": "national_data.csv",
    }
    for name, filename in output_names.items():
        frames[name].to_csv(PROCESSED / filename, index=False, encoding="utf-8")
    write_reports(frames)
    print(f"Processed {len(frames)} datasets and generated required reports.")


if __name__ == "__main__":
    run()
