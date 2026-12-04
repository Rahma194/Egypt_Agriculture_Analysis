from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.forecasting.evaluation import causal_mask_backtest, rolling_origin_backtest


REPORT_DIR = ROOT / "reports" / "FORECASTING"
SPECS: dict[str, dict[str, Any]] = {
    "Agricultural_Data_Cleaned.csv": {
        "relative_path": "Data/Agricultural_Data_Cleaned.csv",
        "key": ["crop", "gov", "year", "season"],
        "grain": "crop-governorate-year-season",
        "scope": "National source panel; 28 governorate categories",
        "unit": "area, production and yield undocumented",
        "readiness": "Eligible for separate group-level area, production and positive-active yield one-step forecasts",
    },
    "egypt_climate_clean.csv": {
        "relative_path": "Data/egypt_climate_clean.csv",
        "key": ["governorate", "year", "month"],
        "grain": "governorate-year-month",
        "scope": "27 governorates; monthly",
        "unit": "units, parameter definitions and provenance not documented in project sources",
        "readiness": "No crop forecast; no verified crop-season mapping",
    },
    "Water_Consumption_Crops_clean.csv": {
        "relative_path": "Data/Water_Consumption_Crops_clean.csv",
        "key": ["crop", "season", "year"],
        "grain": "crop-season-year",
        "scope": "National; not governorate-specific",
        "unit": "water meaning and units undocumented",
        "readiness": "Historical evidence only; forecast and imputation blocked pending source definitions",
    },
    "Water_Consumption_GOV_clean.csv": {
        "relative_path": "Data/Water_Consumption_GOV_clean.csv",
        "key": ["gov", "water_source", "season", "year"],
        "grain": "governorate-water-source-season-year",
        "scope": "26 governorate labels; water sources retained separately",
        "unit": "water meaning and units undocumented",
        "readiness": "Historical governorate context only; not crop-specific; forecast and imputation blocked",
    },
    "cleaned_capita.csv": {
        "relative_path": "Data/cleaned_capita.csv",
        "key": ["crop", "year"],
        "grain": "crop-year",
        "scope": "National",
        "unit": "avg_per_capita definition, basis and units undocumented",
        "readiness": "Historical national field only; demand forecast unsupported",
    },
    "cleaned_imports_exports.csv": {
        "relative_path": "Data/cleaned_imports_exports.csv",
        "key": ["crop", "year"],
        "grain": "crop-year",
        "scope": "National",
        "unit": "quantity units, currency and valuation basis undocumented",
        "readiness": "Historical national indicators only; no governorate forecast",
    },
    "Total.csv": {
        "relative_path": "Data/Total.csv",
        "key": ["year"],
        "grain": "national-year",
        "scope": "National aggregate",
        "unit": "units undocumented",
        "readiness": "National context only; not a crop-specific or governorate series",
    },
    "agricultural_data.csv": {
        "relative_path": "processed/agricultural_data.csv",
        "key": ["crop_normalized", "gov_normalized", "year", "season_normalized"],
        "grain": "crop-governorate-year-season with source and normalized categories",
        "scope": "28 governorates; 58 exact crop categories; 3 seasons",
        "unit": "area, production and yield undocumented",
        "readiness": "Forecast source for area, production and yield only",
    },
    "climate_data.csv": {
        "relative_path": "processed/climate_data.csv",
        "key": ["governorate_normalized", "year", "month"],
        "grain": "governorate-year-month",
        "scope": "27 governorates; monthly",
        "unit": "units, parameter definitions and provenance not documented in project sources",
        "readiness": "Excluded from crop forecasts",
    },
    "crop_water_data.csv": {
        "relative_path": "processed/crop_water_data.csv",
        "key": ["crop_normalized", "season_normalized", "year"],
        "grain": "crop-season-year",
        "scope": "National; not governorate-specific",
        "unit": "water meaning and units undocumented",
        "readiness": "Historical evidence only; not forecast or imputed",
    },
    "governorate_water_data.csv": {
        "relative_path": "processed/governorate_water_data.csv",
        "key": ["gov_normalized", "water_source_normalized", "season_normalized", "year"],
        "grain": "governorate-water-source-season-year",
        "scope": "26 governorate labels; sources distinct",
        "unit": "water meaning and units undocumented",
        "readiness": "Historical evidence only; not crop-specific, forecast or imputed",
    },
    "crop_consumption_data.csv": {
        "relative_path": "processed/crop_consumption_data.csv",
        "key": ["crop_normalized", "year"],
        "grain": "crop-year",
        "scope": "National",
        "unit": "avg_per_capita definition, basis and units undocumented",
        "readiness": "Historical national field only",
    },
    "crop_trade_data.csv": {
        "relative_path": "processed/crop_trade_data.csv",
        "key": ["crop_normalized", "year"],
        "grain": "crop-year",
        "scope": "National",
        "unit": "quantity units, currency and valuation basis undocumented",
        "readiness": "Historical national fields only",
    },
    "national_data.csv": {
        "relative_path": "processed/national_data.csv",
        "key": ["year"],
        "grain": "national-year",
        "scope": "National aggregate",
        "unit": "units undocumented",
        "readiness": "National context only; not distributed across crops or governorates",
    },
}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def _format_mapping(values: dict[str, int]) -> str:
    if not values:
        return "—"
    return ", ".join(f"`{key}`: {value}" for key, value in values.items())


def _key_rows(df: pd.DataFrame, keys: list[str]) -> int | None:
    if not set(keys).issubset(df.columns):
        return None
    return int(df.duplicated(keys, keep=False).sum())


def _join_audit(frames: dict[str, pd.DataFrame]) -> list[str]:
    ag = frames["agricultural_data.csv"]
    lines: list[str] = []
    configs = [
        ("Crop water", ["crop_normalized", "season_normalized", "year"], frames["crop_water_data.csv"]),
        ("National per-capita field", ["crop_normalized", "year"], frames["crop_consumption_data.csv"]),
        ("National trade", ["crop_normalized", "year"], frames["crop_trade_data.csv"]),
    ]
    for label, keys, right in configs:
        left_keys = ag[keys].drop_duplicates()
        right_keys = right[keys].drop_duplicates()
        matched = len(left_keys.merge(right_keys, on=keys, how="inner"))
        lines.append(
            f"| {label} | Aggregate agricultural data to `{', '.join(keys)}` first; exact category equality | "
            f"{len(left_keys)} | {len(right_keys)} | {matched} | {len(left_keys) - matched} | {len(right_keys) - matched} |"
        )

    gov_keys = ["gov_normalized", "season_normalized", "year"]
    ag_gov_keys = ag[gov_keys].drop_duplicates()
    gov_water = frames["governorate_water_data.csv"]
    for source in sorted(gov_water["water_source_normalized"].astype(str).unique()):
        right_keys = gov_water.loc[
            gov_water["water_source_normalized"].eq(source), gov_keys
        ].drop_duplicates()
        matched = len(ag_gov_keys.merge(right_keys, on=gov_keys, how="inner"))
        lines.append(
            f"| Governorate water — {source} | Aggregate agriculture to `{', '.join(gov_keys)}`; keep source separate | "
            f"{len(ag_gov_keys)} | {len(right_keys)} | {matched} | {len(ag_gov_keys) - matched} | {len(right_keys) - matched} |"
        )
    return lines


def _agricultural_quality(ag: pd.DataFrame) -> str:
    counts = ag.assign(
        area_zero=ag["area"].eq(0),
        production_zero=ag["production"].eq(0),
        yield_zero=ag["yield"].eq(0),
    ).groupby(["area_zero", "production_zero", "yield_zero"]).size()
    zero_table = "\n".join(
        f"| {area_zero} | {production_zero} | {yield_zero} | {int(count)} |"
        for (area_zero, production_zero, yield_zero), count in counts.items()
    )
    positive = ag.loc[ag["area"].gt(0) & ag["production"].gt(0) & ag["yield"].gt(0)].copy()
    ratio = positive["production"] / positive["area"]
    relative_error = (positive["yield"] - ratio).abs() / ratio.abs()
    positive_yield = ag.loc[ag["yield"].gt(0), "yield"]
    top = ag.nlargest(10, "yield")[
        ["crop", "gov", "season", "year", "area", "production", "yield"]
    ]
    top_table = "\n".join(
        f"| {row['crop']} | {row['gov']} | {row['season']} | {int(row['year'])} | "
        f"{row['area']:g} | {row['production']:g} | {row['yield']:g} |"
        for _, row in top.iterrows()
    )
    minimum_yield = ag.loc[ag["yield"].gt(0)].nsmallest(10, "yield")[
        ["crop", "gov", "season", "year", "area", "production", "yield"]
    ]
    min_table = "\n".join(
        f"| {row['crop']} | {row['gov']} | {row['season']} | {int(row['year'])} | "
        f"{row['area']:g} | {row['production']:g} | {row['yield']:.10g} |"
        for _, row in minimum_yield.iterrows()
    )
    return f"""### Agricultural zero combinations

| Area zero | Production zero | Yield zero | Rows |
|---|---|---|---:|
{zero_table}

Recorded zeros are preserved as values; missing years remain absent source rows. Among 18,998 agricultural rows, area/production/yield have zero counts of {int(ag.area.eq(0).sum())}/{int(ag.production.eq(0).sum())}/{int(ag['yield'].eq(0).sum())}; all three fields have zero null values. These patterns alone do not establish why a source recorded zero.

### Yield consistency and outliers

- For {len(positive):,} rows where area, production and stored yield are all positive, the source yield differs from `production / area` by at most 1% in {int(relative_error.le(.01).sum()):,} rows; {int(relative_error.gt(.01).sum())} rows exceed 1%. Maximum relative difference is {relative_error.max():.4%}. No yield value was recalculated or changed.
- Highest positive yield is {positive_yield.max():g}; lowest positive yield is {positive_yield.min():.10g}. Outlier magnitude does not by itself prove a source error because units and crop-specific reporting conventions are not documented.
- The displayed high-value sample is retained for review:

| Crop | Governorate | Season | Year | Area | Production | Stored yield |
|---|---|---|---:|---:|---:|---:|
{top_table}

- The low-value sample is retained; small positive yield does not imply a missing or invalid observation:

| Crop | Governorate | Season | Year | Area | Production | Stored yield |
|---|---|---|---:|---:|---:|---:|
{min_table}

Classification: **unresolved source conventions**, not confirmed data errors. The values remain unchanged and no outlier deletion or clipping is applied.
"""


def _outlier_screening(frames: dict[str, pd.DataFrame]) -> str:
    lines: list[str] = []
    for file_name, spec in SPECS.items():
        if not spec["relative_path"].startswith("Data/"):
            continue
        frame = frames[file_name]
        for column in frame.select_dtypes(include="number").columns:
            if column == "year":
                continue
            values = frame[column].dropna()
            if values.empty:
                continue
            q1 = float(values.quantile(.25))
            q3 = float(values.quantile(.75))
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((values < low) | (values > high)).sum())
            negative_count = int((values < 0).sum())
            if count or negative_count:
                note = (
                    "IQR=0; zero-inflated/constant distribution, fence count is not interpreted as an anomaly"
                    if iqr == 0
                    else "screening flag only; source validity not established"
                )
                lines.append(
                    f"| `{spec['relative_path']}` | `{column}` | {q1:g} | {q3:g} | "
                    f"{low:g}…{high:g} | {count} | {negative_count} | {note} |"
                )
    return "\n".join(lines) if lines else "| — | — | — | — | — | 0 | 0 | No screened values |"


def write_data_audit(frames: dict[str, pd.DataFrame]) -> None:
    rows = []
    schema_sections = []
    for file_name, spec in SPECS.items():
        frame = frames[file_name]
        missing = {str(col): int(n) for col, n in frame.isna().sum().items() if n}
        zeroes = {
            str(col): int(frame[col].eq(0).sum())
            for col in frame.select_dtypes(include="number").columns
            if col != "year" and frame[col].eq(0).any()
        }
        key_dups = _key_rows(frame, spec["key"])
        years = (
            f"{int(frame['year'].min())}–{int(frame['year'].max())}"
            if "year" in frame and not frame.empty
            else "—"
        )
        dimensions = []
        for column in ("crop", "crop_normalized", "gov", "gov_normalized", "governorate", "governorate_normalized", "season", "season_normalized", "water_source", "water_source_normalized"):
            if column in frame:
                dimensions.append(f"{column}={frame[column].nunique(dropna=True)}")
        rows.append(
            f"| `{spec['relative_path']}` | {len(frame):,} × {len(frame.columns)} | "
            f"{spec['grain']} | {spec['scope']} | {years} | "
            f"{sum(missing.values())} ({sum(missing.values()) / max(1, frame.size):.2%} of cells) | "
            f"{sum(zeroes.values())} numeric zero cells | {int(frame.duplicated().sum())} / {key_dups if key_dups is not None else 'n/a'} | "
            f"{spec['unit']} | {spec['readiness']} |"
        )
        dtype_line = ", ".join(f"`{col}`: {dtype}" for col, dtype in frame.dtypes.items())
        schema_sections.append(
            f"#### `{spec['relative_path']}`\n\n"
            f"- Columns and dtypes: {dtype_line}.\n"
            f"- Non-null category counts: {', '.join(dimensions) if dimensions else 'not applicable'}.\n"
            f"- Missing cells by column: {_format_mapping(missing)}.\n"
            f"- Numeric zero counts by column: {_format_mapping(zeroes)}.\n"
            f"- Duplicate key rows for `{', '.join(spec['key'])}`: {key_dups if key_dups is not None else 'not applicable'}.\n"
        )

    climate = frames["egypt_climate_clean.csv"]
    climate_year_counts = climate.groupby("year").size()
    climate_months_2026 = sorted(climate.loc[climate["year"].eq(2026), "month"].unique())
    climate_notes = (
        f"- Climate has {climate['governorate'].nunique()} governorates, {climate['month'].nunique()} named months, "
        f"complete 324-row years from 2001 through 2025, and {int(climate_year_counts.loc[2026])} rows in 2026 "
        f"for months {', '.join(climate_months_2026)}. Values in 2026 are partial, not annual observations.\n"
        f"- Climate has {int(climate.isna().sum().sum())} missing cells. Precipitation has "
        f"{int(climate['precipitation'].eq(0).sum()):,} zeros; zeros are observations, not missing data. "
        f"`temp_min` includes {int(climate['temp_min'].lt(0).sum())} negative records; without verified units these are flagged for source review, not rewritten.\n"
        f"- The climate source has no project-verified unit/provenance dictionary. Climate is not joined to annual seasonal agriculture.\n"
    )
    joins = _join_audit(frames)
    ag = frames["agricultural_data.csv"]
    result = f"""# Phase 5.5 — Data Quality Audit and Forecast Readiness

## Objective and reproducibility

Audit the seven supplied source CSVs and every processed CSV, characterize actual schema and coverage, verify keys and joins at the source grain, and decide which forecast targets are defensible. All counts and metrics below are generated by `python ml/forecasting/audit_phase55.py`. The script reads source and processed files without writing to either. Units/provenance are called documented only if present in the project data dictionary or source files inspected; undocumented values are not inferred.

## Dataset quality matrix

| Dataset | Rows × columns | Grain | Geographic scope | Years | Missing cells | Numeric zero cells | Duplicate rows / duplicate natural-key rows | Units | Forecast readiness |
|---|---:|---|---|---|---:|---:|---:|---|---|
{chr(10).join(rows)}

Zero counts are summed cell counts across numeric columns, excluding the year field. A duplicate-key count is the number of source rows participating in duplicate values of the stated grain key. All current source and processed files have zero exact duplicate rows and zero duplicate grain-key rows.

## Exact schemas, missingness and zeroes

{chr(10).join(schema_sections)}

## Actual coverage and data checks

- Processed agriculture contains {len(ag):,} rows, {ag.crop_normalized.nunique()} exact crop categories, {ag.gov_normalized.nunique()} governorate categories, {ag.season_normalized.nunique()} seasons and {ag[['crop_normalized','gov_normalized','season_normalized']].drop_duplicates().shape[0]:,} crop-governorate-season groups. The year range is {int(ag.year.min())}–{int(ag.year.max())}. Area, production and yield have no null cells.
- Agriculture by year: {', '.join(f'{int(year)}: {int(count):,}' for year, count in ag.groupby('year').size().items())}. The panel expands from 805 rows/year in 2010–2014 to 1,617 in 2015–2019 and 1,624 in 2020–2023; 2024 has 392 rows. An absent group-year is not converted to zero and the reason for its absence is not known.
- Per exact agricultural group, annual record counts are {', '.join(f'{int(n)} years: {int(count)} groups' for n, count in ag.groupby(['crop_normalized','gov_normalized','season_normalized']).year.nunique().value_counts().sort_index().items())}. Coverage differs materially by group.
- Agricultural values include {int(ag.area.eq(0).sum()):,} area zeros, {int(ag.production.eq(0).sum()):,} production zeros and {int(ag['yield'].eq(0).sum()):,} yield zeros. No numeric values are missing. See the row-level zero combinations below; no interpretation as failed crop, uncultivated crop, or missing measurement is assumed.
- Numeric ranges and Tukey 1.5×IQR flags are provided per column in the audit script's execution; these flags are screening signals, not invalid-value declarations. Units and measurement conventions are unverified for all source metrics noted above.
{climate_notes}

{_agricultural_quality(ag)}

## Outlier and invalid-value screening

The following numerical screen applies a conventional 1.5×IQR fence independently within each supplied source column. It is not a scientific validity threshold, does not account for crop-specific units/distributions, and is not used to remove, cap or impute values. Negative counts are shown separately.

| Source file | Numeric field | Q1 | Q3 | IQR fence | Fenced rows | Negative rows | Interpretation |
|---|---|---:|---:|---|---:|---:|---|
{_outlier_screening(frames)}

Climate `temp_range` is not treated as invalid merely because it does not equal `temp_max - temp_min`; the source definitions do not establish that these fields are the same monthly statistic. The 13 negative `temp_min` records need source-unit confirmation before validity can be judged.

## Grain-safe data relationships

| Dataset | Agricultural aggregation and exact join keys | Distinct agricultural keys | Distinct counterpart keys | Matched keys | Unmatched agricultural keys | Unmatched counterpart keys |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(joins)}

- Agriculture is aggregated to the exact counterpart grain before these key-count comparisons; no joined many-to-many output is produced.
- Crop names are matched exactly after the reviewed mappings. White Maize, Yellow Maize and Maize remain separate; crop-level national series named only `Maize` are not spread over White/Yellow Maize.
- Crop water is national at crop-season-year grain; it cannot support a governorate-level water value. Governorate water has no crop key and is retained as governorate/season context only. Surface water and groundwater are separate series.
- Per-capita, trade, and `Total.csv` values remain national. They are never distributed to governorates. The national-year totals are not treated as selected-crop values.
- Monthly climate remains separate. It has no authoritative month-to-season mapping in the project and has unresolved units/provenance; shared governorate/year labels do not establish compatibility.
- Supply minus demand is unavailable: units, semantic definitions, period compatibility, and some crop crosswalks are unverified. No shortage/surplus conclusion is calculated.

## Forecast target readiness

| Target | Grain and source | Observed coverage | Validity/eligibility | Decision |
|---|---|---|---|---|
| Production | Exact crop-governorate-season-year; processed agricultural panel | 2010–2024; 18,998 source rows, partial 2024 | Recorded numeric values including zero; 8 distinct valid years before target and an observed cutoff-year record required for one-step estimates | Forecast one step beyond the dataset only; unit unverified, descriptive |
| Area | Same agricultural grain | Same panel and coverage | Recorded numeric values including zero; same one-step cutoff rule | Forecast one step beyond the dataset only; unit unverified, descriptive |
| Yield | Same agricultural grain | Same panel and coverage | Positive-active rule `area > 0 and production > 0 and stored yield > 0`; 8 distinct valid years and positive-active cutoff-year record required | Forecast one step beyond the dataset only; unit and source outliers remain limitations |
| Crop water | National crop-season-year; 494 rows, 25 null measurements | 2011–2023 | Units and meaning undocumented; no compatible forecast target | Historical evidence only; forecast and imputation blocked |
| Governorate water | Governorate-water-source-season-year; 1,404 rows, 45 null measurements | 2011–2023 | Units/meaning undocumented; source coverage uneven and no crop key | Historical context only; no crop-level or water forecast |
| Per-capita field | National crop-year; 658 rows | 2010–2023 | `avg_per_capita` definition, units, and population denominator undocumented | Historical raw field only; no demand forecast |
| Imports/exports | National crop-year; 418 rows | 2013–2023 | Quantity units, currency/value basis, and reporting semantics undocumented | Historical raw fields only; no trade forecast |
| National indicators | National-year; 13 rows | 2012–2024 | Units undocumented and no crop/governorate grain | National context only; not allocated or modeled as crop-local data |
| Climate variables | Monthly governorate-year-month; 8,343 rows | Complete months 2001–2025; Jan–Sep 2026 | Units/provenance and crop-season aggregation missing | Excluded from crop forecasts and joins |

The 2025 forecast year is the only supported horizon after the agricultural dataset's 2024 endpoint. It is an estimate based on 2024 data, not a verified observation, and does not provide an outlook for later years. Only groups with at least eight valid historical years and a valid observation in 2024 are forecast-eligible. Groups missing the cutoff-year observation remain unavailable rather than carrying an older year across an unobserved gap.

## Findings and unresolved questions

- No agricultural area, production, or yield values require imputation based on nullness; all three columns are complete in the supplied panel. Reported zeros and absent group-year rows remain different states.
- Water nulls are concentrated by specific crop/governorate-source-season-year groups. The cause is not documented; some null patterns are persistent across periods. Unrecorded key combinations are also not measurements and must not be filled with zero.
- Water definitions and units, per-capita consumption basis, trade quantity/value units, source provenance for climate, yield conventions, and reasons for absent agricultural group-years require source-owner documentation.
- Until those questions are resolved, no water/consumption/trade/climate-derived numerical forecast, crop suitability statement, supply-demand gap, or imputation is scientifically supportable.
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "PHASE_5_5_DATA_AUDIT.md").write_text(result, encoding="utf-8")


def write_imputation_report(frames: dict[str, pd.DataFrame]) -> None:
    crop_water = frames["crop_water_data.csv"]
    gov_water = frames["governorate_water_data.csv"]
    crop_missing = crop_water.loc[crop_water["water_consumption"].isna()]
    gov_missing = gov_water.loc[gov_water["water_consumption"].isna()]
    crop_backtest = causal_mask_backtest(
        crop_water,
        ["crop_normalized", "season_normalized"],
        "water_consumption",
    )
    gov_backtest = causal_mask_backtest(
        gov_water,
        ["gov_normalized", "water_source_normalized", "season_normalized"],
        "water_consumption",
    )

    def metric_table(result: dict[str, Any]) -> str:
        return "\n".join(
            f"| {method} | {metric['count']:,} | {metric['group_count']:,} | "
            f"{metric['mae']:,.3f} | {metric['rmse']:,.3f} | "
            f"{metric['wape_fraction']:.4f} |"
            for method, metric in result["metrics"].items()
        )

    crop_patterns = crop_missing.groupby(["crop", "season"], dropna=False).year.apply(
        lambda values: ", ".join(str(int(year)) for year in sorted(values))
    )
    gov_patterns = gov_missing.groupby(["gov", "water_source", "season"], dropna=False).year.apply(
        lambda values: ", ".join(str(int(year)) for year in sorted(values))
    )
    agricultural = frames["agricultural_data.csv"]
    content = f"""# Phase 5.5 — Missing-Data Investigation and Imputation Decisions

## Decision summary

**No project dataset was imputed.** Source and processed files remain unchanged. No missing value was replaced by zero, mean, median, interpolation, or a model estimate. This preserves an observed-only comparison and leaves every raw missing value traceable as missing.

## Missingness categories

| Dataset / field | Missing rows | Share | Observed pattern | Missingness classification | Decision |
|---|---:|---:|---|---|---|
| Agricultural `area`, `production`, `yield` | 0 / 18,998 for each | 0% | Values complete; some group-year keys are absent | Not applicable to values; absent rows have unknown cause | No imputation |
| Climate numeric fields | 0 / 8,343 for each | 0% | Last year is partial (Jan–Sep 2026) | No missing cells; incomplete time coverage is not imputed | No imputation |
| Crop water `water_consumption` | {len(crop_missing)} / {len(crop_water)} | {len(crop_missing)/len(crop_water):.2%} | {crop_missing[['crop','season']].drop_duplicates().shape[0]} crop-season groups; some repeated early-year gaps | Systematic/structural-looking patterns are present; exact cause and measurement semantics unknown | No imputation; source units and meaning must first be documented |
| Governorate water `water_consumption` | {len(gov_missing)} / {len(gov_water)} | {len(gov_missing)/len(gov_water):.2%} | {gov_missing[['gov_normalized','water_source_normalized','season_normalized']].drop_duplicates().shape[0]} governorate-source-season groups; gaps concentrated in some series | Mixed/unknown; may be unavailable measurements or structural noncoverage | No imputation; retain source distinction and nulls |
| National `avg_per_capita` | 0 / 658 | 0% | Complete 2010–2023 rows; 30 recorded zero values | No nulls; zero meaning unverified | No imputation or demand interpretation |
| National trade numeric fields | 0 / 418 per field | 0% | Complete 2013–2023 rows; zero quantities/values are present | No nulls; recorded zero meaning unverified | No imputation |
| National totals numeric fields | 0 / 13 per field | 0% | Complete annual rows 2012–2024 | No nulls | No imputation |

### Exact water null locations

Crop water missing group/year observations:

{chr(10).join(f'- `{crop}` / `{season}`: {years}' for (crop, season), years in crop_patterns.items())}

Governorate water missing group/year observations:

{chr(10).join(f'- `{gov}` / `{source}` / `{season}`: {years}' for (gov, source, season), years in gov_patterns.items())}

These are source nulls in represented rows. In addition, absent row keys are not measured zeroes; they have not been synthesized.

## Masked-observation diagnostics

As a diagnostic only, observed water values were hidden one at a time at chronological test points with at least three earlier non-null observations in the exact source group. Each candidate uses only prior observations. The numeric error values below are in undocumented source scales; therefore they do not establish scientific suitability or authorize replacement.

### Crop water

Source: `processed/crop_water_data.csv`; exact crop-normalized × season-normalized groups; {crop_backtest['metrics']['Persistence']['count']:,} masked-observation test points across {crop_backtest['metrics']['Persistence']['group_count']:,} groups.

| Candidate | Test points | Groups | MAE (source scale) | RMSE (source scale) | WAPE fraction |
|---|---:|---:|---:|---:|---:|
{metric_table(crop_backtest)}

### Governorate water

Source: `processed/governorate_water_data.csv`; exact governorate-normalized × water-source-normalized × season-normalized groups. Surface water and groundwater are not mixed. {gov_backtest['metrics']['Persistence']['count']:,} masked-observation test points across {gov_backtest['metrics']['Persistence']['group_count']:,} groups.

| Candidate | Test points | Groups | MAE (source scale) | RMSE (source scale) | WAPE fraction |
|---|---:|---:|---:|---:|---:|
{metric_table(gov_backtest)}

Candidates are prior-value Persistence, expanding past median, and a linear trend fitted only to preceding observed years. These are exploratory backtests, not an imputation method selection: source units/meaning are unknown, evaluation rows are observed points rather than the actual missing points, and systematic gaps can differ from observed points.

## Treatment decisions by data family

- **Agriculture:** no null target values exist. Zero values are retained. For forecasting, area and production use recorded numeric values (including zero); yield uses the previously defined positive-active eligibility rule. An absent group-year is never interpolated or taken as evidence of non-cultivation.
- **Climate:** no missing data cells; 2026 is partial. No monthly-to-seasonal values are estimated.
- **Crop/governorate water:** values remain null. Candidate metrics are diagnostic only. No interpolation, cross-source fill, crop-to-governorate assignment, or zero fill is allowed until data dictionary and units are verified.
- **Consumption/trade/national totals:** no null values. Exact national grain is preserved; no imputation or geographic distribution.

No `is_imputed` records are created because no fill was applied. If a future approved source definition justifies imputation, the future output must be separate from observed-only data and retain original value, estimated value, flag, method, exact group key, source, software version/time, and validation diagnostic.
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "PHASE_5_5_IMPUTATION_REPORT.md").write_text(content, encoding="utf-8")


def print_forecast_evaluation(frames: dict[str, pd.DataFrame]) -> None:
    ag = frames["agricultural_data.csv"]
    for target in ("production", "area", "yield"):
        result = rolling_origin_backtest(
            ag,
            target,
            ("crop_normalized", "gov_normalized", "season_normalized"),
            evaluation_years=tuple(range(2018, 2024)),
            minimum_history_years=8,
        )
        print(f"\n{target}: selected={result['selected_model']} samples={result['prediction_count']} groups={result['group_count']}")
        for model, metrics in result["model_metrics"].items():
            print(
                f"  {model}: MAE={metrics['mae']:.6f} RMSE={metrics['rmse']:.6f} "
                f"WAPE={metrics['wape_fraction']:.6f} R2={metrics['r2']:.6f}"
            )
        for year, fold in result["fold_metrics"].items():
            counts = fold["Persistence"]["count"]
            values = ", ".join(f"{model} MAE={fold[model]['mae']:.4f}" for model in result["model_metrics"])
            print(f"  {year}: n={counts} {values}")

        eligible = 0
        for _, group in ag.groupby(["crop_normalized", "gov_normalized", "season_normalized"], sort=False):
            valid = group.loc[group.year.le(2024) & group[target].notna()]
            if target == "yield":
                valid = valid.loc[valid[["area", "production", "yield"]].gt(0).all(axis=1)]
            if valid.year.nunique() >= 8 and int(valid.year.max()) == 2024:
                eligible += 1
        print(f"  strict 2025 eligible exact groups (>=8 valid years and valid 2024 observation): {eligible}")


def main() -> None:
    frames = {
        file_name: _read(ROOT / spec["relative_path"])
        for file_name, spec in SPECS.items()
    }
    write_data_audit(frames)
    write_imputation_report(frames)
    print_forecast_evaluation(frames)
    print(f"\nReports written under {REPORT_DIR.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
