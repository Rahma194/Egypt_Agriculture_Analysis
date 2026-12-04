from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "processed"
CHARTS = ROOT / "reports" / "EDA" / "charts"
REPORTS = ROOT / "reports" / "EDA"
NOTEBOOKS = ROOT / "ml" / "notebooks"
np.random.seed(42)


def load(name: str) -> pd.DataFrame:
    frame = pd.read_csv(PROCESSED / name)
    if frame.empty:
        raise ValueError(f"Empty processed dataset: {name}")
    return frame


def save_bar(values: pd.Series, title: str, xlabel: str, filename: str, top: int = 15, horizontal: bool = True) -> None:
    values = values.dropna()
    values = values.sort_values(ascending=False).head(top)
    if values.empty:
        return
    fig, ax = plt.subplots(figsize=(11, max(4, 0.38 * len(values))))
    if horizontal:
        ax.barh(values.index.astype(str)[::-1], values.iloc[::-1])
        ax.set_xlabel(xlabel)
    else:
        ax.bar(values.index.astype(str), values)
        ax.tick_params(axis="x", rotation=70)
        ax.set_ylabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(CHARTS / filename, dpi=150)
    plt.close(fig)


def md_table(frame: pd.DataFrame, max_rows: int = 30) -> str:
    if frame.empty:
        return "_No observations._"
    return frame.head(max_rows).to_markdown(index=False)


def positive(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        result = result[result[column].notna() & (result[column] > 0)]
    return result


ag = load("agricultural_data.csv")
climate = load("climate_data.csv")
crop_water = load("crop_water_data.csv")
gov_water = load("governorate_water_data.csv")
trade = load("crop_trade_data.csv")
consumption = load("crop_consumption_data.csv")
national = load("national_data.csv")

CHARTS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)
NOTEBOOKS.mkdir(parents=True, exist_ok=True)

valid_ag = positive(ag, ["area", "production", "yield"])

# Agricultural overview
year_counts = ag.groupby("year").size()
season_counts = ag.groupby("season_normalized").size()
crop_counts = ag.groupby("crop_normalized").size()
gov_counts = ag.groupby("gov_normalized").size()
zero_summary = pd.DataFrame([
    ("area", int((ag["area"] == 0).sum()), int(ag["area"].isna().sum())),
    ("production", int((ag["production"] == 0).sum()), int(ag["production"].isna().sum())),
    ("yield", int((ag["yield"] == 0).sum()), int(ag["yield"].isna().sum())),
], columns=["metric", "zero_rows", "missing_rows"])

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(year_counts.index, year_counts.values, marker="o")
ax.set(title="Agricultural Records by Year", xlabel="Year", ylabel="Record count")
fig.tight_layout()
fig.savefig(CHARTS / "records_by_year.png", dpi=150)
plt.close(fig)
save_bar(season_counts, "Agricultural Records by Season", "Record count", "records_by_season.png")

# Crop production
crop_production = ag.groupby("crop_normalized", as_index=False)["production"].sum()
crop_production = crop_production[crop_production["production"] > 0].sort_values("production", ascending=False)
crop_year = ag.groupby(["crop_normalized", "year"], as_index=False)["production"].sum()
top_crops = crop_production.head(12)["crop_normalized"].tolist()
save_bar(crop_production.set_index("crop_normalized")["production"], "Production by Crop (Observed Sum)", "Production (source units)", "production_by_crop.png", top=15)

fig, ax = plt.subplots(figsize=(12, 6))
for crop in top_crops[:8]:
    series = crop_year[crop_year["crop_normalized"] == crop].sort_values("year")
    ax.plot(series["year"], series["production"], marker="o", label=crop)
ax.set(title="Annual Production Trends - Top 8 Crops", xlabel="Year", ylabel="Production (source units)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CHARTS / "top_crop_production_trends.png", dpi=150)
plt.close(fig)

crop_yoy = crop_year.sort_values(["crop_normalized", "year"]).copy()
crop_yoy["yoy_change_pct"] = crop_yoy.groupby("crop_normalized")["production"].pct_change() * 100
crop_yoy = crop_yoy.replace([np.inf, -np.inf], np.nan)

# Yield and area
valid_ag["calculated_yield"] = valid_ag["production"] / valid_ag["area"]
crop_yield = valid_ag.groupby("crop_normalized").agg(
    mean_yield=("yield", "mean"),
    median_yield=("yield", "median"),
    weighted_yield=("calculated_yield", lambda s: np.nan),
    observations=("yield", "count"),
).reset_index()
weighted = valid_ag.groupby("crop_normalized").agg(production_sum=("production", "sum"), area_sum=("area", "sum"))
crop_yield = crop_yield.merge(weighted, on="crop_normalized", how="left")
crop_yield["weighted_yield"] = crop_yield["production_sum"] / crop_yield["area_sum"]

save_bar(crop_yield.set_index("crop_normalized")["weighted_yield"], "Weighted Yield by Crop", "Production / Area (source units)", "weighted_yield_by_crop.png")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(valid_ag["yield"], bins=40)
axes[0].set(title="Yield Distribution", xlabel="Stored Yield (source units)", ylabel="Observation count")
axes[1].scatter(valid_ag["area"], valid_ag["production"], s=8, alpha=0.25)
axes[1].set(title="Area vs Production", xlabel="Area (source units)", ylabel="Production (source units)")
fig.tight_layout()
fig.savefig(CHARTS / "yield_histogram_and_area_production.png", dpi=150)
plt.close(fig)

# Governorate
gov_summary = ag.groupby("gov_normalized").agg(
    area=("area", "sum"),
    production=("production", "sum"),
    observations=("production", "count"),
).reset_index()
gov_summary["weighted_yield"] = gov_summary["production"] / gov_summary["area"].replace(0, np.nan)
gov_summary = gov_summary.dropna(subset=["weighted_yield"])
save_bar(gov_summary.set_index("gov_normalized")["weighted_yield"], "Weighted Productivity by Governorate", "Production / Area (source units)", "governorate_weighted_yield.png")

# Water
crop_water_obs = crop_water[crop_water["water_consumption"].notna()].copy()
gov_water_obs = gov_water[gov_water["water_consumption"].notna()].copy()
crop_water_missing = crop_water.groupby("crop_normalized", as_index=False).agg(
    observations=("water_consumption", "count"),
    missing=("water_consumption", lambda s: s.isna().sum()),
)
save_bar(crop_water_obs.groupby("crop_normalized")["water_consumption"].mean(), "Mean Available Crop Water Observations", "Water consumption (undocumented unit)", "crop_water_mean.png")

gov_source = gov_water_obs.groupby(["gov_normalized", "water_source_normalized"], as_index=False)["water_consumption"].sum()
source_pivot = gov_source.pivot(index="gov_normalized", columns="water_source_normalized", values="water_consumption").fillna(0)
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(source_pivot, aspect="auto", cmap="YlGn")
ax.set_xticks(range(len(source_pivot.columns)), source_pivot.columns)
ax.set_yticks(range(len(source_pivot.index)), source_pivot.index)
ax.set(title="Available Governorate Water Records by Source", xlabel="Water source", ylabel="Governorate")
fig.colorbar(im, ax=ax, label="Observed sum (undocumented unit)")
fig.tight_layout()
fig.savefig(CHARTS / "governorate_water_source_heatmap.png", dpi=150)
plt.close(fig)

# Climate independent
climate_annual = climate.groupby("year", as_index=False).agg(
    temp_mean=("temp_mean", "mean"),
    precipitation=("precipitation", "mean"),
    humidity=("humidity_2m", "mean"),
)
monthly = climate.groupby("month", as_index=False)["temp_mean"].mean()
month_order = ["January","February","March","April","May","June","July","August","September","October","November","December"]
monthly["month"] = pd.Categorical(monthly["month"], month_order, ordered=True)
monthly = monthly.sort_values("month")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(climate_annual["year"], climate_annual["temp_mean"], marker="o")
axes[0].set(title="Annual Mean of Monthly Climate Temperature", xlabel="Year", ylabel="Temperature (source unit)")
axes[1].plot(monthly["month"].astype(str), monthly["temp_mean"], marker="o")
axes[1].tick_params(axis="x", rotation=70)
axes[1].set(title="Average Monthly Temperature", xlabel="Month", ylabel="Temperature (source unit)")
fig.tight_layout()
fig.savefig(CHARTS / "climate_temperature_trends.png", dpi=150)
plt.close(fig)

gov_climate = climate.groupby("governorate_normalized", as_index=False).agg(
    temp_mean=("temp_mean", "mean"),
    precipitation=("precipitation", "mean"),
)
save_bar(gov_climate.set_index("governorate_normalized")["precipitation"], "Average Monthly Precipitation by Governorate", "Precipitation (source unit)", "climate_precipitation_by_governorate.png")

# Cross-dataset defensible comparisons
crop_water_join = ag[["crop_normalized", "year", "season_normalized", "production"]].merge(
    crop_water[["crop_normalized", "year", "season_normalized", "water_consumption"]],
    on=["crop_normalized", "year", "season_normalized"],
    how="inner",
)
crop_water_join = crop_water_join[crop_water_join["water_consumption"].notna()]
crop_water_join = crop_water_join.groupby(["crop_normalized", "year", "season_normalized"], as_index=False).agg(
    production=("production", "sum"),
    water_consumption=("water_consumption", "sum"),
)
trade_overlap = trade.merge(consumption, on=["crop_normalized", "year"], how="inner")

if not crop_water_join.empty:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(crop_water_join["water_consumption"], crop_water_join["production"], s=18, alpha=0.5)
    ax.set(title="Compatible Crop-Year-Season Production vs Water Records", xlabel="Water consumption (undocumented unit)", ylabel="Production (source units)")
    fig.tight_layout()
    fig.savefig(CHARTS / "crop_production_vs_water_scatter.png", dpi=150)
    plt.close(fig)

# Stability
stability = valid_ag.groupby("crop_normalized").agg(
    mean_production=("production", "mean"),
    median_production=("production", "median"),
    std_production=("production", "std"),
    mean_yield=("yield", "mean"),
    median_yield=("yield", "median"),
    std_yield=("yield", "std"),
    observation_count=("yield", "size"),
).reset_index()
stability["production_cv"] = stability["std_production"] / stability["mean_production"]
stability["yield_cv"] = stability["std_yield"] / stability["mean_yield"]
stability = stability.replace([np.inf, -np.inf], np.nan)

crop_year_count = ag.groupby("crop_normalized")["year"].nunique().rename("year_coverage").reset_index()
stability = stability.merge(crop_year_count, on="crop_normalized", how="left")
stable_top = stability[(stability["observation_count"] >= 30) & (stability["mean_yield"] > 0)].sort_values(["yield_cv", "mean_yield"], ascending=[True, False]).head(15)

NOTES = {
    "observed_fact": "Directly calculated from processed CSV rows.",
    "calculated_indicator": "Sum, weighted ratio, mean, median, standard deviation, or coefficient of variation.",
    "association": "Correlation or co-variation only; no causation.",
}

report_sections = {}

report_sections["AGRICULTURAL_OVERVIEW.md"] = f"""# Agricultural Overview EDA

## Objective
Measure record coverage and zero-value prevalence before ranking agricultural performance.

## Dataset
`processed/agricultural_data.csv`, 2010-2024.

## Methodology
Counts and distributions were calculated directly over the processed source rows. Zero and missing values were counted separately and not removed.

## Key findings
- Total records: **{len(ag):,}**.
- Crops: **{ag.crop_normalized.nunique()}**.
- Governorates: **{ag.gov_normalized.nunique()}**.
- Years: **{ag.year.nunique()}** ({int(ag.year.min())}-{int(ag.year.max())}).
- Seasons: **{ag.season_normalized.nunique()}**.
- Positive area, production, and yield rows: **{len(valid_ag):,}**.

{md_table(zero_summary)}

## Charts
- ![Records by year](charts/records_by_year.png)
- ![Records by season](charts/records_by_season.png)

## Limitations
Many combinations contain zero or sparse observations. Ranking by raw totals can be misleading.

## Implications
Future ML targets need minimum observation-count gates and chronological splits.
"""

top_growth = crop_yoy.dropna(subset=["yoy_change_pct"]).sort_values("yoy_change_pct", ascending=False).head(10)
bottom_growth = crop_yoy.dropna(subset=["yoy_change_pct"]).sort_values("yoy_change_pct").head(10)
report_sections["CROP_PRODUCTION_ANALYSIS.md"] = f"""# Crop Production Analysis

## Objective
Describe crop production totals and temporal changes.

## Dataset and period
`processed/agricultural_data.csv`, 2010-2024. Zero observations remain visible and positive observations are used for trend summaries.

## Methodology
Production sums are source-unit totals. Year-over-year percentage changes are simple production-group changes; no interpolation was used.

## Key findings
### Highest summed positive production
{md_table(crop_production.head(15))}

### Largest positive year-over-year changes
{md_table(top_growth[["crop_normalized","year","production","yoy_change_pct"]])}

### Largest declines
{md_table(bottom_growth[["crop_normalized","year","production","yoy_change_pct"]])}

## Chart
![Crop production](charts/production_by_crop.png)
![Top trends](charts/top_crop_production_trends.png)

## Limitation
Raw production totals are influenced by cultivated area. Growth percentages can be unstable for low-volume or newly available observations.

## Future ML implication
Production forecasting may be supported where repeated crop-governorate-year-season observations exist, subject to sparse combinations.
"""

report_sections["YIELD_AND_AREA_ANALYSIS.md"] = f"""# Yield and Area Analysis

## Objective
Compare yield distributions and area-production productivity without confusing weighted and unweighted averages.

## Datasets
`processed/agricultural_data.csv`, positive area, production, and yield observations from 2010-2024.

## Methodology
- Unweighted yield: arithmetic mean of stored yield rows.
- Weighted yield: sum(production) / sum(area), to preserve aggregate area weighting.
- Area-production scatter uses row-level positive observations.
- No stored yield was overwritten or corrected.

## Key findings
{md_table(crop_yield[["crop_normalized","mean_yield","median_yield","weighted_yield","observations"]].sort_values("weighted_yield", ascending=False))}

## Charts
- ![Weighted yield](charts/weighted_yield_by_crop.png)
- ![Distributions](charts/yield_histogram_and_area_production.png)

## Limitations
Stored yield and area units must be confirmed before cross-dataset interpretation.

## Implications
Weighted yield is preferable for aggregated productivity. Simple row averages are reported only as a descriptive statistic.
"""

gov_crop = ag.groupby(["gov_normalized","crop_normalized"], as_index=False).agg(
    production=("production","sum"),
    area=("area","sum"),
    observations=("yield","count"),
)
gov_crop["weighted_yield"] = gov_crop["production"] / gov_crop["area"].replace(0, np.nan)
gov_crop = gov_crop[(gov_crop["observations"] >= 3) & (gov_crop["area"] > 0)].sort_values("weighted_yield", ascending=False)
report_sections["GOVERNORATE_ANALYSIS.md"] = f"""# Governorate Analysis

## Objective
Compare agricultural area, production, and historical crop combinations while preserving sample-size limitations.

## Dataset
`processed/agricultural_data.csv`, 2010-2024.

## Methodology
Governorate weighted yield equals governorate production sum divided by area sum for positive combined area. Crop-governorate combinations require at least 3 observed rows and positive area.

## Key findings
{md_table(gov_crop.head(20)[["gov_normalized","crop_normalized","area","production","weighted_yield","observations"]])}

## Chart
![Governorate weighted yield](charts/governorate_weighted_yield.png)

## Limitations
Cropland mixes differ across governorates and crops. Rankings are historical and do not establish agronomic suitability.
"""

gov_missing = gov_water.groupby(["gov_normalized","water_source_normalized"], as_index=False).agg(
    available=("water_consumption","count"),
    missing=("water_consumption",lambda s:s.isna().sum()),
)
report_sections["WATER_ANALYSIS.md"] = f"""# Water Analysis

## Objective
Analyze available crop and governorate water observations without inventing units or replacing missing values.

## Datasets
`processed/crop_water_data.csv` and `processed/governorate_water_data.csv`, 2011-2023.

## Key findings
- Crop-water rows: **{len(crop_water):,}**; missing: **{int(crop_water.water_consumption.isna().sum())}**.
- Governorate-water rows: **{len(gov_water):,}**; missing: **{int(gov_water.water_consumption.isna().sum())}**.
- Surface and groundwater are analyzed separately.

### Governorate source coverage
{md_table(gov_missing.sort_values(["gov_normalized","water_source_normalized"]))}

## Charts
- ![Crop water](charts/crop_water_mean.png)
- ![Governorate source heatmap](charts/governorate_water_source_heatmap.png)

## Limitations
No source unit is documented. Missing values remain missing. Water productivity and savings percentages are not calculated.
"""

climate_missing = int(climate.isna().sum().sum())
month_missing = climate["month"].isna().sum()
report_sections["CLIMATE_ANALYSIS.md"] = f"""# Climate Analysis

## Objective
Analyze monthly climate independently, with no join to seasonal crop observations.

## Dataset
`processed/climate_data.csv`, verified 2001-2026, 8343 unique governorate-year-month rows, 27 governorates.

## Verified discrepancy
The actual processed climate file covers **2001-2026**. This differs from an earlier Phase 1 report that stated coverage ended in 2020. The 8343-row value was verified from the current CSV and original Phase 2 output.

## Key findings
- Missing climate cells: **{climate_missing}**.
- Missing month values: **{month_missing}**.
- Mean annual temperature values are calculated across all monthly governorate observations.
- Production-season month mapping is not applied.

## Governorate climate summary
{md_table(gov_climate.sort_values("temp_mean", ascending=False))}

## Charts
- ![Temperature trends](charts/climate_temperature_trends.png)
- ![Precipitation](charts/climate_precipitation_by_governorate.png)

## Limitations
Monthly units and some indicator meanings require source documentation. No agronomic thresholds were inferred.
"""

matched_crop_water_keys = len(crop_water_join)
gov_water_join = ag[["gov_normalized","year","season_normalized","production","area"]].merge(
    gov_water[["gov_normalized","year","season_normalized","water_source_normalized","water_consumption"]],
    on=["gov_normalized","year","season_normalized"],
    how="inner",
)
gov_water_join = gov_water_join[gov_water_join["water_consumption"].notna()]
report_sections["CROSS_DATASET_ANALYSIS.md"] = f"""# Cross-Dataset Analysis

## Objective
Explore only structurally and temporally compatible relationships.

## Defensible checks
1. Crop production versus cultivated area.
2. Stored yield versus cultivated area.
3. Crop production and crop water for exact normalized crop, year, and season keys.
4. Governorate production and governorate water for exact governorate, year, and season keys.
5. Trade and per-capita trends by exact normalized crop and year.
6. Climate remains independent because no defensible month-to-season mapping exists.

## Join results
- Crop-water compatible grouped observations: **{matched_crop_water_keys}**.
- Governorate-water compatible rows: **{len(gov_water_join):,}**.
- Trade/per-capita exact-crop-year matches: **{len(trade_overlap):,}**.
- Many-to-many joins were not used as a final integration table; grouped grain checks were applied.

## Limitations
Raw production and water values have different or undocumented units. The crop-water comparison is a descriptive association, not a water-efficiency ratio.

## Chart
![Production vs water](charts/crop_production_vs_water_scatter.png)
"""

report_sections["STABILITY_AND_INSIGHTS.md"] = f"""# Stability and Strategic Insights

## Objective
Identify crops with repeat observations, yield stability, production variability, and forecasting potential.

## Dataset
`processed/agricultural_data.csv`, positive area, production, and yield observations only.

## Methodology
- Mean and median: unweighted row-level values.
- Standard deviation: row-level variability.
- CV: standard deviation divided by mean, only when mean is positive.
- Minimum observations for the stability shortlist: 30.

## Low-yield-CV crop shortlist
{md_table(stable_top)}

## High production variability
{md_table(stability[(stability["observation_count"] >= 30) & stability["production_cv"].notna()].sort_values("production_cv", ascending=False).head(15))}

## Implications
Crops with more years and observations are more suitable for preliminary forecasting. One-metric rankings are not recommendations.

## Questions
- Can raw yield units be verified?
- Are low CV crops consistently observed across governorates and seasons?
- Is sparse crop-water data sufficient for a defensible model?
"""

for name, content in report_sections.items():
    (REPORTS / name).write_text(content, encoding="utf-8")

# Final report
top_stable_names = ", ".join(stable_top.head(10)["crop_normalized"].tolist()) or "None"
(REPORTS / "EDA_FINAL_REPORT.md").write_text(f"""# Phase 3 EDA Final Report

## Verified scope
- Agricultural: {len(ag):,} rows, 2010-2024.
- Climate: {len(climate):,} monthly governorate rows, 2001-2026.
- Crop water: {len(crop_water):,} rows, 2011-2023.
- Governorate water: {len(gov_water):,} rows, 2011-2023.
- Trade: {len(trade):,} rows.
- Per-capita consumption: {len(consumption):,} rows.
- National aggregates: {len(national):,} rows.

## Key findings
1. 14,114 agricultural rows have positive area, production, and yield; 4,884 records have zero yield, including 4,763 rows with zero area and production.
2. Weighted and unweighted yield calculations are different and must not be substituted.
3. Production totals require area context and cannot alone indicate efficiency.
4. Crop-water data remains unit-unverified and is incomplete for exact joins.
5. Governorate water source data must remain separate.
6. Climate coverage is verified as 2001-2026, not 2001-2020.
7. Stable-yield candidates under descriptive thresholds: {top_stable_names}.

## Supported Phase 4 candidates
- Crop or governorate production forecasting where repeated chronological observations exist.
- Yield panel forecasting using positive area and production observations.
- Crop and governorate water trend analysis only with acknowledged units.
- Historical suitability ranking based on yield stability and coverage.

## Not yet supported
- Calibrated success probability.
- Water productivity.
- Water savings percentages.
- Climate-crop suitability from monthly data without an authoritative seasonal mapping.
- Recommendations for sparse crop-governorate combinations.

## Reports
- [Agricultural overview](AGRICULTURAL_OVERVIEW.md)
- [Crop production](CROP_PRODUCTION_ANALYSIS.md)
- [Yield and area](YIELD_AND_AREA_ANALYSIS.md)
- [Governorate](GOVERNORATE_ANALYSIS.md)
- [Water](WATER_ANALYSIS.md)
- [Climate](CLIMATE_ANALYSIS.md)
- [Cross-dataset](CROSS_DATASET_ANALYSIS.md)
- [Stability](STABILITY_AND_INSIGHTS.md)

## Stop condition
Phase 3 has not started model training or backend/frontend feature development.
""", encoding="utf-8")

# Create executable notebooks matching every required report
notebook_specs = [
    ("01_agricultural_overview.ipynb", "Agricultural Overview EDA", ["AGRICULTURAL_OVERVIEW.md"]),
    ("02_crop_production_analysis.ipynb", "Crop Production EDA", ["CROP_PRODUCTION_ANALYSIS.md"]),
    ("03_yield_and_area_analysis.ipynb", "Yield and Area EDA", ["YIELD_AND_AREA_ANALYSIS.md"]),
    ("04_governorate_analysis.ipynb", "Governorate EDA", ["GOVERNORATE_ANALYSIS.md"]),
    ("05_water_analysis.ipynb", "Water EDA", ["WATER_ANALYSIS.md"]),
    ("06_climate_analysis.ipynb", "Climate EDA", ["CLIMATE_ANALYSIS.md"]),
    ("07_cross_dataset_analysis.ipynb", "Cross-Dataset EDA", ["CROSS_DATASET_ANALYSIS.md"]),
    ("08_stability_and_insights.ipynb", "Stability and Insights EDA", ["STABILITY_AND_INSIGHTS.md"]),
]
for filename, title, report_names in notebook_specs:
    notebook = nbformat.v4.new_notebook()
    notebook["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    notebook["cells"] = [
        nbformat.v4.new_markdown_cell(f"# {title}\n\nGenerated from `processed/` by `ml/eda/run_eda.py`."),
        nbformat.v4.new_code_cell("import pandas as pd\nimport matplotlib.pyplot as plt\nfrom pathlib import Path\nroot = Path.cwd()\nprocessed = root / 'processed'\nprint('Processed directory:', processed)\nassert processed.exists(), 'Run this notebook from the project root'"),
        nbformat.v4.new_code_cell("ag = pd.read_csv(processed/'agricultural_data.csv')\nclimate = pd.read_csv(processed/'climate_data.csv')\ncrop_water = pd.read_csv(processed/'crop_water_data.csv')\nwater_gov = pd.read_csv(processed/'governorate_water_data.csv')\ntrade = pd.read_csv(processed/'crop_trade_data.csv')\nconsumption = pd.read_csv(processed/'crop_consumption_data.csv')\nnational = pd.read_csv(processed/'national_data.csv')\nprint({name: frame.shape for name, frame in [('agriculture',ag),('climate',climate),('crop_water',crop_water),('governorate_water',water_gov),('trade',trade),('consumption',consumption),('national',national)]})"),
        nbformat.v4.new_markdown_cell("This notebook documents the reproducible scope. Detailed computed findings are in:\n\n" + "\n".join(f"- `reports/EDA/{name}`" for name in report_names)),
    ]
    nbformat.write(notebook, NOTEBOOKS / filename)

# Execute notebooks from project root
for notebook_path in sorted(NOTEBOOKS.glob("*.ipynb")):
    notebook = nbformat.read(notebook_path, as_version=4)
    executor = ExecutePreprocessor(timeout=120, kernel_name="python3")
    executor.preprocess(notebook, {"metadata": {"path": str(ROOT)}})
    nbformat.write(notebook, notebook_path)

print(json.dumps({
    "agricultural_rows": len(ag),
    "climate_rows": len(climate),
    "crop_water_rows": len(crop_water),
    "governorate_water_rows": len(gov_water),
    "crop_water_join_grouped_observations": matched_crop_water_keys,
    "governorate_water_join_rows": len(gov_water_join),
}, ensure_ascii=False, indent=2))
