# Data Audit

## Audit Scope

This audit covers the seven CSV files discovered under `Data/`. Original files were not modified. The audit was generated from observable file shapes, schemas, null counts, duplicate counts, categorical coverage, and cross-dataset key overlap.

## Dataset Inventory

| Dataset | Rows | Columns | Schema | Missing values | Duplicate rows | Years | Geography/Categories |
|---|---:|---:|---|---|---:|---|---|
| `Agricultural_Data_Cleaned.csv` | 18,998 | 7 | `crop` string; `gov` string; `year` integer; `season` string; `area` float; `production` float; `yield` float | 0% | 0 | 2010-2024 | 58 crops; 28 governorates; 3 seasons |
| `egypt_climate_clean.csv` | 8,343 | 22 | `governorate`, `year`, `month`, plus 19 numeric climate and soil-moisture-related columns | 0% | 0 | 2001-2020 | 27 governorates; 12 months |
| `cleaned_capita.csv` | 658 | 3 | `crop` string; `year` integer; `avg_per_capita` float | 0% | 0 | 2010-2023 | 47 crops |
| `cleaned_imports_exports.csv` | 418 | 6 | `crop` string; `year` integer; 4 integer trade quantity/value columns | 0% | 0 | 2013-2023 | 38 crops |
| `Total.csv` | 13 | 7 | `year` integer; six numeric national aggregate columns | 0% | 0 | 2012-2024 | National level |
| `Water_Consumption_Crops_clean.csv` | 494 | 4 | `crop` string; `season` string; `year` integer; `water_consumption` float | 5.06% (25 values) | 0 | 2011-2023 | 26 crops; 3 seasons |
| `Water_Consumption_GOV_clean.csv` | 1,404 | 5 | `gov` string; `water_source` string; `season` string; `year` integer; `water_consumption` float | 3.21% (45 values) | 0 | 2011-2023 | 26 governorates; 2 water sources; 4 seasons |

## Agricultural Production Dataset

`Agricultural_Data_Cleaned.csv` contains crop, governorate, year, season, cultivated area, production, and yield.

- Seasons: `Winter`, `Summer`, `Perennial`.
- Governorates: 28, including `Noubariya`.
- Crops: 58.
- Year coverage: 2010-2024.
- Zero-valued area: 4,795 rows.
- Zero-valued production: 4,852 rows.
- Zero-valued yield: 4,884 rows.

These zero values represent a significant data characteristic and may mean no cultivated area or no recorded production rather than a normal positive measurement. They must not be blindly interpreted or imputed.

## Climate Dataset

`egypt_climate_clean.csv` contains monthly observations for 27 governorates from 2001-2020. The climate fields include temperature, precipitation, humidity, radiation, wind, pressure, precipitable water, and four `gwet*` indicators. Units and provenance for some indicators are not documented in the CSV headers.

Available governorates include the 27 agricultural governorates shared with the production data except `Noubariya`. `Noubariya` exists only in the agricultural dataset.

## Water Consumption Datasets

### Crop water

`Water_Consumption_Crops_clean.csv` has 494 crop-season-year observations from 2011-2023.

- 26 crop categories.
- 23 crop names overlap with the agricultural dataset.
- `Maize`, `vegetables`, and `Other varieties` do not directly match agricultural crop names and require documented aggregation or normalization.
- Missing values: 25 of 494.
- Missingness is concentrated in `Alfalfa`, `Green Fodder`, `Medical, Aromatic Plant`, `Other varieties`, and `Sesame`.
- The unit of `water_consumption` is not stated in the file.
- It is not safe to assume cubic meters, million cubic meters, or per-feddan measurements.

### Governorate water

`Water_Consumption_GOV_clean.csv` has 1,404 observations from 2011-2023.

- 26 governorates.
- `Surface_Water` has 1,144 records.
- `Groundwater` has 260 records.
- Missing values: 45 of 1,404.
- 29 missing surface-water values and 16 missing groundwater values.
- `Perennial` is present in addition to `Winter`, `Summer`, and `Nile season`.
- The unit of `water_consumption` is not stated.

## National Aggregate Dataset

`Total.csv` contains 13 annual national observations from 2012-2024:

- Cropped area
- Cultivated area
- Total agricultural water use
- Irrigation water used at field level
- Total agro-food exports
- Total agro-food imports

The file is suitable for long-term national trend charts, but only 13 points are available. Units are not stated in the headers; external documentation or source metadata is required before calculating water-productivity formulas.

## Consumption and Trade Auxiliary Data

- `cleaned_capita.csv`: 658 crop-year rows, 47 crops, 2010-2023.
- `cleaned_imports_exports.csv`: 418 crop-year rows, 38 crops, 2013-2023.

These datasets are usable for demand, consumption, and trade context but do not contain governorate or season fields. They must not be joined directly to the crop recommendation ranking as a substitute for agronomic suitability.

## Missing Data Percentages

Only the water datasets contain missing values:

| Dataset | Missing cells | Percentage of all cells |
|---|---:|---:|
| Crop water | 25 | 5.06% of `water_consumption` values |
| Governorate water | 45 | 3.21% of `water_consumption` values |

No duplicate records were detected in any dataset.

## Data Coverage by Governorate

The agricultural dataset covers 28 governorates. Climate coverage shares 27 names, with `Noubariya` absent. Governorate water coverage includes 26 names and should be reconciled against the production naming set before joining.

## Data Coverage by Crop

Crop overlap is strongest between agricultural production and crop water, but incomplete:

- 23 exact crop names overlap.
- 35 crop names exist in agricultural data but not in crop water data.
- 3 crop categories exist in water data but not under exact agricultural names.

Consumption and trade datasets also provide additional crop names, so exact-name coverage varies and joins must be validated rather than assumed.

## Data Coverage by Season

- Agricultural: `Winter`, `Summer`, `Perennial`.
- Crop water: `Winter`, `Summer`, `Nile season`.
- Governorate water: `Winter`, `Summer`, `Nile season`, `Perennial`.

No `Nile season` is present in the agricultural production data, and water `Perennial` does not align exactly with all crop-season naming until inspected row-by-row.

## Potential Relationships

Supported joins:

1. Agricultural production + crop water by exact normalized `crop`, `year`, and compatible season.
2. Agricultural production + governorate water by exact normalized governorate, year, and compatible season.
3. Agricultural production + climate by governorate and year; months must be season-aggregated transparently.
4. Agricultural crop + capita/consumption and trade datasets by exact normalized crop and year.
5. National aggregate trends by year.

Join limitations:

- Climate is monthly and must be aggregated by a documented season mapping.
- Production is crop-governorate-year-season; climate and water may have mismatched grains.
- Water units and definitions are unknown.
- Crop names and season labels require normalized dictionaries.
- Governorate data may contain naming variants such as `New Vally`.

## Feasible Initial Predictions

Supported:

- Crop production and yield forecasting using the 2010-2024 governorate/crop/year/season panel.
- Historical crop suitability rankings using yield stability, production, cultivated area, and data availability.
- Governorate ranking for crops with adequate historical observations.
- Crop-level water trend analysis for 23 exact-name overlaps.
- Governorate water trend analysis for 2011-2023.
- Monthly climate trend analysis and governorate-season climate summaries.
- National trend forecasting for 13 annual observations, with high uncertainty.
- Trade and consumption trend context for 2013-2023 and 2010-2023 respectively.

Not currently defensible:

- Calibrated probability of agricultural success: no explicit success label exists.
- Production prediction for every crop-governorate combination: some combinations contain no observations or only zero records.
- Per-feddan water consumption: area and water-unit compatibility is not established.
- Water savings percentages: no intervention or baseline experiment data exists.
- Long-term climate outcomes: monthly historical climate observations are not a reliable substitute for a climate model or a future weather provider.
- Scientifically established crop-climate tolerances: no agronomic tolerance table is provided.

## Initial Data Limitations

- Missing units and source metadata for water and national aggregate columns.
- No soil-classification table identified.
- No irrigation-method target table identified.
- No explicit crop season-tolerance table or crop coefficient table.
- Climate coverage ends in 2020, while much production/water data continues to 2023-2024.
- The production and climate datasets do not fully overlap over all years.
- Some season, crop, and governorate categories require normalization.
- Zero observations and missing water values require row-level documentation before model training.
- No explicit labeled success/outcome field exists.
