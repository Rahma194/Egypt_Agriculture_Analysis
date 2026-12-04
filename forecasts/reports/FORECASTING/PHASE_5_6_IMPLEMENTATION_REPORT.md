# Phase 5.6 — Adaptive Multi-Model Forecasting

> **Current status:** This document records a superseded four-year forecasting pipeline. The application currently reads [`integrated_crop_forecasts_2025_2027.csv`](../../processed/integrated_crop_forecasts_2025_2027.csv) and shows forecasts through 2027. Leaving the governorate blank now requests an Egypt-wide aggregation; its coverage is shown in the UI, and its accuracy has not been independently backtested. The historical evaluation figures below remain as evidence from this phase, not a description of the current application behavior.

## Summary

The crop outlook now selects a non-Persistence method separately for each factor and forecast horizon. Persistence is retained only as an offline benchmark. The API and Forecasts page expose the selected method, horizon, historical WAPE, MAE/RMSE metadata, evaluation count, and an explanation. The page is bilingual, allows choosing a range through 2030, and defaults to 2025–2028, the furthest range supported by four-year backtests from the current 2024 data cutoff.

The current crop and water/trade context files end at 2024. Four-year recursive forecasts are available where their factor history and required prior-year features support them. Years 2029–2030 are explicitly unavailable because their horizons exceed the evaluated four-year range. No source row was added for 2025 or 2026.

## Models and selection

The evaluated non-Persistence candidates are Median3, Damped Trend, ETS, and Ridge regression. The selector uses WAPE as its primary score, requires at least eight common chronological evaluation predictions, and prefers the simpler method when WAPE is within 2% of the best. Models are compared on identical samples for each factor and horizon. Inputs and preprocessing are fitted only from records available at each historical forecast origin; multi-year validation is recursive and never uses future actuals as intermediate predictions. Imputed target rows are excluded from scoring.

Evaluation used two fixed historical origins (2017 and 2018), with targets through 2022. This yielded 550 common observations for each agricultural factor/horizon in the evaluation output generated at that time. The old evaluation and 2025–2030 forecast CSVs have since been removed because they are not used by the current application. Model selection ended at 2022; 2023–2024 target years were not used to choose candidates.

Ridge is a pooled factor model using the 36 lagged factors, year, time since the prior row, and one-hot crop/governorate/season features. Preprocessing is fitted inside each temporal fold. If a needed future factor is unavailable, Ridge returns no estimate for that prediction.

XGBoost is implemented as an optional pooled model per factor with conservative settings (depth 3, 140 trees, learning rate 0.035, row/column subsampling, L1/L2 regularization, fixed seed). It was **not evaluated** in this environment: the installed Python runtime has no `xgboost` package. The evaluation file records this dependency status and zero XGBoost evaluation observations. It was not silently treated as a successful candidate.

## Agricultural results

The tables report the selected method and its WAPE/MAE/RMSE alongside Persistence WAPE. Error units remain the source field's numeric scale; the project has no authoritative unit documentation. `n` is the common number of historical out-of-sample predictions for each method comparison.

| Indicator | Horizon | Selected method | WAPE | MAE | RMSE | Persistence WAPE | n |
|---|---:|---|---:|---:|---:|---:|---:|
| Production | 1 year | Median3 | 10.971% | 15,819.744 | 62,155.375 | 14.147% | 550 |
| Production | 2 years | Median3 | 9.630% | 14,213.111 | 44,916.278 | 11.819% | 550 |
| Production | 3 years | Median3 | 12.578% | 19,148.354 | 68,499.199 | 14.759% | 550 |
| Production | 4 years | Median3 | 13.078% | 20,382.772 | 70,007.813 | 16.766% | 550 |
| Area | 1 year | Median3 | 11.248% | 2,299.071 | 10,063.906 | 19.255% | 550 |
| Area | 2 years | Median3 | 10.138% | 2,199.320 | 6,802.011 | 15.986% | 550 |
| Area | 3 years | Median3 | 12.170% | 2,686.756 | 8,636.730 | 18.408% | 550 |
| Area | 4 years | Median3 | 17.875% | 4,064.520 | 15,364.062 | 23.860% | 550 |
| Yield | 1 year | Median3 | 18.463% | 0.831745 | 3.874249 | 14.700% | 550 |
| Yield | 2 years | Median3 | 24.035% | 1.075046 | 4.282733 | 21.683% | 550 |
| Yield | 3 years | Median3 | 29.326% | 1.277336 | 4.766746 | 26.838% | 550 |
| Yield | 4 years | Median3 | 28.720% | 1.274601 | 4.766122 | 30.286% | 550 |

Median3 wins selection for all three agricultural targets at the four displayed horizons. It beats the Persistence benchmark on production and area in these comparisons. For yield, Persistence has lower WAPE at horizons one through three; Median3 has lower WAPE at horizon four. Persistence remains a benchmark and is not used for final predictions. These results do not establish future accuracy. A Median3 forecast can stay flat when the recent median stays flat; values are not changed artificially to force annual growth.

Across all 36 factors, selected-method counts by horizon are:

| Horizon | Median3 | Damped Trend | ETS | Ridge | XGBoost |
|---:|---:|---:|---:|---:|---:|
| 1 year | 24 | 7 | 5 | 0 | 0 |
| 2 years | 28 | 4 | 4 | 0 | 0 |
| 3 years | 26 | 7 | 3 | 0 | 0 |
| 4 years | 28 | 4 | 3 | 1 | 0 |

## Forecast availability and API

- The crop outlook returns requested calendar years through 2030. With cutoff 2024, 2025–2028 are the supported one- through four-year horizons; 2029–2030 return `status: unavailable` and null values.
- Eligibility is evaluated per crop/governorate/season group. Insufficient history, missing cutoff records, invalid output, or missing recursive explanatory factors remain unavailable; no Persistence fallback is used.
- The former `/api/v1/forecasts/persistence` route remains callable for compatibility but now delegates to the adaptive outlook and returns its selected method. It no longer returns a Persistence-generated estimate.
- The interface displays the selected method and historical WAPE in English and Arabic. This metadata is shown for agricultural cards and the forecastable crop-water/trade context, and now also appears beside each available climate and national indicator value. Its range selector supports any start/end selection up to 2030 and defaults to 2028, the furthest supported year. Light, dark, and system themes remain supported.
- A representative Wheat / Beheira / Winter API request returned 2025–2028 production 771,767, area 255,121, and yield 3.0251 (each by year in this particular series); the response marked 2029–2030 unavailable. The flat values follow the selected Median3 model and historical records, not an injected growth assumption.
- Water, national consumption, trade, climate, and other factor forecasts retain their original crop, governorate, or national scope. Each integrated series response carries method and evaluation metadata; a missing required future factor is not filled with a fabricated prediction.

## Integrity and validation

At the time, two derived outputs were generated: the 2025–2030 forecast history and the factor/horizon evaluation CSV. Those two unused files have since been removed. Original datasets, existing processed source CSVs, and existing model artifacts were not written by this phase. SHA-256 values for the cleaned agricultural CSV, processed agricultural CSV, and existing production/yield artifacts match the Phase 5.5 integrity record.

- Backend suite: first complete run reported 73 passed and 4 failed; all four failures were stale expectations exposed by the new unavailable-horizon / no-Persistence behavior. The affected tests were rerun after correction and passed (the final remaining assertion passed separately). After the final climate/national metadata addition, Python compilation and a focused set of forecasting tests passed (8 passed, 5 deselected). The full suite was not rerun, following the fast-mode instruction.
- Frontend suite: first run reported 14 passed and one stale default-year assertion. The affected Forecasts screen tests passed after the update (5 passed); the other test files passed in the initial run.
- TypeScript check and production build: passed after the final UI change. The existing Vite chart-chunk advisory remains informational. Lint passed with four pre-existing `no-useless-escape` warnings in `src/App.test.tsx`.
- Arabic/English labels and RTL direction, plus light/dark/system theme behavior, remain covered by the existing screen/application tests.
- Actual API workflow: Wheat / Beheira / Winter returned the four supported annual estimates and explicit unavailable 2029–2030 results. The compatibility route returned Median3 and the same adaptive value, not Persistence.

The source hashes were rechecked after generation; the report does not claim that an uninstalled XGBoost implementation was evaluated. WAPE and short rolling-origin results are historical comparisons, not probabilities or guarantees.

Phase 5.6 only. No later phase was started.
