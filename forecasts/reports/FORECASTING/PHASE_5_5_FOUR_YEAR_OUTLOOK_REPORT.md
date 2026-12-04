# Phase 5.5 — Four-Year Crop Outlook

> **Superseded forecasting details:** Phase 5.6 replaced the selected-model policy and forecast artifact described below. The current methods, evaluation results, and supported horizons are documented in [PHASE_5_6_IMPLEMENTATION_REPORT.md](./PHASE_5_6_IMPLEMENTATION_REPORT.md).

## Current integrated-model update (2026-11-27)

- The current forecast UI and API now expose the sequential 2025–2027 horizon. This update supersedes the earlier 2027–2030 product behavior documented below; the lower sections are retained as historical implementation notes.
- Eligible crops are the intersection of crop categories with numeric data in agriculture, crop-water, consumption, and trade: 14 crops for the current source files.
- The backend joins 36 numeric factors from all seven processed datasets: agricultural outcomes, crop water, consumption, trade, governorate water, governorate climate summaries, and national indicators. Climate and national values remain shared context at their native scopes.
- Missing historical factors are imputed within their available scope using forward fill, expanding historical medians, and a final historical-median fallback. Per-factor imputation flags and an imputation count are retained.
- The `integrated-adaptive-v2` pipeline compares a multi-factor Ridge candidate, using lagged values for all 36 joined factors, with Persistence, Median3, and DampedTrend. It selects a method per factor and horizon using rolling-origin validation, with 2023–2024 reserved for a separate sequential holdout. Source CSVs are not modified; the generated joined history, selected methods, and forecasts are saved to `processed/integrated_crop_forecasts_2025_2027.csv`.
- The holdout showed lower WAPE for the adaptive policy at a three-year horizon, but slightly higher WAPE than Persistence at one- and two-year horizons. Forecasts remain exploratory and have no calibrated prediction intervals.

## Product update

- The outlook period is selected with independent start and end years: the start can be any year from 2010 through 2030, and the end can be any year from 2025 through 2030 that is not earlier than the start. Historical years in the selected span are shown from records; future years show available estimates.
- For 2027–2030, if the pooled one-step backtest selects flat Persistence while the 2025 and 2026 scenario values move, the service continues the 2025–2026 linear direction for each target. This prevents the same 2026 value from being repeated through 2030. Production, area, and yield remain separate. This continuation is exploratory and is not a newly validated accuracy claim.
- The interface spaces the range controls and result cards more evenly and adapts the annual cards and charts to the selected period.
- Each agricultural measure uses its own historical backtest choice from Persistence, Historical Mean, and Linear Trend. When Persistence would repeat a flat value for 2027–2030 but its 2025–2026 series changes, the recent linear direction is continued so each future year can reflect that movement.
- Production, area, and yield are estimated separately. Recorded zeros remain values, missing years remain gaps, and unavailable estimates are described in plain language.
- Water consumption, per-capita consumption, import and export quantities, and import and export values now receive separate exploratory series estimates when at least eight source values support them. Exact crop/season water matches are used when present; otherwise the page shows a clearly labeled average across recorded crop-season water categories as a general reference, not as the selected crop's water use. Each series selects Persistence, Historical Mean, or Trend using recent one-step absolute errors.
- Water sources remain separate. Crop-water values are national crop-season records; governorate-water values apply to the selected governorate and season but are not crop-specific. National consumption and trade remain national crop context, not governorate values.
- The bilingual page uses larger headline estimates, larger charts, yearly forecast values, expandable source history, and concise Arabic and English labels. Method comparison details are tucked away until requested.
- Historical gaps remain visible as gaps. Forecasts use a separate line, and chart axes leave room for the first and last year labels.
- When the selected crop/season is absent from the crop-water dataset, the API computes a season-level reference across the available crop categories; if that season is absent too, it uses the available crop-season rows together. The UI labels this as a general reference and never calls it crop-specific water use.
- Annual cards show the requested future years, with the detailed comparison table available on expansion. Historical records in the selected range remain available below.
- The selected start and end years control which historical records, annual estimates, metric cards, and water/trade context years are shown. API forecasts still stop at 2030.
- Values display with readable units and number formatting. These are display labels only; no numeric conversion is applied to the underlying values.

## What the estimates mean

These are exploratory extensions of the available records, not validated promises about future output. Agriculture coverage ends in 2024 and is partial in that year. The datasets do not document measurement units, so values are shown in the original numeric scale. The water source does not provide a denominator for a consumption percentage; the interface therefore shows recorded/estimated water values, not a percentage or crop water requirement.

The selected simple model is extended to the requested years, with the recent linear continuation described above when persistence would otherwise repeat a changing 2025–2026 value. One-step historical evaluation does not establish accuracy across four years. No confidence interval, success probability, or supply-demand balance is calculated. Climate is not forecast because its provenance and crop-season mapping remain unresolved. National aggregate indicators are not distributed among crops or governorates.

## Latest range and trend follow-up

- The forecast crop selector now uses the exact intersection of crop categories with non-null values in agricultural, crop-water, per-capita consumption, and trade tables: **14 crops**. The full 58-crop list remains available to agricultural-only screens. Climate, governorate water, and national indicators are not crop-indexed tables and therefore are not used to filter this list.
- Added independent “From year” and “Through year” controls. The first spans 2010–2030; the second is constrained to 2025–2030 and cannot be earlier than the selected start. The default view is 2025–2030.
- For Beans / Asyut / Winter, the live API returns distinct, increasing production values: 12,456.11 (2027), 12,858.62 (2028), 13,261.12 (2029), and 13,663.63 (2030). Area and yield also change year by year.
- Frontend tests: **12 passed**. Backend forecasting tests: **10 passed**. TypeScript and production build: **passed**; Vite's chart chunk advisory remains informational.
- API and Vite-proxied API both returned HTTP 200 after restarting the backend.

## Validation

- Backend test suite: **69 passed**.
- Frontend tests: **12 passed**, including the representative 2027–2030 crop outlook screen.
- TypeScript and production build: **passed**; Vite reports its existing chart bundle size advisory.
- Representative Wheat / Beheira / Winter API response: **HTTP 200**; contains 2027–2030 estimates for production, planted area, yield, crop-water values, and national import/export fields.
- The API health endpoint, direct outlook endpoint, Vite-proxied outlook endpoint, and `/forecasts` page all returned **HTTP 200** after restarting the backend with the current project code.
- Screenshot follow-up: the 494-row crop-water file has no category for some selected crops/seasons (such as Apple / Perennial). In those cases the API now forecasts a labeled all-category reference from the file (2030 example: 934,437.40), reports it as non-crop-specific, and returns 13 observed annual aggregate values. The water panels now stack at full width and show years in chronological order to prevent clipped numbers.
- Follow-up checks after the reference-series change: **7 forecasting tests passed**, **12 frontend tests passed**, TypeScript and production build passed.
- Latest horizon/unit follow-up: **8 forecasting tests passed**, **12 frontend tests passed**, and TypeScript/production build passed. Live API checks returned 2027 for a one-year request and 2027–2028 for a two-year request; the selected-year forecast field matched the requested endpoint year.
- The representative agricultural response is Persistence for all three measures: production **796,502**, area **262,721**, and yield **3.0317409** in the source scale for each displayed year. Crop-water and trade series use the model selected per exact historical series; these values are in their undocumented source scales.
- Source CSVs and existing model artifacts were read only. Existing Phase 5.5 integrity hashes remain the reference record.

Phase 5.5 only. No later phase was started.

## 2025–2026 dataset scenario extension

- Added `ml/forecasting/build_synthetic_2025_2026.py` to create sidecar CSVs under `processed/scenario_2025_2026/`. It preserves source rows and tags generated rows with `record_origin=scenario_estimate` and a method description. It does not overwrite source or normal processed datasets.
- Generated 3,248 agricultural rows, 81 missing climate-month rows, 94 crop-consumption rows, 76 crop-trade rows, 76 crop-water rows, 216 governorate-water rows, and 2 national aggregate rows. Existing 2025 climate observations remain observed; generated climate rows complete missing months in 2026.
- Numeric series use a median pairwise trend from up to six recent non-null points, with deterministic series-specific drift where the trend is flat. 2025 and 2026 are computed separately, allowing values to differ by series. These are scenario values, not recovered facts or observed government data.
- The outlook supports endpoints from 2025 through 2030. Users can request 2025 only, 2025–2026, or a longer prefix through 2030. 2025/2026 generated rows have a separate status and chart style. Agricultural records are shown through 2024 as source data, followed by scenario estimates; 2027 onward extrapolates from the extended scenario history.
- Crop consumption, trade, and water panels use the generated 2025/2026 sidecar rows while retaining each source's scope. Climate is summarized by year for the selected governorate and national aggregates remain national; neither is attributed to a crop or season. Units and climate provenance remain undocumented.
- Source nulls are not overwritten. Original CSVs, normal processed CSVs, and model files remain intact. Existing records (including climate's observed 2025 monthly data) retain observed provenance.

Validation for this extension:

- Backend suite: **71 passed**; one existing AnyIO/pytest deprecation warning.
- Frontend suite: **12 passed**. The outlook screen test checks the 2025-only and 2025–2026 choices, the selected horizon rows, and generated-estimate labeling.
- TypeScript and production build: **passed**; the existing chart chunk size advisory remains informational.
- Live representative workflow: Wheat / Beheira / Winter returned HTTP 200 through both the backend and Vite proxy. Selecting 2026 returned 2025 and 2026. Production estimates were 748,097.25 and 699,988.2365 in the undocumented source scale, both marked `scenario_estimate`. The API also returned generated water and trade values, climate rows for 2026, and national 2026 indicators. `/forecasts` returned HTTP 200.
- Checked paired 2025/2026 numeric scenario rows: none of the generated 2026 metric values exactly repeats its matching 2025 value across agriculture, climate's 81 generated month rows, crop consumption, trade, crop water, governorate water, or the six national indicators. Existing observed climate values are preserved as provided.
- Fresh SHA-256 checks match the established values for `Data/Agricultural_Data_Cleaned.csv`, `processed/agricultural_data.csv`, and both existing production/yield model artifacts. No source CSV or trained model artifact changed.

The scenario outputs are deterministic trend-based estimates, not evidence of the actual 2025/2026 values. Climate annual cards summarize monthly rows; national indicators remain national. Source units remain undocumented. The chart bundle advisory is unchanged.
