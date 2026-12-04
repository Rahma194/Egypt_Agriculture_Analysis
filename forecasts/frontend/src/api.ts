export interface DatasetSummary {
  rows: number
  crop_count: number
  governorate_count: number
  season_count: number
  first_year: number
  latest_year: number
  dataset_year_count: number
  crop_governorate_season_groups: number
  zero_counts: Record<string, number>
  missing_counts: Record<string, number>
  partial_2024_coverage_warning: boolean
  distinct_seasons_per_crop: Record<string, number>
}

export interface DatasetMetadata {
  api_version: string
  dataset: {
    name: string
    period: { first_year: number; latest_year: number; years: number[] }
    summary: DatasetSummary
    annual_record_counts: Array<{ year: number; record_count: number }>
    crops: string[]
    outlook_crops?: string[]
    governorates: string[]
    seasons: string[]
    seasons_by_crop: Record<string, string[]>
  }
}

export interface MetricValue {
  label: string
  value: number | null
  missing_records: number
}

export interface WeightedYield {
  label: string
  value: number | null
  included_records: number
  excluded_zero_or_invalid_records: number
  missing_records: number
  filter: string
}

export interface StabilityMetric {
  annual_observation_count: number
  annual_mean: number | null
  sample_standard_deviation: number | null
  coefficient_of_variation: number | null
  annual_aggregation: string
  unavailable_reason: string | null
}

export interface Coverage {
  distinct_observed_years: number[]
  first_observed_year: number | null
  latest_observed_year: number | null
  number_of_observed_years: number
  dataset_distinct_year_count: number
  record_year_coverage_fraction: number | null
  record_year_coverage_complete: boolean
  active_years: number[]
  number_of_active_years: number
  active_year_coverage_fraction: number | null
  active_year_coverage_complete: boolean
  total_source_rows: number
  active_positive_observations: number
  zero_counts: Record<string, number>
  missing_counts: Record<string, number>
  coverage_warnings: string[]
  partial_2024_coverage_warning: boolean
}

export interface Metrics {
  reported_production: MetricValue
  recorded_area: MetricValue
  active_weighted_yield: WeightedYield
  coverage: Coverage
  stability: { production: StabilityMetric; yield: StabilityMetric }
  recent_history: SourceObservation[]
}

export interface SourceObservation {
  year: number
  crop: string
  gov: string
  season: string
  area: number | null
  production: number | null
  yield: number | null
}

export interface EvidenceRecord extends Metrics {
  crop: string
  governorate: string
  season: string
  source_crop_names: string[]
  source_governorate_names: string[]
  source_season_names: string[]
}

export interface GovernorateCropsResponse {
  scenario: 'governorate_to_crops'
  title: string
  governorate: string
  sort_by: string
  ranking_is_suitability: false
  records: EvidenceRecord[]
}

export interface GovernorateCropRecommendation {
  crop: string
  rank: number
  comparison_score: number
  forecast_production: number
  forecast_yield: number
  forecast_area: number | null
  forecast_water_consumption: number | null
  water_output_ratio: number | null
  cost_data_available: false
  forecast_years: number[]
  seasons_included: string[]
  forecast_methods: string[]
  forecast_input_imputed: boolean
  historical_observed_years: number
  historical_year_coverage: number
  historical_mean_production: number | null
  historical_production_cv: number | null
  score_components: {
    production_percentile: number
    yield_percentile: number
    historical_stability_percentile: number
    historical_coverage_percentile: number
    water_efficiency_percentile: number
  }
}

export interface GovernorateCropRecommendationsResponse {
  scenario: 'governorate_crop_recommendations'
  governorate: string
  season: string | null
  forecast_year: number | null
  start_year: number
  end_year: number
  forecast_years: number[]
  historical_cutoff_year: number
  source_file: string
  common_crop_count: number
  candidate_count: number
  ranking_is_certified_suitability: false
  cost_data_available: false
  land_capacity_data_available: false
  recommendation_objective: string
  ranking_weights: {
    forecast_production_percentile: number
    forecast_yield_percentile: number
    historical_production_stability_percentile: number
    historical_year_coverage_percentile: number
    water_output_ratio_percentile: number
  }
  production_aggregation: string
  yield_aggregation: string
  recommendations: GovernorateCropRecommendation[]
}

export interface CropGovernoratesResponse {
  scenario: 'crop_to_governorates'
  title: string
  crop: string
  sort_by: string
  comparison_holds_crop_and_season_constant: true
  ranking_is_suitability: false
  records: EvidenceRecord[]
}

export interface CropGovernorateHistoryResponse {
  scenario: 'crop_governorate_analysis'
  crop: string
  governorate: string
  season_filter: string | null
  seasons_kept_separate: true
  seasons: Array<{
    season: string
    metrics: Metrics
    observed_history: SourceObservation[]
  }>
}

export interface PersistenceForecastResponse {
  target: 'production' | 'yield'
  crop: string
  governorate: string
  season: string
  forecast_year: number
  historical_cutoff_year: number
  latest_observed_value: number | null
  latest_observed_year: number | null
  distinct_valid_historical_years: number
  eligibility_status: 'eligible' | 'ineligible' | 'unsupported' | 'unavailable'
  eligibility_reason: string | null
  method_name: 'Median3' | 'DampedTrend' | 'ETS' | 'Ridge' | 'XGBoost' | null
  source_unit_status: 'undocumented'
  label: string
  forecast_value: number | null
  is_forecast: boolean
  partial_2024_coverage_warning: boolean
  coverage_warnings: string[]
  display_status: string
  historical_observations: SourceObservation[]
  forecast_strategy: 'Persistence' | 'Median3' | 'DampedTrend' | 'ETS' | 'Ridge' | 'XGBoost' | null
  forecast_horizon: number | null
  evaluation_wape_fraction: number | null
  evaluation_mae: number | null
  evaluation_rmse: number | null
  evaluation_observation_count: number | null
  historical_observations_used: number | null
  selection_explanation: string | null
}

export interface ForecastBacktestMetrics {
  count: number
  mae: number | null
  rmse: number | null
  r2: number | null
  wape_fraction: number | null
  mape_positive_fraction: number | null
  mape_positive_count: number
}

export interface ForecastIndicator {
  target: 'production' | 'area' | 'yield'
  value: number | null
  status: 'available' | 'ineligible' | 'unavailable'
  unit: string | null
  unit_status: 'undocumented'
  data_scope: string
  source_dataset: string
  forecast_year: number
  historical_cutoff_year: number
  model: string | null
  forecast_strategy?: 'Persistence' | 'Median3' | 'DampedTrend' | 'LogTrend' | 'Ridge' | 'ETS' | 'XGBoost' | null
  forecast_horizon?: number | null
  latest_observed_year?: number | null
  evaluation_wape_fraction?: number | null
  evaluation_mae?: number | null
  evaluation_rmse?: number | null
  evaluation_observation_count?: number | null
  historical_observations_used?: number | null
  selection_explanation?: string | null
  record_origin?: 'observed' | 'scenario_estimate' | 'model_forecast' | 'unavailable'
  eligibility: {
    minimum_valid_historical_years: number
    distinct_valid_historical_years: number
    latest_valid_observed_year: number | null
    latest_valid_observed_value: number | null
    validity_rule: string
    strictly_before_forecast_year: boolean
  }
  backtest: {
    selected_model: string
    selection_rule: string
    evaluation_years: number[]
    prediction_count: number
    group_count: number
    selected_model_metrics: ForecastBacktestMetrics
    model_metrics: Record<string, ForecastBacktestMetrics>
    prediction_interval: null
    interval_status: 'unsupported'
  }
  warnings: string[]
  limitations: string[]
}

export interface HistoricalSeriesRecord {
  year: number
  value: number | null
  status: 'observed' | 'missing' | 'simulated'
  record_origin?: 'observed' | 'scenario_estimate'
  scenario_method?: string
  crop?: string
  season?: string
  governorate?: string
  water_source?: string
}

export interface SeriesForecastEntry {
  value: number | null
  status: 'available' | 'unavailable'
  method: 'Persistence' | 'Median3' | 'DampedTrend' | 'LogTrend' | 'ETS' | 'HistoricalMean' | 'Trend' | 'CropDrivers' | 'IntegratedAdaptive' | 'Scenario estimate' | 'Source data' | null
  strategy?: 'Persistence' | 'Median3' | 'DampedTrend' | 'LogTrend' | 'ETS' | 'Ridge' | 'XGBoost' | null
  record_origin?: 'observed' | 'scenario_estimate' | 'model_forecast' | 'unavailable'
  forecast_horizon?: number | null
  latest_observed_year?: number | null
  evaluation_wape_fraction?: number | null
  evaluation_mae?: number | null
  evaluation_rmse?: number | null
  evaluation_observation_count?: number | null
  selection_explanation?: string | null
}

export interface HistoricalSeries {
  name: string
  scope: string
  source_dataset: string
  unit_status: 'undocumented'
  status: 'observed' | 'missing' | 'simulated' | 'unavailable'
  records: HistoricalSeriesRecord[]
  value_columns: string[]
  unavailable_reason: string | null
  forecast_status: 'available' | 'unavailable'
  forecast_reason: string
  forecasts_by_year: Record<string, SeriesForecastEntry>
  forecasts_by_source: Record<string, Record<string, SeriesForecastEntry>>
  crop_specific: boolean
  governorate_specific: boolean
  reference_series?: boolean
  interpretation_limit: string
  water_sources_kept_separate?: boolean
  available_sources?: string[]
}

export interface CropOutlookResponse {
  scenario: 'multi_dimensional_crop_outlook'
  crop: string
  governorate: string | null
  geographic_scope?: 'governorate' | 'egypt'
  countrywide_forecast_coverage?: Record<string, {
    available_governorates: number
    source_governorates: number
  }>
  season: string
  source_categories: { crop: string[]; governorate: string[]; season: string[] }
  data_period: {
    first_year: number
    latest_year: number
    historical_cutoff_year: number
    forecast_year: number
    forecast_years: number[]
    source_file: string
    supported_horizon: string
    later_horizons_status: 'not_evaluated' | 'unavailable_after_four_years' | 'unavailable_after_available_data'
  }
  forecasting_scope_warning: string
  forecasts: Record<'production' | 'area' | 'yield', ForecastIndicator>
  forecasts_by_year: Record<string, Record<'production' | 'area' | 'yield', ForecastIndicator>>
  agricultural_history: Array<SourceObservation & { status: 'observed' | 'simulated'; record_origin?: 'observed' | 'scenario_estimate'; scenario_method?: string }>
  historical_context: {
    crop_water: HistoricalSeries
    governorate_water: HistoricalSeries
    national_per_capita: HistoricalSeries
    national_trade: Record<'imports' | 'exports' | 'imports_value' | 'exports_value', HistoricalSeries>
    climate: { status: 'observed' | 'simulated' | 'unavailable'; forecast_status: 'available' | 'unavailable'; reason: string; source_dataset: string; value_columns: string[]; records: Array<{ year: number; values: Record<string, number | null>; status: 'observed' | 'simulated' | 'unavailable'; record_origin?: 'observed' | 'model_forecast' | 'unavailable'; row_count: number; forecast_details?: Record<string, SeriesForecastEntry> }> }
    national_indicators: { status: 'observed' | 'simulated' | 'unavailable'; forecast_status?: 'available' | 'unavailable'; reason: string; source_dataset: string; value_columns: string[]; records: Array<{ year: number; values: Record<string, number | null>; status: 'observed' | 'simulated' | 'unavailable'; record_origin?: 'observed' | 'model_forecast' | 'unavailable'; row_count: number; forecast_details?: Record<string, SeriesForecastEntry> }> }
  }
  limitations: string[]
}

interface ApiErrorResponse {
  error?: {
    code?: string
    message?: string
    field?: string | null
    request_id?: string
  }
}

function isApiErrorResponse(value: unknown): value is ApiErrorResponse {
  return typeof value === 'object' && value !== null
}

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly field: string | null
  readonly requestId: string | null

  constructor(status: number, body: ApiErrorResponse) {
    const message = body.error?.message ?? 'The service returned an invalid response.'
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = body.error?.code ?? 'invalid_response'
    this.field = body.error?.field ?? null
    this.requestId = body.error?.request_id ?? null
  }
}

const API_BASE = '/api/v1'

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })

  let payload: unknown
  try {
    payload = await response.json()
  } catch {
    throw new ApiError(response.status, {
      error: { code: 'invalid_response', message: 'The service returned a non-JSON response.' },
    })
  }

  if (!response.ok) {
    throw new ApiError(
      response.status,
      isApiErrorResponse(payload) ? payload : {},
    )
  }
  return payload as T
}

function queryString(values: object): string {
  const parameters = new URLSearchParams()
  Object.entries(values).forEach(([key, value]) => {
    if (value === undefined) return
    if (typeof value !== 'string' && typeof value !== 'number') {
      throw new TypeError(`Unsupported query parameter type for ${key}.`)
    }
    parameters.set(key, String(value))
  })
  const serialized = parameters.toString()
  return serialized ? `?${serialized}` : ''
}

export interface EvidenceFilters {
  season?: string
  start_year?: number
  end_year?: number
  sort_by?: string
}

export async function fetchMetadata(signal?: AbortSignal): Promise<DatasetMetadata> {
  return getJson('/metadata', signal)
}

export async function fetchGovernorateCrops(
  governorate: string,
  filters: EvidenceFilters = {},
  signal?: AbortSignal,
): Promise<GovernorateCropsResponse> {
  const path = `/governorates/${encodeURIComponent(governorate)}/crops${queryString(filters)}`
  return getJson(path, signal)
}

export async function fetchGovernorateCropRecommendations(
  governorate: string,
  period: { forecastYear: number; season?: string } | { startYear: number; endYear: number; season?: string },
  signal?: AbortSignal,
): Promise<GovernorateCropRecommendationsResponse> {
  const filters = queryString(
    'forecastYear' in period
      ? { forecast_year: period.forecastYear, season: period.season }
      : { start_year: period.startYear, end_year: period.endYear, season: period.season },
  )
  const path = `/governorates/${encodeURIComponent(governorate)}/crop-recommendations${filters}`
  return getJson(path, signal)
}

export async function fetchCropGovernorates(
  crop: string,
  filters: EvidenceFilters = {},
  signal?: AbortSignal,
): Promise<CropGovernoratesResponse> {
  const path = `/crops/${encodeURIComponent(crop)}/governorates${queryString(filters)}`
  return getJson(path, signal)
}

export async function fetchCropGovernorateHistory(
  crop: string,
  governorate: string,
  filters: EvidenceFilters & { recent_limit?: number } = {},
  signal?: AbortSignal,
): Promise<CropGovernorateHistoryResponse> {
  const path = `/crops/${encodeURIComponent(crop)}/governorates/${encodeURIComponent(governorate)}/history${queryString(filters)}`
  return getJson(path, signal)
}

export async function fetchPersistenceForecast(
  parameters: {
    crop: string
    governorate: string
    season: string
    forecast_year: number
    target: 'production' | 'yield'
    historical_cutoff_year?: number
  },
  signal?: AbortSignal,
): Promise<PersistenceForecastResponse> {
  return getJson(`/forecasts/persistence${queryString(parameters)}`, signal)
}

export async function fetchCropOutlook(
  parameters: {
    crop: string
    governorate?: string
    season: string
    forecast_year: number
  },
  signal?: AbortSignal,
): Promise<CropOutlookResponse> {
  return getJson(`/outlook${queryString(parameters)}`, signal)
}
