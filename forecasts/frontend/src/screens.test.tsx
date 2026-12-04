import { render, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { CropOutlookResponse, DatasetMetadata, EvidenceRecord } from './api'
import { MetadataContext } from './metadataContext'
import { PreferencesProvider } from './preferences'
import { displayCropName } from './translations'
import type { RequestState } from './useApiRequest'
import {
  ForecastScreen,
  GovernorateScreen,
  MethodologyScreen,
  RecommendationsScreen,
} from './screens'

vi.mock('./charts', () => ({
  AnnualCountChart: () => <div data-testid="annual-count-chart" />,
  EvidenceBarChart: ({ categories }: { categories: string[] }) => <div data-testid="evidence-bar-chart">{categories.join(', ')}</div>,
  HistoricalLineChart: () => <div data-testid="historical-line-chart" />,
}))

const metadata: DatasetMetadata = {
  api_version: '1',
  dataset: {
    name: 'Agricultural records',
    period: { first_year: 2010, latest_year: 2012, years: [2010, 2011, 2012] },
    summary: {
      rows: 4,
      crop_count: 2,
      governorate_count: 2,
      season_count: 2,
      first_year: 2010,
      latest_year: 2012,
      dataset_year_count: 3,
      crop_governorate_season_groups: 3,
      zero_counts: { area: 0, production: 0, yield: 0 },
      missing_counts: { area: 0, production: 0, yield: 0 },
      partial_2024_coverage_warning: false,
      distinct_seasons_per_crop: { Wheat: 2, Rice: 1 },
    },
    annual_record_counts: [
      { year: 2010, record_count: 1 },
      { year: 2011, record_count: 2 },
      { year: 2012, record_count: 1 },
    ],
    crops: ['Wheat', 'Rice'],
    governorates: ['Giza', 'Aswan'],
    seasons: ['Winter', 'Summer'],
    seasons_by_crop: { Wheat: ['Winter', 'Summer'], Rice: ['Winter'] },
  },
}

const coverage = {
  distinct_observed_years: [2010, 2011],
  first_observed_year: 2010,
  latest_observed_year: 2011,
  number_of_observed_years: 2,
  dataset_distinct_year_count: 3,
  record_year_coverage_fraction: 2 / 3,
  record_year_coverage_complete: false,
  active_years: [2010, 2011],
  number_of_active_years: 2,
  active_year_coverage_fraction: 2 / 3,
  active_year_coverage_complete: false,
  total_source_rows: 2,
  active_positive_observations: 2,
  zero_counts: { area: 0, production: 0, yield: 0 },
  missing_counts: { area: 0, production: 0, yield: 0 },
  coverage_warnings: [],
  partial_2024_coverage_warning: false,
}

const record: EvidenceRecord = {
  crop: 'Wheat',
  governorate: 'Giza',
  season: 'Winter',
  source_crop_names: ['Wheat'],
  source_governorate_names: ['Giza'],
  source_season_names: ['Winter'],
  reported_production: { label: 'Reported production', value: 120, missing_records: 0 },
  recorded_area: { label: 'Recorded area', value: 40, missing_records: 0 },
  active_weighted_yield: {
    label: 'Active weighted yield',
    value: 3,
    included_records: 2,
    excluded_zero_or_invalid_records: 0,
    missing_records: 0,
    filter: 'positive source values',
  },
  coverage,
  stability: {
    production: {
      annual_observation_count: 2,
      annual_mean: 60,
      sample_standard_deviation: 10,
      coefficient_of_variation: 1 / 6,
      annual_aggregation: 'sum',
      unavailable_reason: null,
    },
    yield: {
      annual_observation_count: 2,
      annual_mean: 3,
      sample_standard_deviation: 0.1,
      coefficient_of_variation: 1 / 30,
      annual_aggregation: 'weighted yield',
      unavailable_reason: null,
    },
  },
  recent_history: [],
}

const metadataState: RequestState<DatasetMetadata> = {
  status: 'success',
  data: metadata,
  error: null,
  retry: vi.fn(),
}

function renderScreen(screenComponent: ReactNode, path = '/') {
  return render(
    <PreferencesProvider>
      <MemoryRouter initialEntries={[path]}>
        <MetadataContext.Provider value={metadataState}>
          {screenComponent}
        </MetadataContext.Provider>
      </MemoryRouter>
    </PreferencesProvider>,
  )
}

function mockResponse(payload: unknown) {
  return vi.fn().mockResolvedValue({
    ok: true,
    status: 200,
    json: () => Promise.resolve(payload),
  })
}

describe('historical evidence screens', () => {
  beforeEach(() => {
    localStorage.clear()
    vi.stubGlobal('fetch', mockResponse({
      scenario: 'governorate_to_crops',
      title: 'Historical crop performance',
      governorate: 'Giza',
      sort_by: 'production',
      ranking_is_suitability: false,
      records: [record],
      forecast_year: 2027,
      start_year: 2027,
      end_year: 2027,
      forecast_years: [2027],
      historical_cutoff_year: 2024,
      source_file: 'processed/integrated_crop_forecasts_2025_2027.csv',
      common_crop_count: 14,
      candidate_count: 5,
      ranking_is_certified_suitability: false,
      ranking_weights: {
        forecast_production_percentile: 35,
        forecast_yield_percentile: 20,
        historical_production_stability_percentile: 15,
        historical_year_coverage_percentile: 10,
        water_output_ratio_percentile: 20,
      },
      season: 'Winter',
      cost_data_available: false,
      land_capacity_data_available: false,
      recommendation_objective: 'Rank using available indicators.',
      production_aggregation: 'Average annual forecast production across selected years.',
      yield_aggregation: 'Area-weighted forecast yield.',
      recommendations: ['Wheat', 'Rice', 'Barley', 'Beans', 'Lentil'].map((crop, index) => ({
          crop,
          rank: index + 1,
          comparison_score: 90 - index,
          forecast_production: 100 - index,
          forecast_yield: 4 - index / 10,
          forecast_area: 20,
          forecast_water_consumption: 8,
          water_output_ratio: 12.5,
          cost_data_available: false,
          forecast_years: [2027],
          seasons_included: ['Winter'],
          forecast_methods: ['Median3'],
          forecast_input_imputed: false,
          historical_observed_years: 10,
          historical_year_coverage: 0.66,
          historical_mean_production: 80,
          historical_production_cv: 0.2,
          score_components: {
            production_percentile: 90,
            yield_percentile: 80,
            historical_stability_percentile: 70,
            historical_coverage_percentile: 60,
            water_efficiency_percentile: 70,
          },
        })),
    }))
  })

  it('shows top-five crop suggestions for a selected governorate, season, and forecast year', async () => {
    const user = userEvent.setup()
    const fetchMock = globalThis.fetch as ReturnType<typeof vi.fn>
    renderScreen(<RecommendationsScreen />)

    await user.selectOptions(screen.getByLabelText('Governorate'), 'Giza')
    await user.selectOptions(screen.getByLabelText('Recorded season'), 'Winter')
    expect(await screen.findByRole('heading', { name: 'Crop suggestions by governorate' })).toBeInTheDocument()
    expect(document.querySelectorAll('.suggestion-score')).toHaveLength(5)
    expect(screen.getAllByText('Wheat')).not.toHaveLength(0)
    expect(document.querySelectorAll('.suggestion-crop-card')).toHaveLength(5)
    expect(document.querySelectorAll('.suggestion-metrics > div')).toHaveLength(20)
    expect(screen.getByText(/cost data is not available/i)).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining('/governorates/Giza/crop-recommendations?forecast_year=2027&season=Winter'),
      expect.any(Object),
    )
  })

  it('allows selecting any recorded historical year in governorate analysis', async () => {
    const user = userEvent.setup()
    const fetchMock = globalThis.fetch as ReturnType<typeof vi.fn>
    renderScreen(<GovernorateScreen />)

    await user.selectOptions(screen.getByLabelText('Governorate'), 'Giza')
    await user.selectOptions(screen.getByLabelText('Data year'), '2010')

    expect(await screen.findByRole('heading', { name: 'Top crops by recorded production' })).toBeInTheDocument()
    expect(screen.getByText('Recorded production (tons)')).toBeInTheDocument()
    expect(screen.getByText('Recorded area (feddans)')).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining('/governorates/Giza/crops?start_year=2010&end_year=2010&sort_by=production'),
      expect.any(Object),
    )
  })

  it('shows Arabic crop names in Arabic mode without changing source values', () => {
    localStorage.setItem('agri-intelligence-preferences', JSON.stringify({ version: 1, language: 'ar', theme: 'light' }))
    renderScreen(<ForecastScreen />)

    const cropSelect = screen.getByLabelText('المحصول')
    expect(within(cropSelect).getByRole('option', { name: 'قمح' })).toHaveValue('Wheat')
    expect(within(cropSelect).getByRole('option', { name: 'أرز' })).toHaveValue('Rice')
    expect(displayCropName('White Maize', 'ar')).toBe('ذرة بيضاء')
    expect(displayCropName('Yellow Maize', 'ar')).toBe('ذرة صفراء')
    expect(displayCropName('Wheat', 'en')).toBe('Wheat')
  })

  it('shows a dynamic future hero with only API-eligible indicators', async () => {
    const years = [2025, 2026, 2027]
    const metrics = { count: 12, mae: 2, rmse: 3, r2: 0.8, wape_fraction: 0.1, mape_positive_fraction: 0.12, mape_positive_count: 10 }
    const makeIndicator = (target: 'production' | 'area' | 'yield', value: number) => ({
      target, value, status: 'available', unit: null, unit_status: 'undocumented', data_scope: 'crop/governorate/season',
      source_dataset: 'agriculture.csv', forecast_year: 2027, historical_cutoff_year: 2024, model: 'Ridge',
      forecast_strategy: 'Ridge', forecast_horizon: 3, evaluation_wape_fraction: 0.1, evaluation_mae: 2, evaluation_rmse: 3,
      evaluation_observation_count: 12, historical_observations_used: 10, selection_explanation: 'Selected on historical test data.',
      eligibility: { minimum_valid_historical_years: 8, distinct_valid_historical_years: 10, latest_valid_observed_year: 2024, latest_valid_observed_value: value, validity_rule: 'recorded values', strictly_before_forecast_year: true },
      backtest: { selected_model: 'Ridge', selection_rule: 'lowest WAPE', evaluation_years: [2018, 2023], prediction_count: 12, group_count: 2, selected_model_metrics: metrics, model_metrics: { Ridge: metrics, Median3: metrics, ETS: metrics }, prediction_interval: null, interval_status: 'unsupported' },
      warnings: [], limitations: [],
    })
    const indicatorRows = Object.fromEntries(years.map((year) => [String(year), {
      production: makeIndicator('production', year * 10), area: makeIndicator('area', year * 2), yield: makeIndicator('yield', 3),
    }]))
    const blankSeries = {
      name: 'context', scope: 'national', source_dataset: 'context.csv', unit_status: 'undocumented', status: 'unavailable', records: [],
      value_columns: ['value'], unavailable_reason: 'No match', forecast_status: 'unavailable', forecast_reason: 'No matching records',
      forecasts_by_year: {}, forecasts_by_source: {}, crop_specific: false, governorate_specific: false, interpretation_limit: 'Context only',
    }
    const availableSeries = {
      ...blankSeries,
      status: 'observed',
      forecast_status: 'available',
      crop_specific: true,
      forecasts_by_year: {
        '2027': { value: 120, status: 'available', method: 'IntegratedAdaptive', strategy: 'Ridge', record_origin: 'model_forecast' },
      },
    }
    const availableWaterSeries = {
      ...availableSeries,
      forecasts_by_year: {
        '2027': { value: 120, status: 'available', method: 'IntegratedAdaptive', strategy: 'Ridge', record_origin: 'model_forecast' },
      },
    }
    const outlook = {
      scenario: 'multi_dimensional_crop_outlook', crop: 'Wheat', governorate: 'Giza', season: 'Winter',
      source_categories: { crop: ['Wheat'], governorate: ['Giza'], season: ['Winter'] },
      data_period: { first_year: 2010, latest_year: 2024, historical_cutoff_year: 2024, forecast_year: 2027, forecast_years: years, supported_horizon: '2025-2027 integrated machine-learning forecasts', later_horizons_status: 'not_evaluated' },
      forecasting_scope_warning: '', forecasts: indicatorRows['2027'], forecasts_by_year: indicatorRows,
      agricultural_history: [
        { year: 2024, crop: 'Wheat', gov: 'Giza', season: 'Winter', area: 40, production: 120, yield: 3, status: 'observed' },
      ],
      historical_context: { crop_water: blankSeries, governorate_water: blankSeries, national_per_capita: blankSeries, national_trade: { imports: blankSeries, exports: blankSeries, imports_value: blankSeries, exports_value: blankSeries }, climate: { status: 'excluded', forecast_status: 'unavailable', reason: 'No mapping', source_dataset: 'climate.csv' }, national_indicators: { status: 'not_joined', reason: 'National scope', source_dataset: 'national.csv' } },
      limitations: [],
    } as unknown as CropOutlookResponse
    const user = userEvent.setup()
    const shortOutlook = {
      ...outlook,
      data_period: { ...outlook.data_period, forecast_year: 2027, forecast_years: [2025, 2026, 2027] },
      forecasts: indicatorRows['2027'],
      forecasts_by_year: {
        ...indicatorRows,
        '2027': {
          ...indicatorRows['2027'],
          yield: { ...indicatorRows['2027'].yield, status: 'ineligible', value: null },
        },
      },
      historical_context: {
        ...outlook.historical_context,
        crop_water: availableWaterSeries,
        national_trade: {
          ...outlook.historical_context.national_trade,
          imports: availableSeries,
          exports: availableSeries,
        },
      },
    } as unknown as CropOutlookResponse
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const params = new URL(String(input), 'http://localhost').searchParams
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ...shortOutlook,
          crop: params.get('crop'),
          governorate: params.get('governorate'),
          geographic_scope: params.has('governorate') ? 'governorate' : 'egypt',
          countrywide_forecast_coverage: {
            '2027': { available_governorates: 27, source_governorates: 28 },
          },
          season: params.get('season'),
        }),
      }
    })
    vi.stubGlobal('fetch', fetchMock)
    localStorage.setItem('agri-intelligence-preferences', JSON.stringify({ version: 1, language: 'en', theme: 'light' }))
    renderScreen(<ForecastScreen />, '/forecasts?crop=Wheat&governorate=Giza&season=Winter')
    const expectedStartYear = 2025
    expect(screen.getByLabelText('From year')).toHaveValue(String(expectedStartYear))
    expect(screen.getByLabelText('Through year')).toHaveValue('2027')
    expect(screen.getByLabelText('Through year')).toHaveTextContent('2027')
    expect([...screen.getByLabelText('Through year').querySelectorAll('option')].map((option) => option.value)).toEqual(['2025', '2026', '2027'])
    expect(screen.queryByRole('region', { name: 'Wheat' })).not.toBeInTheDocument()
    expect(screen.queryByText('Historical evidence')).not.toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText('Crop'), 'Rice')
    await user.selectOptions(screen.getByLabelText('Governorate'), 'Aswan')
    await user.selectOptions(screen.getByLabelText('Through year'), '2027')
    await user.click(screen.getByRole('button', { name: 'Build crop outlook' }))
    expect(await screen.findByRole('heading', { name: 'Production forecast for 2027' })).toBeInTheDocument()
    const productionStatus = document.querySelector('#forecast-detail-production .forecast-status')
    expect(productionStatus?.querySelector('.forecast-status-copy strong')).toHaveTextContent('Forecast')
    expect(productionStatus?.querySelector('.forecast-value-block strong')).toHaveTextContent('20,270')
    expect(productionStatus?.querySelector('.forecast-value-block small')).toHaveTextContent('tons')
    expect(screen.getAllByText('Forecast method selected: Ridge regression').length).toBeGreaterThanOrEqual(2)
    expect(screen.queryByText(/had the best supported historical WAPE/i)).not.toBeInTheDocument()
    expect(screen.getByRole('row', { name: /2025/ })).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /2026/ })).toBeInTheDocument()
    expect(screen.getByRole('row', { name: /2027/ })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Crop history' })).not.toBeInTheDocument()
    const hero = screen.getByRole('region', { name: 'Rice' })
    const filterForm = document.querySelector('.forecast-form')
    expect((filterForm?.compareDocumentPosition(hero) ?? 0) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(hero).toHaveTextContent(new RegExp(`${expectedStartYear}\\s*—\\s*2027`))
    expect(hero).toHaveTextContent('Aswan')
    expect(hero).toHaveTextContent('Winter')
    expect(hero.querySelector('a[href="#forecast-detail-production"]')).not.toBeNull()
    expect(hero.querySelector('a[href="#forecast-detail-yield"]')).toBeNull()
    expect(hero.querySelector('a[href="#forecast-detail-water"]')).not.toBeNull()
    expect(hero.querySelectorAll('a[href="#forecast-detail-trade"]')).toHaveLength(2)
    expect(hero).toHaveTextContent('Expected water use')
    expect(hero).toHaveTextContent('Water outlook uses its own historical pattern and an adaptive time-series method.')
    expect(hero).toHaveTextContent('Expected imports')
    expect(hero).toHaveTextContent('Expected exports')
    expect(hero).toHaveTextContent('m³')
    expect(hero).toHaveTextContent('tons')
    expect(hero).not.toHaveTextContent(/undocumented|not documented/i)
    expect(hero.querySelector('.outlook-indicator-sparkline')).toBeNull()
    expect(hero.querySelector('[role="alert"], [role="note"]')).toBeNull()
    expect(hero).not.toHaveTextContent(/historical cutoff|historical coverage|latest year/i)
    expect(screen.queryByRole('row', { name: /2030/ })).not.toBeInTheDocument()
    expect(document.getElementById('forecast-detail-water')).toBeInTheDocument()
    expect(document.getElementById('forecast-detail-trade')).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining('forecast_year=2027'),
      expect.objectContaining({ method: 'GET' }),
    )

    await user.selectOptions(screen.getByLabelText('Governorate'), '')
    await user.click(screen.getByRole('button', { name: 'Build crop outlook' }))
    expect(await screen.findByText(/Egypt-wide totals include supported forecasts from 27 of 28 governorates/)).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Rice' })).toHaveTextContent('All Egypt')
    const countrywideRequest = String(fetchMock.mock.calls[fetchMock.mock.calls.length - 1][0])
    expect(countrywideRequest).toContain('/api/v1/outlook?crop=Rice&season=Winter&forecast_year=2027')
    expect(countrywideRequest).not.toContain('governorate=')
  })

  it('explains the evidence limits and reveals calculation details in methodology', async () => {
    const user = userEvent.setup()
    renderScreen(<MethodologyScreen />)

    expect(screen.getByRole('heading', { name: 'Know what the data can say.' })).toBeInTheDocument()
    expect(screen.getByText(/Historical performance is not agronomic suitability/)).toBeInTheDocument()
    await user.click(screen.getByText('Reported production and area · Active weighted yield'))
    expect(screen.getByText(/Active weighted yield = sum\(production\)/)).toBeVisible()
  })
})
