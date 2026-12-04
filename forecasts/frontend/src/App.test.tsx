import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { BrowserRouter } from 'react-router-dom'
import { describe, expect, it, beforeEach, vi } from 'vitest'
import App from './App'
import { PreferencesProvider } from './preferences'

vi.mock('./charts', () => ({
  AnnualCountChart: () => <div data-testid="annual-count-chart" />,
  EvidenceBarChart: () => <div data-testid="evidence-bar-chart" />,
  HistoricalLineChart: () => <div data-testid="historical-line-chart" />,
}))

const metadata = {
  api_version: '1',
  dataset: {
    name: 'Agricultural records',
    period: { first_year: 2010, latest_year: 2011, years: [2010, 2011] },
    summary: {
      rows: 42,
      crop_count: 2,
      governorate_count: 1,
      season_count: 1,
      first_year: 2010,
      latest_year: 2011,
      dataset_year_count: 2,
      crop_governorate_season_groups: 2,
      zero_counts: { area: 0, production: 0, yield: 0 },
      missing_counts: { area: 0, production: 0, yield: 0 },
      partial_2024_coverage_warning: false,
      distinct_seasons_per_crop: { Wheat: 1 },
    },
    annual_record_counts: [
      { year: 2010, record_count: 20 },
      { year: 2011, record_count: 22 },
    ],
    crops: ['Wheat', 'Rice'],
    governorates: ['Giza'],
    seasons: ['Winter'],
    seasons_by_crop: { Wheat: ['Winter'], Rice: ['Winter'] },
  },
}

function renderApplication() {
  return render(
    <PreferencesProvider>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </PreferencesProvider>,
  )
}

describe('application foundation', () => {
  beforeEach(() => {
    localStorage.clear()
    document.documentElement.lang = 'en'
    document.documentElement.dir = 'ltr'
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: () => Promise.resolve(metadata),
    }))
  })

  it('shows only the forecasting page in navigation and opens it by default', async () => {
    renderApplication()

    const navigation = screen.getByRole('navigation', { name: 'Primary navigation' })
    expect(navigation.querySelectorAll('a')).toHaveLength(3)
    expect(screen.getByRole('link', { name: 'Forecasts' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Governorate analysis' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Crop suggestions' })).toBeInTheDocument()
    expect(await screen.findByRole('heading', { name: 'Crop outlook' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Overview' })).not.toBeInTheDocument()
    expect(document.querySelector('a[href="/governorates"]')).toBeInTheDocument()
  })

  it('switches the full interface to Arabic RTL and persists the selection', async () => {
    const user = userEvent.setup()
    renderApplication()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Language' }), 'ar')

    expect(document.documentElement.lang).toBe('ar')
    expect(document.documentElement.dir).toBe('rtl')
    expect(screen.getByRole('navigation', { name: 'التنقل الرئيسي' })).toBeInTheDocument()
    expect(localStorage.getItem('agri-intelligence-preferences')).toContain('"language":"ar"')
  })

  it('switches themes and follows system preference', async () => {
    const user = userEvent.setup()
    renderApplication()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Appearance' }), 'dark')
    expect(document.documentElement.dataset.theme).toBe('dark')

    await user.selectOptions(screen.getByRole('combobox', { name: 'Appearance' }), 'system')
    expect(localStorage.getItem('agri-intelligence-preferences')).toContain('\"theme\":\"system\"')
    expect(document.documentElement.dataset.theme).toBe('light')
  })

  it('redirects direct links to hidden pages to forecasts', async () => {
    window.history.replaceState({}, '', '/settings')
    renderApplication()
    expect(await screen.findByRole('heading', { name: 'Crop outlook' })).toBeInTheDocument()
    expect(window.location.pathname).toBe('/forecasts')
  })

  it('provides responsive navigation controls with translated labels', async () => {
    const user = userEvent.setup()
    renderApplication()
    await user.selectOptions(screen.getByRole('combobox', { name: 'Language' }), 'ar')
    expect(screen.getByRole('button', { name: 'فتح قائمة التنقل' })).toBeInTheDocument()
  })
})
