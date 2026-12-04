import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  ApiError,
  fetchCropGovernorateHistory,
  fetchGovernorateCrops,
  fetchMetadata,
  fetchPersistenceForecast,
} from './api'

function mockResponse(payload: unknown, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
  }
}

afterEach(() => vi.unstubAllGlobals())

describe('typed API client', () => {
  it('loads live dataset metadata from the versioned API', async () => {
    const fetchMock = vi.fn().mockResolvedValue(mockResponse({ api_version: 'v1', dataset: { summary: { rows: 18998 } } }))
    vi.stubGlobal('fetch', fetchMock)

    const response = await fetchMetadata()
    expect(response.dataset.summary.rows).toBe(18998)
    expect(fetchMock).toHaveBeenCalledWith('/api/v1/metadata', {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: undefined,
    })
  })

  it('encodes source names and serializes filters without changing category values', async () => {
    const fetchMock = vi.fn().mockResolvedValue(mockResponse({ records: [] }))
    vi.stubGlobal('fetch', fetchMock)

    await fetchGovernorateCrops('Kafr El Sheikh', { season: 'Winter', start_year: 2010 })
    expect(fetchMock.mock.calls[0][0]).toBe(
      '/api/v1/governorates/Kafr%20El%20Sheikh/crops?season=Winter&start_year=2010',
    )

    await fetchCropGovernorateHistory('White Maize', 'Beheira', { recent_limit: 3 })
    expect(fetchMock.mock.calls[1][0]).toBe(
      '/api/v1/crops/White%20Maize/governorates/Beheira/history?recent_limit=3',
    )
  })

  it('sends exact forecast target, year and group as query parameters', async () => {
    const fetchMock = vi.fn().mockResolvedValue(mockResponse({ eligibility_status: 'ineligible' }))
    vi.stubGlobal('fetch', fetchMock)

    await fetchPersistenceForecast({
      crop: 'Wheat',
      governorate: 'Beheira',
      season: 'Winter',
      forecast_year: 2025,
      target: 'yield',
    })
    expect(fetchMock.mock.calls[0][0]).toBe(
      '/api/v1/forecasts/persistence?crop=Wheat&governorate=Beheira&season=Winter&forecast_year=2025&target=yield',
    )
  })

  it('surfaces API errors without substituting successful-looking results', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(mockResponse({
      error: {
        code: 'invalid_parameter',
        message: 'forecast_year must be an integer.',
        field: 'forecast_year',
        request_id: 'request-123',
      },
    }, 400)))

    const failure = fetchMetadata().catch((error: unknown) => error)
    await expect(failure).resolves.toBeInstanceOf(ApiError)
    await expect(failure).resolves.toMatchObject({
      status: 400,
      code: 'invalid_parameter',
      field: 'forecast_year',
      requestId: 'request-123',
    })
  })

  it('rejects a non-JSON server response explicitly', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 502,
      json: async () => { throw new SyntaxError('unexpected token') },
    }))

    await expect(fetchMetadata()).rejects.toMatchObject({
      name: 'ApiError',
      status: 502,
      code: 'invalid_response',
    })
  })
})
