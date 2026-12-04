import { lazy, Suspense, useCallback, useMemo, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import {
  ArrowUpRight,
  CalendarDays,
  ChartNoAxesCombined,
  ChevronRight,
  Database,
  Droplets,
  ArrowDownToLine,
  ArrowUpFromLine,
  Layers3,
  MapPin,
  Search,
  Wheat,
  Sprout,
} from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  fetchCropOutlook,
  fetchCropGovernorateHistory,
  fetchCropGovernorates,
  fetchGovernorateCropRecommendations,
  fetchGovernorateCrops,
} from './api'
import type {
  CropGovernorateHistoryResponse,
  CropOutlookResponse,
  CropGovernoratesResponse,
  DatasetMetadata,
  EvidenceRecord,
  ForecastIndicator,
  Coverage,
  GovernorateCropRecommendationsResponse,
  GovernorateCropsResponse,
  Metrics,
} from './api'
import {
  MetricCard,
  RequestBoundary,
  ScreenIntro,
  SectionCard,
  SelectField,
} from './components'
import { useChartTheme } from './chartTheme'
import { formatNumber, formatYear, formatYearCoverage } from './formatters'
import { useAppPreferences } from './preferencesContext'
import { useMetadataState } from './metadataContext'
import { copy, displayCropName } from './translations'
import { useApiRequest } from './useApiRequest'
import './screens.css'

const AnnualCountChart = lazy(async () => {
  const charts = await import('./charts')
  return { default: charts.AnnualCountChart }
})
const EvidenceBarChart = lazy(async () => {
  const charts = await import('./charts')
  return { default: charts.EvidenceBarChart }
})
const HistoricalLineChart = lazy(async () => {
  const charts = await import('./charts')
  return { default: charts.HistoricalLineChart }
})

function PageFrame({ children, showEvidenceBadge = true }: { children: ReactNode; showEvidenceBadge?: boolean }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  return (
    <div className="screen-page">
      <header className="screen-page-header">
        <div>
          <div className="eyebrow">{t.product.shortName}</div>
        </div>
        {showEvidenceBadge && <span className="period-chip"><span className="status-dot" aria-hidden="true" />{t.shared.historicalEvidence}</span>}
      </header>
      {children}
    </div>
  )
}

function PageIntro({
  eyebrow,
  title,
  description,
  trailing,
}: {
  eyebrow: string
  title: string
  description: string
  trailing?: ReactNode
}) {
  return (
    <ScreenIntro eyebrow={eyebrow} title={title} description={description} action={trailing} />
  )
}

function MetadataBoundary({ children }: { children: (metadata: DatasetMetadata) => ReactNode }) {
  const state = useMetadataState()
  return <RequestBoundary state={state}>{children}</RequestBoundary>
}

function useYears(metadata: DatasetMetadata) {
  const years = metadata.dataset.period.years
  return years.map((year) => ({ value: String(year), label: String(year) }))
}

function selectedYears(start: string, end: string) {
  return {
    start_year: start ? Number(start) : undefined,
    end_year: end ? Number(end) : undefined,
  }
}

function requestKey(parts: Array<string | number | undefined>) {
  return JSON.stringify(parts)
}

function SelectionHint({ text }: { text: string }) {
  return <div className="selection-hint"><Search size={17} aria-hidden="true" /><span>{text}</span></div>
}

function ChartLoading() {
  const { language } = useAppPreferences()
  return <div className="chart-loading" role="status">{copy[language].shared.loading}</div>
}

function CoverageBadge({ record }: { record: EvidenceRecord }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const coverage = record.coverage
  const limited = coverage.number_of_active_years < coverage.number_of_observed_years
  return (
    <div className="coverage-cell">
      <span>{formatYearCoverage(coverage.distinct_observed_years, language)}</span>
      <small>
        {formatNumber(coverage.number_of_active_years, language)} / {formatNumber(coverage.number_of_observed_years, language)} {t.shared.activeYears.toLowerCase()}
      </small>
      {limited && <span className="badge badge-warning">{t.shared.limitedCoverage}</span>}
    </div>
  )
}

function QualitySummary({ metrics }: { metrics: Metrics }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const zeros = Object.values(metrics.coverage.zero_counts).reduce((total, value) => total + value, 0)
  const missing = Object.values(metrics.coverage.missing_counts).reduce((total, value) => total + value, 0)
  return (
    <div className="quality-summary">
      <span className="quality-item"><span className="quality-dot zero-dot" />{t.shared.zeroValues}: {formatNumber(zeros, language)}</span>
      <span className="quality-item"><span className="quality-dot missing-dot" />{t.shared.missingValues}: {formatNumber(missing, language)}</span>
      {metrics.coverage.partial_2024_coverage_warning && (
        <span className="badge badge-warning">{t.shared.partialYear}</span>
      )}
    </div>
  )
}

function QualityCounts({ coverage }: { coverage: Coverage }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const zeros = Object.values(coverage.zero_counts).reduce((total, value) => total + value, 0)
  const missing = Object.values(coverage.missing_counts).reduce((total, value) => total + value, 0)
  return (
    <div className="quality-counts">
      <span>{t.shared.zeroValues}: <b>{formatNumber(zeros, language)}</b></span>
      <span>{t.shared.missingValues}: <b>{formatNumber(missing, language)}</b></span>
    </div>
  )
}

function SummaryTable({ records }: { records: EvidenceRecord[] }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  return (
    <div className="responsive-table-wrap">
      <table className="evidence-table">
        <caption className="visually-hidden">{t.comparison.results}</caption>
        <thead>
          <tr>
            <th scope="col">{t.shared.governorate}</th>
            <th scope="col">{t.shared.coverage}</th>
            <th scope="col" className="numeric-cell">{t.shared.sourceRows}</th>
            <th scope="col" className="numeric-cell">{t.shared.production}</th>
            <th scope="col" className="numeric-cell">{t.shared.activeWeightedYield}</th>
            <th scope="col">{t.shared.dataQuality}</th>
            <th scope="col"><span className="visually-hidden">{t.shared.missingValues}</span></th>
          </tr>
        </thead>
        <tbody>
          {records.map((record) => (
            <tr key={`${record.governorate}|${record.season}`}>
              <th scope="row">
                <span className="governorate-name"><MapPin size={15} aria-hidden="true" />{record.source_governorate_names[0] ?? record.governorate}</span>
              </th>
              <td><CoverageBadge record={record} /></td>
              <td className="numeric-cell">{formatNumber(record.coverage.total_source_rows, language)}</td>
              <td className="numeric-cell value-cell"><span>{formatNumber(record.reported_production.value, language)}</span><small>{t.shared.unitUndocumented}</small></td>
              <td className="numeric-cell value-cell"><span>{formatNumber(record.active_weighted_yield.value, language)}</span><small>{formatNumber(record.active_weighted_yield.included_records, language)} {t.shared.sourceRecords}</small></td>
              <td><QualityCounts coverage={record.coverage} /></td>
              <td>
                {record.coverage.partial_2024_coverage_warning && <span className="badge badge-warning">{t.shared.partialYear}</span>}
                {record.coverage.number_of_active_years < record.coverage.number_of_observed_years && <span className="badge badge-muted">{t.shared.limitedCoverage}</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function OverviewContent({ metadata }: { metadata: DatasetMetadata }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const theme = useChartTheme()
  const dataset = metadata.dataset
  const summary = dataset.summary
  const annualCounts = dataset.annual_record_counts
  const zeroValueCount = Object.values(summary.zero_counts).reduce((total, count) => total + count, 0)
  const missingValueCount = Object.values(summary.missing_counts).reduce((total, count) => total + count, 0)
  const latest = annualCounts.find((item) => item.year === summary.latest_year)
  const priorCounts = annualCounts.filter((item) => item.year < summary.latest_year).map((item) => item.record_count)
  const precedingMax = priorCounts.length ? Math.max(...priorCounts) : null
  const warning = t.dashboard.partialWarning
    .replace('{count}', formatNumber(latest?.record_count, language))
    .replace('{comparison}', formatNumber(precedingMax, language))

  return (
    <>
      <PageIntro eyebrow={t.dashboard.eyebrow} title={t.dashboard.title} description={t.dashboard.subtitle} />
      {summary.partial_2024_coverage_warning && latest && precedingMax !== null && (
        <div className="coverage-alert" role="status">
          <CalendarDays size={18} aria-hidden="true" />
          <div><strong>{t.shared.partialYear}</strong><p>{warning}</p></div>
        </div>
      )}
      <div className="metric-grid">
        <MetricCard label={t.dashboard.records} value={formatNumber(summary.rows, language)} detail={t.dashboard.historicalCoverage} icon={<Database size={18} />} />
        <MetricCard label={t.dashboard.cropCategories} value={formatNumber(summary.crop_count, language)} detail={t.dashboard.historicalCoverage} icon={<Wheat size={18} />} accent="teal" />
        <MetricCard label={t.dashboard.governorates} value={formatNumber(summary.governorate_count, language)} detail={`${formatYear(summary.first_year, language)}–${formatYear(summary.latest_year, language)}`} icon={<MapPin size={18} />} accent="blue" />
        <MetricCard label={t.dashboard.sourceSeasons} value={formatNumber(summary.season_count, language)} detail={t.shared.seasonLabel} icon={<Layers3 size={18} />} accent="amber" />
      </div>

      <div className="dashboard-grid">
        <SectionCard
          title={t.dashboard.coverageTitle}
          subtitle={t.dashboard.coverageSubtitle}
          className="coverage-chart-card"
        >
          <Suspense fallback={<ChartLoading />}>
            <AnnualCountChart points={annualCounts} label={t.shared.sourceRows} theme={theme} />
          </Suspense>
          <div className="chart-footnote"><span className="legend-swatch" />{formatYear(summary.first_year, language)}–{formatYear(summary.latest_year, language)} · {formatNumber(summary.rows, language)} {t.shared.sourceRecords}</div>
        </SectionCard>
        <SectionCard title={t.dashboard.dataNotes} className="data-notes-card">
          <div className="note-row"><span className="note-number">01</span><p>{t.dashboard.unitsNote}</p></div>
          <div className="note-row"><span className="note-number">02</span><p>{t.dashboard.zerosNote}</p></div>
          <div className="data-quality-totals">
            <span>{t.shared.zeroValues}: <strong>{formatNumber(zeroValueCount, language)}</strong> {t.shared.metricValues}</span>
            <span>{t.shared.missingValues}: <strong>{formatNumber(missingValueCount, language)}</strong> {t.shared.metricValues}</span>
          </div>
        </SectionCard>
      </div>

      <section className="launch-section">
        <div className="section-heading">
          <div><h2>{t.dashboard.launchTitle}</h2><p>{t.dashboard.launchSubtitle}</p></div>
        </div>
        <div className="launch-grid">
          <Link className="launch-card" to="/governorates">
            <span className="launch-icon"><MapPin size={19} /></span>
            <span className="launch-card-copy"><strong>{t.dashboard.exploreGovernorate}</strong><small>{t.dashboard.exploreGovernorateBody}</small></span>
            <ArrowUpRight size={17} className="launch-arrow" aria-hidden="true" />
          </Link>
          <Link className="launch-card" to="/crops">
            <span className="launch-icon teal-icon"><ChartNoAxesCombined size={19} /></span>
            <span className="launch-card-copy"><strong>{t.dashboard.compareCrop}</strong><small>{t.dashboard.compareCropBody}</small></span>
            <ArrowUpRight size={17} className="launch-arrow" aria-hidden="true" />
          </Link>
          <Link className="launch-card" to="/analysis">
            <span className="launch-icon amber-icon"><Wheat size={19} /></span>
            <span className="launch-card-copy"><strong>{t.dashboard.inspectGroup}</strong><small>{t.dashboard.inspectGroupBody}</small></span>
            <ArrowUpRight size={17} className="launch-arrow" aria-hidden="true" />
          </Link>
        </div>
      </section>
    </>
  )
}

export function OverviewScreen() {
  const { language } = useAppPreferences()
  const t = copy[language]
  const state = useMetadataState()
  if (state.status === 'loading' || state.status === 'idle') {
    return (
      <PageFrame>
        <PageIntro eyebrow={t.dashboard.eyebrow} title={t.dashboard.title} description={t.dashboard.subtitle} />
        <div className="dashboard-skeleton" role="status" aria-busy="true">
          <span className="visually-hidden">{t.shared.loading}</span>
          <div className="metric-grid">
            {Array.from({ length: 4 }, (_, index) => <div className="metric-skeleton" key={index} />)}
          </div>
          <div className="dashboard-grid">
            <div className="section-card chart-skeleton" />
            <div className="section-card notes-skeleton" />
          </div>
        </div>
      </PageFrame>
    )
  }
  return (
    <PageFrame>
      <RequestBoundary state={state}>
        {(metadata) => <OverviewContent metadata={metadata} />}
      </RequestBoundary>
    </PageFrame>
  )
}

function GovernorateContent({ metadata }: { metadata: DatasetMetadata }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const [governorate, setGovernorate] = useState('')
  const [historicalYear, setHistoricalYear] = useState(String(metadata.dataset.period.latest_year))
  const historicalKey = governorate ? requestKey([governorate, historicalYear]) : ''
  const historicalLoader = useCallback(
    (signal: AbortSignal) => fetchGovernorateCrops(governorate, {
      start_year: Number(historicalYear),
      end_year: Number(historicalYear),
      sort_by: 'production',
    }, signal),
    [governorate, historicalYear],
  )
  const historicalState = useApiRequest<GovernorateCropsResponse>(historicalKey, historicalLoader)

  return (
    <>
      <PageIntro eyebrow={t.governorate.eyebrow} title={t.governorate.title} description={t.governorate.subtitle} />
      <section className="filter-panel" aria-label={t.governorate.eyebrow}>
        <div className="filter-grid filter-grid-governorate">
          <SelectField label={t.shared.governorate} value={governorate} onChange={setGovernorate} placeholder={t.governorate.selectGovernorate} options={metadata.dataset.governorates.map((item) => ({ value: item, label: item }))} />
          <SelectField
            label={t.governorate.historicalYear}
            value={historicalYear}
            onChange={setHistoricalYear}
            options={metadata.dataset.period.years.map((year) => ({ value: String(year), label: String(year) }))}
          />
        </div>
        <div className="filter-footer">
          <span />
          <button className="button button-quiet" type="button" onClick={() => setGovernorate('')}>{t.shared.clearFilters}</button>
        </div>
      </section>

      {governorate && (
        <SectionCard
          title={t.governorate.historicalTopCrops}
          subtitle={t.governorate.historicalTopCropsSubtitle.replace('{year}', historicalYear)}
          className="recommendations-card"
        >
          <RequestBoundary state={historicalState}>
            {(data) => {
              const byCrop = new Map<string, { production: number; area: number; seasons: Set<string> }>()
              data.records.forEach((record) => {
                const current = byCrop.get(record.crop) ?? { production: 0, area: 0, seasons: new Set<string>() }
                if (record.reported_production.value !== null) current.production += record.reported_production.value
                if (record.recorded_area.value !== null) current.area += record.recorded_area.value
                current.seasons.add(record.source_season_names[0] ?? record.season)
                byCrop.set(record.crop, current)
              })
              const ranked = [...byCrop.entries()].sort((a, b) => b[1].production - a[1].production).slice(0, 5)
              return ranked.length === 0 ? <SelectionHint text={t.governorate.noHistoricalCrops} /> : (
                <div className="responsive-table-wrap">
                  <table className="evidence-table recommendation-table">
                    <caption className="visually-hidden">{t.governorate.historicalTopCrops}</caption>
                    <thead><tr>
                      <th scope="col">{t.governorate.rank}</th>
                      <th scope="col">{t.shared.crop}</th>
                      <th scope="col" className="numeric-cell">{t.governorate.historicalProduction}</th>
                      <th scope="col" className="numeric-cell">{t.governorate.historicalArea}</th>
                      <th scope="col">{t.governorate.seasonsIncluded}</th>
                    </tr></thead>
                    <tbody>{ranked.map(([crop, values], index) => (
                      <tr key={crop}>
                        <td>{index + 1}</td>
                        <th scope="row">{displayCropName(crop, language)}</th>
                        <td className="numeric-cell value-cell recommendation-value"><span>{formatNumber(values.production, language)}</span><small>{language === 'ar' ? '\u0637\u0646' : 'tons'}</small></td>
                        <td className="numeric-cell value-cell recommendation-value"><span>{formatNumber(values.area, language)}</span><small>{language === 'ar' ? '\u0641\u062F\u0627\u0646' : 'feddans'}</small></td>
                        <td>{[...values.seasons].join(', ')}</td>
                      </tr>
                    ))}</tbody>
                  </table>
                </div>
              )
            }}
          </RequestBoundary>
        </SectionCard>
      )}

      {!governorate && <SelectionHint text={t.governorate.noGovernorate} />}
    </>
  )
}

export function GovernorateScreen() {
  return (
    <PageFrame>
      <MetadataBoundary>{(metadata) => <GovernorateContent metadata={metadata} />}</MetadataBoundary>
    </PageFrame>
  )
}

function SuggestionsContent({ metadata }: { metadata: DatasetMetadata }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const [governorate, setGovernorate] = useState('')
  const [season, setSeason] = useState('')
  const [year, setYear] = useState('2027')
  const queryKey = governorate && season ? requestKey([governorate, season, year]) : ''
  const loader = useCallback(
    (signal: AbortSignal) => fetchGovernorateCropRecommendations(governorate, { forecastYear: Number(year), season }, signal),
    [governorate, season, year],
  )
  const state = useApiRequest<GovernorateCropRecommendationsResponse>(queryKey, loader)
  const forecastYears = [2025, 2026, 2027]

  return (
    <>
      <PageIntro eyebrow={t.suggestions.eyebrow} title={t.suggestions.title} description={t.suggestions.subtitle} />
      <section className="filter-panel suggestion-filter-panel" aria-label={t.suggestions.title}>
        <div className="filter-grid">
          <SelectField label={t.shared.governorate} value={governorate} onChange={setGovernorate} placeholder={t.suggestions.chooseGovernorate} options={metadata.dataset.governorates.map((item) => ({ value: item, label: item }))} />
          <SelectField label={t.shared.season} value={season} onChange={setSeason} placeholder={t.suggestions.chooseSeason} options={metadata.dataset.seasons.map((item) => ({ value: item, label: item }))} />
          <SelectField label={t.suggestions.selectYear} value={year} onChange={setYear} options={forecastYears.map((item) => ({ value: String(item), label: formatYear(item, language) }))} />
        </div>
      </section>
      <div className="suggestion-notes">
        <p>{t.suggestions.costUnavailable}</p>
        <p>{t.suggestions.landUnavailable}</p>
      </div>
      {governorate && season ? (
        <RequestBoundary state={state}>
          {(data) => data.recommendations.length === 0 ? <SelectionHint text={t.suggestions.noData} /> : (
            <>
              <SectionCard title={`${data.governorate} · ${season} · ${formatYear(data.forecast_year ?? Number(year), language)}`} subtitle={t.suggestions.intro} className="suggestion-results-card">
                <div className="suggestion-card-grid">
                  {data.recommendations.map((item) => (
                    <article className="suggestion-crop-card" key={item.crop}>
                      <header>
                        <span className="suggestion-rank">#{item.rank}</span>
                        <div><h3>{displayCropName(item.crop, language)}</h3><small>{season}</small></div>
                        <strong className="suggestion-score">{formatNumber(item.comparison_score, language)}<small> / 100</small></strong>
                      </header>
                      <div className="suggestion-metrics">
                        <div><span>{t.suggestions.expectedProduction}</span><strong>{formatNumber(item.forecast_production, language)} <small>{language === 'ar' ? 'طن' : 'tons'}</small></strong></div>
                        <div><span>{t.suggestions.expectedArea}</span><strong>{item.forecast_area === null ? t.forecast.notAvailable : `${formatNumber(item.forecast_area, language)} ${language === 'ar' ? 'فدان' : 'feddans'}`}</strong></div>
                        <div><span>{t.suggestions.expectedYield}</span><strong>{formatNumber(item.forecast_yield, language)} <small>{language === 'ar' ? 'طن / فدان' : 'tons / feddan'}</small></strong></div>
                        <div><span>{t.suggestions.waterOutput}</span><strong>{item.forecast_water_consumption === null ? t.forecast.notAvailable : `${formatNumber(item.forecast_water_consumption, language)} ${DISPLAY_UNITS[language].water}`}</strong></div>
                      </div>
                      <div className="suggestion-score-bar" aria-hidden="true"><span style={{ width: `${Math.max(0, Math.min(100, item.comparison_score))}%` }} /></div>
                      <details className="suggestion-reasons">
                        <summary>{t.suggestions.rankingDetails}</summary>
                        <div><span>{t.suggestions.expectedProduction}</span><strong>{formatNumber(item.score_components.production_percentile, language)}%</strong></div>
                        <div><span>{t.suggestions.waterEfficiency}</span><strong>{formatNumber(item.score_components.water_efficiency_percentile, language)}%</strong></div>
                        <div><span>{t.governorate.historicalStability}</span><strong>{formatNumber(item.score_components.historical_stability_percentile, language)}%</strong></div>
                        <div><span>{t.governorate.observedYearsReason}</span><strong>{formatNumber(item.historical_observed_years, language)}</strong></div>
                      </details>
                    </article>
                  ))}
                </div>
              </SectionCard>
              <details className="suggestion-ranking-details">
                <summary>{t.suggestions.rankingDetails}</summary>
                <p>{data.recommendation_objective}</p>
              </details>
            </>
          )}
        </RequestBoundary>
      ) : <SelectionHint text={t.shared.selectPrompt} />}
    </>
  )
}

export function RecommendationsScreen() {
  return (
    <PageFrame>
      <MetadataBoundary>{(metadata) => <SuggestionsContent metadata={metadata} />}</MetadataBoundary>
    </PageFrame>
  )
}

function ComparisonContent({ metadata }: { metadata: DatasetMetadata }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const theme = useChartTheme()
  const [crop, setCrop] = useState('')
  const [seasonChoice, setSeasonChoice] = useState('')
  const [metric, setMetric] = useState<'weighted_yield' | 'production'>('weighted_yield')
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const years = useYears(metadata)
  const cropSeasons = crop ? (metadata.dataset.seasons_by_crop[crop] ?? []) : []
  const season = cropSeasons.length === 1 ? cropSeasons[0] : seasonChoice
  const invalidRange = Boolean(start && end && Number(start) > Number(end))
  const validCrop = metadata.dataset.crops.includes(crop)
  const validSeason = cropSeasons.includes(season)
  const queryKey = validCrop && validSeason && !invalidRange ? requestKey([crop, season, start, end, metric]) : ''
  const filters = useMemo(
    () => ({ season, ...selectedYears(start, end), sort_by: metric }),
    [season, start, end, metric],
  )
  const loader = useCallback(
    (signal: AbortSignal) => fetchCropGovernorates(crop, filters, signal),
    [crop, filters],
  )
  const state = useApiRequest<CropGovernoratesResponse>(queryKey, loader)

  const changeCrop = (value: string) => {
    setCrop(value)
    setSeasonChoice('')
  }

  return (
    <>
      <PageIntro eyebrow={t.comparison.eyebrow} title={t.comparison.title} description={t.comparison.subtitle} />
      <section className="filter-panel">
        <div className="filter-grid filter-grid-comparison">
          <SelectField label={t.shared.crop} value={crop} onChange={changeCrop} placeholder={t.comparison.selectCrop} options={metadata.dataset.crops.map((item) => ({ value: item, label: displayCropName(item, language) }))} />
          {cropSeasons.length > 1 ? (
            <SelectField label={t.shared.season} value={seasonChoice} onChange={setSeasonChoice} placeholder={t.comparison.seasonRequired} options={cropSeasons.map((item) => ({ value: item, label: item }))} />
          ) : (
            <div className="fixed-season-field"><span>{t.comparison.fixedSeason}</span><strong>{season || '—'}</strong></div>
          )}
          <SelectField label={t.shared.startYear} value={start} onChange={setStart} placeholder={t.shared.allYears} options={years} />
          <SelectField label={t.shared.endYear} value={end} onChange={setEnd} placeholder={t.shared.allYears} options={years} />
          <SelectField label={t.comparison.metric} value={metric} onChange={(value) => setMetric(value as 'weighted_yield' | 'production')} options={[
            { value: 'weighted_yield', label: t.comparison.yieldMetric },
            { value: 'production', label: t.comparison.productionMetric },
          ]} />
        </div>
        {invalidRange && <p className="field-error" role="alert">{t.shared.startYear}: {start} · {t.shared.endYear}: {end}</p>}
      </section>

      {crop && season && !invalidRange && (
        <RequestBoundary state={state}>
          {(data) => (
            <>
              <SectionCard
                title={`${displayCropName(data.crop, language)} · ${season}`}
                subtitle={t.comparison.chartSummary}
                className="chart-section-card"
              >
                {data.records.length > 0 ? (
                  <Suspense fallback={<ChartLoading />}>
                    <EvidenceBarChart
                      categories={data.records.map((record) => record.source_governorate_names[0] ?? record.governorate)}
                      values={data.records.map((record) => metric === 'production' ? record.reported_production.value : record.active_weighted_yield.value)}
                      label={metric === 'production' ? t.shared.production : t.shared.activeWeightedYield}
                      unavailableLabel={t.shared.valueUnavailable}
                      theme={theme}
                    />
                  </Suspense>
                ) : <SelectionHint text={t.shared.noResults} />}
              </SectionCard>
              <SectionCard title={t.comparison.results} className="results-card">
                <SummaryTable records={data.records} />
              </SectionCard>
            </>
          )}
        </RequestBoundary>
      )}
      {!crop && <SelectionHint text={t.comparison.noCrop} />}
      {crop && cropSeasons.length > 1 && !seasonChoice && <SelectionHint text={t.comparison.seasonRequired} />}
    </>
  )
}

export function CropComparisonScreen() {
  return (
    <PageFrame>
      <MetadataBoundary>{(metadata) => <ComparisonContent metadata={metadata} />}</MetadataBoundary>
    </PageFrame>
  )
}

function ValueCell({ value }: { value: number | null }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  if (value === null) return <span className="missing-cell">{t.shared.missing}</span>
  if (value === 0) return <span aria-label={t.shared.reportedZero} className="zero-cell">0</span>
  return <>{formatNumber(value, language)}</>
}

function StabilityCard({
  label,
  metric,
}: {
  label: string
  metric: Metrics['stability']['production']
}) {
  const { language } = useAppPreferences()
  const t = copy[language]
  return (
    <div className="stability-card">
      <div className="stability-card-heading"><span>{label}</span><span className="stability-count">{formatNumber(metric.annual_observation_count, language)} {t.shared.observedYears.toLowerCase()}</span></div>
      {metric.coefficient_of_variation === null ? (
        <p className="stability-unavailable">{metric.unavailable_reason}</p>
      ) : (
        <div className="stability-values">
          <span><small>Mean</small><strong>{formatNumber(metric.annual_mean, language)}</strong></span>
          <span><small>SD</small><strong>{formatNumber(metric.sample_standard_deviation, language)}</strong></span>
          <span><small>CV</small><strong>{formatNumber(metric.coefficient_of_variation, language)}</strong></span>
        </div>
      )}
      <small className="stability-method">{metric.annual_aggregation}</small>
    </div>
  )
}

function DetailSeason({
  data,
  metadata,
  crop,
  governorate,
}: {
  data: CropGovernorateHistoryResponse['seasons'][number]
  metadata: DatasetMetadata
  crop: string
  governorate: string
}) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const theme = useChartTheme()
  const [metric, setMetric] = useState<'production' | 'area' | 'yield'>('production')
  const metricLabel = metric === 'production' ? t.shared.production : metric === 'area' ? t.shared.area : t.shared.yield
  const keyName = metric
  const observationsByYear = new Map(data.observed_history.map((record) => [record.year, record]))
  const expectedYears = metadata.dataset.period.years
  const chartPoints = expectedYears.map((year) => ({
    year,
    value: observationsByYear.get(year)?.[keyName] ?? null,
  }))
  const forecastUrl = `/forecasts?${new URLSearchParams({ crop, governorate, season: data.season })}`

  return (
    <div className="detail-season">
      <div className="detail-metric-grid">
        <MetricCard label={t.shared.production} value={formatNumber(data.metrics.reported_production.value, language)} detail={t.shared.unitUndocumented} icon={<Database size={17} />} />
        <MetricCard label={t.shared.area} value={formatNumber(data.metrics.recorded_area.value, language)} detail={t.shared.unitUndocumented} icon={<Layers3 size={17} />} accent="teal" />
        <MetricCard label={t.shared.activeWeightedYield} value={formatNumber(data.metrics.active_weighted_yield.value, language)} detail={`${formatNumber(data.metrics.active_weighted_yield.included_records, language)} ${t.shared.sourceRecords}`} icon={<ChartNoAxesCombined size={17} />} accent="blue" />
      </div>
      <div className="history-layout">
        <SectionCard
          title={`${metricLabel} · ${data.season}`}
          subtitle={t.detail.historyChartSummary}
          className="history-chart-card"
          action={
            <div className="metric-tabs" role="group" aria-label={t.detail.historyTitle}>
              {([
                ['production', t.detail.productionHistory],
                ['area', t.detail.areaHistory],
                ['yield', t.detail.yieldHistory],
              ] as const).map(([value, label]) => (
                <button className={metric === value ? 'metric-tab is-active' : 'metric-tab'} key={value} type="button" aria-pressed={metric === value} onClick={() => setMetric(value)}>{label}</button>
              ))}
            </div>
          }
        >
          <Suspense fallback={<ChartLoading />}>
            <HistoricalLineChart years={expectedYears} points={chartPoints} label={`${metricLabel} · ${t.shared.unitUndocumented}`} unavailableLabel={t.shared.valueUnavailable} theme={theme} />
          </Suspense>
        </SectionCard>
        <SectionCard title={t.detail.stabilityTitle} className="stability-panel">
          <StabilityCard label={t.shared.production} metric={data.metrics.stability.production} />
          <StabilityCard label={t.shared.yield} metric={data.metrics.stability.yield} />
          <Link className="button button-secondary forecast-link" to={forecastUrl}>
            {t.detail.viewForecast}<ChevronRight size={15} aria-hidden="true" />
          </Link>
        </SectionCard>
      </div>

      <SectionCard
        title={t.detail.historyTitle}
        subtitle={`${data.season} · ${formatYearCoverage(data.metrics.coverage.distinct_observed_years, language)}`}
        className="results-card history-table-card"
      >
        <QualitySummary metrics={data.metrics} />
        <div className="responsive-table-wrap">
          <table className="evidence-table history-table">
            <caption className="visually-hidden">{t.detail.historyTitle}</caption>
            <thead>
              <tr>
                <th scope="col">{t.shared.year}</th>
                <th scope="col">{t.shared.area}</th>
                <th scope="col">{t.shared.production}</th>
                <th scope="col">{t.shared.yield}</th>
                <th scope="col">{t.shared.seasonLabel}</th>
              </tr>
            </thead>
            <tbody>
              {expectedYears.map((year) => {
                const row = observationsByYear.get(year)
                return (
                  <tr key={year} className={row ? '' : 'no-source-row'}>
                    <th scope="row">{formatYear(year, language)}</th>
                    <td>{row ? <ValueCell value={row.area} /> : <span className="missing-cell">{t.shared.noSourceRow}</span>}</td>
                    <td>{row ? <ValueCell value={row.production} /> : <span className="missing-cell">{t.shared.noSourceRow}</span>}</td>
                    <td>{row ? <ValueCell value={row.yield} /> : <span className="missing-cell">{t.shared.noSourceRow}</span>}</td>
                    <td>{row?.season ?? '—'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  )
}

function CropGovernorateContent({ metadata }: { metadata: DatasetMetadata }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const [searchParams, setSearchParams] = useSearchParams()
  const [crop, setCrop] = useState(searchParams.get('crop') ?? '')
  const [governorate, setGovernorate] = useState(searchParams.get('governorate') ?? '')
  const [season, setSeason] = useState(searchParams.get('season') ?? '')
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const years = useYears(metadata)
  const observedSeasons = crop ? (metadata.dataset.seasons_by_crop[crop] ?? []) : []
  const requiresSeason = observedSeasons.length > 1
  const querySeason = requiresSeason ? season : undefined
  const invalidRange = Boolean(start && end && Number(start) > Number(end))
  const validSelection = metadata.dataset.crops.includes(crop)
    && metadata.dataset.governorates.includes(governorate)
    && observedSeasons.length > 0
    && (!requiresSeason || observedSeasons.includes(season))
  const queryKey = validSelection && !invalidRange
    ? requestKey([crop, governorate, querySeason, start, end])
    : ''
  const filters = useMemo(
    () => ({ season: querySeason, ...selectedYears(start, end) }),
    [querySeason, start, end],
  )
  const loader = useCallback(
    (signal: AbortSignal) => fetchCropGovernorateHistory(crop, governorate, filters, signal),
    [crop, governorate, filters],
  )
  const state = useApiRequest<CropGovernorateHistoryResponse>(queryKey, loader)

  const changeCrop = (value: string) => {
    setCrop(value)
    setSeason('')
  }
  const updateQuery = () => {
    const values = new URLSearchParams()
    if (crop) values.set('crop', crop)
    if (governorate) values.set('governorate', governorate)
    if (season) values.set('season', season)
    setSearchParams(values, { replace: true })
  }
  const handleSubmit = (event: FormEvent) => {
    event.preventDefault()
    updateQuery()
  }

  return (
    <>
      <PageIntro eyebrow={t.detail.eyebrow} title={t.detail.title} description={t.detail.subtitle} />
      <form className="filter-panel" onSubmit={handleSubmit}>
        <div className="filter-grid filter-grid-detail">
          <SelectField label={t.shared.crop} value={crop} onChange={changeCrop} placeholder={t.detail.chooseCrop} options={metadata.dataset.crops.map((item) => ({ value: item, label: displayCropName(item, language) }))} />
          <SelectField label={t.shared.governorate} value={governorate} onChange={setGovernorate} placeholder={t.detail.chooseGovernorate} options={metadata.dataset.governorates.map((item) => ({ value: item, label: item }))} />
          {requiresSeason && <SelectField label={t.shared.season} value={season} onChange={setSeason} placeholder={t.comparison.seasonRequired} options={observedSeasons.map((item) => ({ value: item, label: item }))} />}
          {!requiresSeason && crop && <div className="fixed-season-field"><span>{t.shared.season}</span><strong>{observedSeasons[0] ?? '—'}</strong></div>}
          <SelectField label={t.shared.startYear} value={start} onChange={setStart} placeholder={t.shared.allYears} options={years} />
          <SelectField label={t.shared.endYear} value={end} onChange={setEnd} placeholder={t.shared.allYears} options={years} />
          <button className="button button-primary filter-submit" type="submit" disabled={!validSelection || invalidRange}>
            {t.shared.search}<ChevronRight size={15} aria-hidden="true" />
          </button>
        </div>
        {invalidRange && <p className="field-error" role="alert">{t.shared.startYear}: {start} · {t.shared.endYear}: {end}</p>}
      </form>

      {crop && governorate && (!requiresSeason || season) && !invalidRange ? (
        <RequestBoundary state={state}>
          {(result) => result.seasons.map((seasonData) => (
            <DetailSeason
              key={seasonData.season}
              data={seasonData}
              metadata={metadata}
              crop={crop}
              governorate={governorate}
            />
          ))}
        </RequestBoundary>
      ) : (
        <SelectionHint text={t.detail.noGroup} />
      )}
    </>
  )
}

export function CropGovernorateScreen() {
  return (
    <PageFrame>
      <MetadataBoundary>{(metadata) => <CropGovernorateContent metadata={metadata} />}</MetadataBoundary>
    </PageFrame>
  )
}

type OutlookRequest = {
  crop: string
  governorate?: string
  season: string
  forecast_year: number
}

const OUTLOOK_TARGETS = ['production', 'area', 'yield'] as const
type OutlookTarget = typeof OUTLOOK_TARGETS[number]

type ForecastLabelTexts = {
  productionTarget: string
  areaTarget: string
  yieldTarget: string
}

const MIN_DISPLAY_YEAR = 2010
const MIN_FORECAST_YEAR = 2025
const MAX_FORECAST_YEAR = 2027
const DEFAULT_FORECAST_START_YEAR = MIN_FORECAST_YEAR
const DEFAULT_FORECAST_END_YEAR = 2027

const DISPLAY_UNITS = {
  en: {
    production: 'tons',
    area: 'feddans',
    yield: 'tons / feddan',
    water: 'm³',
    perCapita: 'kg / person / year',
    tradeQuantity: 'tons',
    tradeValue: 'thousand EGP',
  },
  ar: {
    production: 'طن',
    area: 'فدان',
    yield: 'طن / فدان',
    water: 'م³',
    perCapita: 'كجم / فرد / سنة',
    tradeQuantity: 'طن',
    tradeValue: 'ألف جنيه',
  },
} as const

function outlookNumber(value: number | null | undefined, language: 'en' | 'ar', decimals = 0) {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return new Intl.NumberFormat(language === 'ar' ? 'ar-EG-u-nu-latn' : 'en-EG', {
    maximumFractionDigits: decimals,
    useGrouping: true,
  }).format(value)
}

function targetUnit(target: OutlookTarget, language: 'en' | 'ar') {
  return DISPLAY_UNITS[language][target]
}

function climateTitle(name: string, language: 'en' | 'ar') {
  const labels = language === 'ar'
    ? { temp_mean: 'متوسط الحرارة', temp_max: 'أعلى حرارة', precipitation: 'الأمطار', humidity_2m: 'الرطوبة', wind_speed_2m: 'سرعة الرياح' }
    : { temp_mean: 'Average temperature', temp_max: 'Maximum temperature', precipitation: 'Rainfall', humidity_2m: 'Humidity', wind_speed_2m: 'Wind speed' }
  return labels[name as keyof typeof labels]
}

function climateUnit(name: string, language: 'en' | 'ar') {
  const units: Record<string, string> = language === 'ar'
    ? { temp_mean: '°م', temp_max: '°م', precipitation: 'مم', humidity_2m: '%', wind_speed_2m: 'م/ث' }
    : { temp_mean: '°C', temp_max: '°C', precipitation: 'mm', humidity_2m: '%', wind_speed_2m: 'm/s' }
  return units[name] ?? ''
}

function nationalTitle(name: string, language: 'en' | 'ar') {
  const labels: Record<string, { en: string; ar: string }> = {
    'Cropped Area': { en: 'Harvested area', ar: 'المساحة المحصودة' },
    'Cultivated Area': { en: 'Cultivated area', ar: 'المساحة المنزرعة' },
    'Total Agricultural Water Use': { en: 'Agricultural water use', ar: 'استخدام المياه الزراعي' },
    'Irrigation Water Used at Field Level': { en: 'Field irrigation water', ar: 'مياه الري على مستوى الحقل' },
    'Total Agro-Food Exports': { en: 'Agrifood exports', ar: 'صادرات الغذاء والزراعة' },
    'Total Agro-Food Imports': { en: 'Agrifood imports', ar: 'واردات الغذاء والزراعة' },
  }
  return labels[name]?.[language] ?? name
}

function nationalUnit(name: string, language: 'en' | 'ar') {
  if (name.includes('Area')) return language === 'ar' ? 'فدان' : 'feddans'
  if (name.includes('Water')) return language === 'ar' ? 'مليار م³' : 'billion m³'
  return language === 'ar' ? 'مليار دولار' : 'billion USD'
}

function targetTitle(
  target: OutlookTarget,
  labels: ForecastLabelTexts,
) {
  if (target === 'production') return labels.productionTarget
  if (target === 'area') return labels.areaTarget
  return labels.yieldTarget
}

function selectedMethodTitle(method: ForecastIndicator['forecast_strategy'], labels: {
  methodUnavailable: string
  persistenceModel: string
  median3Model: string
  dampedTrendModel: string
  logTrendModel: string
  ridgeModel: string
  etsModel: string
  xgboostModel: string
}) {
  if (!method) return labels.methodUnavailable
  const names: Record<NonNullable<ForecastIndicator['forecast_strategy']>, string> = {
    Persistence: labels.persistenceModel,
    Median3: labels.median3Model,
    DampedTrend: labels.dampedTrendModel,
    LogTrend: labels.logTrendModel,
    Ridge: labels.ridgeModel,
    ETS: labels.etsModel,
    XGBoost: labels.xgboostModel,
  }
  return names[method] ?? method
}

function seasonTitle(
  season: string,
  language: 'en' | 'ar',
  labels: { winterSeason: string; summerSeason: string; perennialSeason: string },
) {
  if (language === 'en') return season
  const seasonNames: Record<string, string> = {
    Winter: labels.winterSeason,
    Summer: labels.summerSeason,
    Perennial: labels.perennialSeason,
  }
  return seasonNames[season] ?? season
}

function ForecastMetricCard({
  result,
  target,
  year,
  startYear,
}: {
  result: CropOutlookResponse
  target: OutlookTarget
  year: number
  startYear: number
}) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const theme = useChartTheme()
  const indicator = result.forecasts_by_year[String(year)][target]
  const label = targetTitle(target, t.forecast)
  const available = indicator.status === 'available' && indicator.value !== null
  const statusDetail = indicator.eligibility.distinct_valid_historical_years < 8
    ? t.forecast.insufficientDetail.replace(
        '{count}',
        outlookNumber(indicator.eligibility.distinct_valid_historical_years, language),
      )
    : indicator.eligibility.latest_valid_observed_year !== result.data_period.historical_cutoff_year
      ? t.forecast.missingCutoffDetail.replace(
          '{year}',
          formatYear(result.data_period.historical_cutoff_year, language),
        )
      : t.forecast.unavailablePrediction
  const chartStartYear = Math.min(startYear, indicator.eligibility.latest_valid_observed_year ?? result.data_period.historical_cutoff_year)
  const years = Array.from({ length: year - chartStartYear + 1 }, (_, index) => chartStartYear + index)
  const points = years.map((year) => {
    const observation = result.agricultural_history.find((item) => item.year === year && item.status === 'observed')
    return {
      year,
      value: observation ? observation[target] : null,
    }
  })
  const forecast = available && indicator.value !== null
    ? {
        latestYear: indicator.eligibility.latest_valid_observed_year ?? result.data_period.historical_cutoff_year,
          forecastYear: year,
        value: indicator.value,
        label: t.forecast.forecastMarker,
        values: [
          ...result.agricultural_history
            .filter((item) => item.status === 'simulated' && item.year <= year)
            .map((item) => ({ year: item.year, value: item[target] })),
          ...result.data_period.forecast_years
            .filter((forecastYear) => forecastYear <= year)
            .map((forecastYear) => ({
              year: forecastYear,
              value: result.forecasts_by_year[String(forecastYear)][target].value,
            })),
        ],
      }
    : undefined

  return (
    <div id={`forecast-detail-${target}`} className="forecast-detail-anchor">
      <SectionCard
      title={t.forecast.forecastTitle.replace('{metric}', label).replace('{year}', formatYear(year, language))}
      subtitle={targetUnit(target, language)}
      className="outlook-forecast-card forecast-primary-card"
      >
      <div className={`forecast-status${available ? ' is-eligible' : ' is-unavailable'}`} role="status">
        <div className="forecast-status-copy">
          <strong>{available ? t.forecast.forecastHeading : t.forecast.estimateUnavailable}</strong>
          {!available && <p>{statusDetail}</p>}
        </div>
        {available && (
          <div className="forecast-value-block">
            <strong>{outlookNumber(indicator.value, language, target === 'yield' ? 2 : 0)}</strong>
            <small>{targetUnit(target, language)}</small>
          </div>
        )}
      </div>
      <Suspense fallback={<ChartLoading />}>
        <HistoricalLineChart
          years={years}
          points={points}
          label={label}
          unavailableLabel={t.shared.valueUnavailable}
          theme={theme}
          forecast={forecast}
          unit={targetUnit(target, language)}
          language={language}
        />
      </Suspense>
      </SectionCard>
    </div>
  )
}

function ForecastHero({
  crop,
  governorate,
  season,
  startYear,
  endYear,
  result,
}: {
  crop: string
  governorate: string
  season: string
  startYear: number
  endYear: number
  result: CropOutlookResponse | null
}) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const selectedForecastYears = result?.data_period.forecast_years.filter((year) => year >= startYear && year <= endYear) ?? []
  const agriculturalForecastsAreFlat = selectedForecastYears.length > 1 && OUTLOOK_TARGETS.every((target) => {
    const values = selectedForecastYears.map((year) => result?.forecasts_by_year[String(year)]?.[target])
    return values.every((entry) => entry?.status === 'available' && entry.value !== null)
      && values.every((entry) => entry?.value === values[0]?.value)
  })
  const agriculturalIndicators = result
    ? OUTLOOK_TARGETS.flatMap((target) => {
        const indicator = result.forecasts_by_year[String(endYear)]?.[target]
        if (!indicator || indicator.status !== 'available' || indicator.value === null) return []
        const Icon = target === 'production' ? Wheat : target === 'area' ? Layers3 : ChartNoAxesCombined
        return [{
          key: target,
          href: `#forecast-detail-${target}`,
          label: targetTitle(target, t.forecast),
          description: (target === 'production'
            ? t.forecast.productionInsight
            : target === 'area' ? t.forecast.areaInsight : t.forecast.yieldInsight
          ).replace('{year}', formatYear(endYear, language)),
          value: indicator.value,
          unit: targetUnit(target, language),
          icon: <Icon size={19} strokeWidth={1.8} aria-hidden="true" />,
          digits: target === 'yield' ? 2 : 0,
        }]
      })
    : []
  const contextualIndicators = result ? [
    {
      key: 'water',
      series: result.historical_context.crop_water,
      label: t.forecast.waterTarget,
      description: t.forecast.waterInsight,
      href: '#forecast-detail-water',
      unit: DISPLAY_UNITS[language].water,
      icon: <Droplets size={19} strokeWidth={1.8} aria-hidden="true" />,
    },
    {
      key: 'imports',
      series: result.historical_context.national_trade.imports,
      label: t.forecast.importsTarget,
      description: t.forecast.tradeInsight,
      href: '#forecast-detail-trade',
      unit: DISPLAY_UNITS[language].tradeQuantity,
      icon: <ArrowDownToLine size={19} strokeWidth={1.8} aria-hidden="true" />,
    },
    {
      key: 'exports',
      series: result.historical_context.national_trade.exports,
      label: t.forecast.exportsTarget,
      description: t.forecast.tradeInsight,
      href: '#forecast-detail-trade',
      unit: DISPLAY_UNITS[language].tradeQuantity,
      icon: <ArrowUpFromLine size={19} strokeWidth={1.8} aria-hidden="true" />,
    },
  ].flatMap(({ key, series, ...indicator }) => {
    const estimate = series.forecasts_by_year[String(endYear)]
    if (
      !series.crop_specific
      || series.forecast_status !== 'available'
      || estimate?.status !== 'available'
      || estimate.value === null
    ) return []
    return [{
      ...indicator,
      description: key === 'water' && estimate.method === 'IntegratedAdaptive'
        ? t.forecast.waterDriversInsight
        : indicator.description,
      key,
      value: estimate.value,
      digits: 1,
    }]
  }) : []
  const availableIndicators = [...agriculturalIndicators, ...contextualIndicators]

  return (
    <section className="outlook-hero" aria-labelledby="outlook-hero-title">
      <div className="outlook-hero-art" aria-hidden="true">
        <span className="outlook-hero-orbit outlook-hero-orbit-outer" />
        <span className="outlook-hero-orbit outlook-hero-orbit-inner" />
        <Sprout className="outlook-hero-sprout" strokeWidth={1.1} />
        <span className="outlook-hero-glow" />
      </div>
      <div className="outlook-hero-heading">
        <p className="outlook-hero-eyebrow"><span />{t.forecast.futureLabel}</p>
        <h2 id="outlook-hero-title">{crop ? displayCropName(crop, language) : t.forecast.cropPlaceholder}</h2>
        <div className="outlook-hero-badges">
          <span className="outlook-hero-badge">
            <MapPin size={15} aria-hidden="true" />
            {governorate || t.forecast.governoratePlaceholder}
          </span>
          <span className="outlook-hero-badge">
            <Layers3 size={15} aria-hidden="true" />
            {season ? seasonTitle(season, language, t.forecast) : t.forecast.seasonPlaceholder}
          </span>
        </div>
        <p className="outlook-hero-description">{t.forecast.futureDescription}</p>
      </div>
      <div className="outlook-hero-period">
        <span>{t.forecast.forecastWindow}</span>
        <strong dir="ltr">
          {formatYear(startYear, language)}<i aria-hidden="true">—</i>{formatYear(endYear, language)}
        </strong>
        <small>{t.forecast.forecastPeriodHint}</small>
      </div>
      {agriculturalForecastsAreFlat && (
        <p className="outlook-repeat-note">{t.forecast.repeatedForecastValues.replace('{years}', selectedForecastYears.map((year) => formatYear(year, language)).join('، '))}</p>
      )}
      <div className="outlook-hero-indicators" aria-label={t.forecast.availableIndicators}>
        {availableIndicators.length > 0 ? availableIndicators.map(({ key, href, label, description, value, unit, icon, digits }) => {
          return (
            <a className={`outlook-indicator-card outlook-indicator-${key}`} href={href} key={key}>
              <span className="outlook-indicator-icon">{icon}</span>
              <span className="outlook-indicator-copy">
                <strong>{label}</strong>
                <small>{description}</small>
              </span>
              <span className="outlook-indicator-value">
                <strong>{outlookNumber(value, language, digits)}</strong>
                <small>{unit}</small>
              </span>
              <ArrowUpRight className="outlook-indicator-arrow" size={16} aria-hidden="true" />
            </a>
          )
        }) : (
          <p className="outlook-no-indicators">
            {result ? t.forecast.noForecastIndicators : t.forecast.selectToExplore}
          </p>
        )}
      </div>
    </section>
  )
}

function HistoricalSeriesPanel({
  series,
  title,
  forecastYears,
  forecastYear,
  unitNote,
  showChange = false,
}: {
  series: CropOutlookResponse['historical_context']['crop_water']
  title: string
  forecastYears: number[]
  forecastYear: number
  unitNote: string
  showChange?: boolean
}) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const theme = useChartTheme()
  const hasWaterSource = series.value_columns.includes('water_source')
  const sources = hasWaterSource ? (series.available_sources ?? []) : [null]
  const panelTitle = series.reference_series ? t.forecast.cropWaterReference : title
  const scopeNote = series.reference_series
    ? t.forecast.waterReferenceScope
    : series.governorate_specific ? t.forecast.governorateWaterScope : t.forecast.nationalCropScope
  const waterSourceTitle = (source: string) => source.toLowerCase().includes('surface')
    ? t.forecast.surfaceWater
    : source.toLowerCase().includes('ground') ? t.forecast.groundwater : source.replaceAll('_', ' ')
  return (
    <SectionCard title={panelTitle} subtitle={scopeNote} className="outlook-context-card">
      {sources.length ? <div className="series-forecast-grid">{sources.map((source) => {
        const rows = series.records.filter((record) => source === null || record.water_source === source)
        const forecasts = source === null ? series.forecasts_by_year : (series.forecasts_by_source[source] ?? {})
        const observed = rows.filter((record) => record.value !== null && record.status === 'observed')
        const latest = observed.at(-1)
        const values = Object.entries(forecasts)
          .filter(([year]) => forecastYears.includes(Number(year)))
          .map(([year, estimate]) => ({ year: Number(year), value: estimate.value }))
        const lastEstimate = forecasts[String(forecastYear)]
        const waterChange = showChange && latest?.value !== null && latest?.value !== undefined
          && lastEstimate?.status === 'available' && lastEstimate.value !== null
          ? lastEstimate.value - latest.value
          : null
        const waterChangePercent = waterChange !== null && latest?.value
          ? Math.abs((waterChange / Math.abs(latest.value)) * 100)
          : null
        const waterChangeDirection = waterChange === null
          ? 'unavailable'
          : waterChange > 0 ? 'increase' : waterChange < 0 ? 'decrease' : 'steady'
        const chartYears = Array.from({ length: forecastYear + 1 - (rows[0]?.year ?? 2010) }, (_, index) => (rows[0]?.year ?? 2010) + index)
        return (
          <article className="series-forecast-item" key={source ?? title}>
            {source && <h4>{waterSourceTitle(source)}</h4>}
            <div className="series-result-number">
              <span>{t.forecast.expectedInYear.replace('{year}', formatYear(forecastYear, language))}</span>
              <strong>{lastEstimate?.status === 'available' ? outlookNumber(lastEstimate.value, language, 1) : t.forecast.notAvailable}</strong>
              <small>{unitNote}</small>
            </div>
            {showChange && (
              <div className={`water-change-card is-${waterChangeDirection}`}>
                <span>{series.reference_series ? t.forecast.waterReferenceChange : t.forecast.waterChange}</span>
                {waterChange === null ? (
                  <strong>{t.forecast.waterChangeUnavailable}</strong>
                ) : waterChangeDirection === 'steady' ? (
                  <>
                    <strong>{t.forecast.waterNoChange}</strong>
                    <small>{t.forecast.waterNoChangeDetail.replace('{year}', formatYear(latest?.year, language))}</small>
                  </>
                ) : (
                  <>
                    <strong>{(waterChangeDirection === 'increase' ? t.forecast.waterIncrease : t.forecast.waterDecrease)
                      .replace('{percent}', waterChangePercent === null ? t.forecast.waterPercentUnavailable : `${outlookNumber(waterChangePercent, language, 1)}%`)}</strong>
                    <small>{(waterChangeDirection === 'increase' ? t.forecast.waterIncreaseDetail : t.forecast.waterDecreaseDetail)
                      .replace('{amount}', outlookNumber(Math.abs(waterChange), language, 1))
                      .replace('{unit}', unitNote)
                      .replace('{year}', formatYear(latest?.year, language))
                      .replace('{target}', formatYear(forecastYear, language))}</small>
                  </>
                )}
              </div>
            )}
            {rows.length > 0 && (
              <Suspense fallback={<ChartLoading />}>
                <HistoricalLineChart
                  years={chartYears}
                  points={rows.filter((record) => record.status === 'observed').map((record) => ({ year: record.year, value: record.value }))}
                  label={title}
                  unavailableLabel={t.shared.valueUnavailable}
                  theme={theme}
                  forecast={latest && values.some((point) => point.value !== null) ? {
                    latestYear: latest.year,
                    forecastYear,
                    value: lastEstimate?.value ?? 0,
                    label: t.forecast.forecastMarker,
                    values,
                  } : undefined}
                  unit={unitNote}
                  language={language}
                />
              </Suspense>
            )}
            <p className="series-interpolation-note">{t.forecast.interpolatedNote}</p>
            <div className="series-yearly-values">
              {Object.entries(forecasts).filter(([year]) => forecastYears.includes(Number(year))).map(([year, estimate]) => (
                <span key={year}><small>{year}</small><strong>{estimate.status === 'available' ? `${outlookNumber(estimate.value, language, 1)} ${unitNote}` : '—'}</strong></span>
              ))}
            </div>
            {lastEstimate?.strategy && (
              <div className="series-method-note">
                <strong>{t.forecast.selectedMethodLabel}: {selectedMethodTitle(lastEstimate.strategy ?? null, t.forecast)}</strong>
                {lastEstimate.latest_observed_year !== null && lastEstimate.latest_observed_year !== undefined && (
                  <small>{t.forecast.historyThroughYear.replace('{year}', formatYear(lastEstimate.latest_observed_year, language))}</small>
                )}
                {lastEstimate.evaluation_wape_fraction !== null && lastEstimate.evaluation_wape_fraction !== undefined && (
                  <small>{t.forecast.historicalWape}: {outlookNumber(lastEstimate.evaluation_wape_fraction * 100, language, 1)}%</small>
                )}
              </div>
            )}
            <p className="series-scope-note">{unitNote}</p>
            <details className="series-history-details">
              <summary>{t.forecast.showHistory}</summary>
              <div className="responsive-table-wrap">
                <table className="evidence-table"><thead><tr><th>{t.shared.year}</th><th className="numeric-cell">{t.forecast.observedValue}</th></tr></thead>
                  <tbody>{rows.map((record, index) => <tr key={`${record.year}-${index}`}><th>{formatYear(record.year, language)}</th><td className="numeric-cell">{record.value === null ? t.forecast.missingValue : `${outlookNumber(record.value, language, 1)} ${unitNote}`}</td></tr>)}</tbody>
                </table>
              </div>
            </details>
          </article>
        )
      })}</div> : <p className="series-scope-note">{t.forecast.noHistoricalSeries}</p>}
    </SectionCard>
  )
}

function OutlookResult({ result, startYear, endYear }: { result: CropOutlookResponse; startYear: number; endYear: number }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const context = result.historical_context
  const tradeSeries = Object.entries(context.national_trade)
  const forecastYears = result.data_period.forecast_years.filter((year) => year >= startYear && year <= endYear)

  return (
    <div className="forecast-result">
      {result.geographic_scope === 'egypt' && (
        <p className="forecast-country-scope-note">
          {t.forecast.countrywideCoverageNote
            .replace(
              '{available}',
              formatNumber(result.countrywide_forecast_coverage?.[String(endYear)]?.available_governorates ?? 0, language),
            )
            .replace(
              '{total}',
              formatNumber(result.countrywide_forecast_coverage?.[String(endYear)]?.source_governorates ?? 0, language),
            )}
        </p>
      )}
      <div className="outlook-target-grid">
        {OUTLOOK_TARGETS.map((target) => (
          <ForecastMetricCard key={target} result={result} target={target} year={endYear} startYear={startYear} />
        ))}
      </div>

      <SectionCard title={t.forecast.fourYearTable} subtitle={t.forecast.exploratoryHorizon} className="outlook-annual-card-section">
        <div className="outlook-annual-grid">
          {forecastYears.map((year) => (
            <article className="outlook-annual-card" key={year}>
              <h4>{formatYear(year, language)}</h4>
              {OUTLOOK_TARGETS.map((target) => {
                const estimate = result.forecasts_by_year[String(year)][target]
                return <div className="outlook-annual-value" key={target}>
                  <span>{targetTitle(target, t.forecast)}</span>
                  <strong>{estimate.status === 'available' && estimate.value !== null ? `${outlookNumber(estimate.value, language, target === 'yield' ? 2 : 0)} ${targetUnit(target, language)}` : t.forecast.notAvailable}</strong>
                </div>
              })}
            </article>
          ))}
        </div>
        <details className="outlook-year-table-details">
          <summary>{t.forecast.showAnnualTable}</summary>
          <div className="responsive-table-wrap">
          <table className="evidence-table">
            <thead><tr>
              <th scope="col">{t.shared.year}</th>
              {OUTLOOK_TARGETS.map((target) => <th scope="col" className="numeric-cell" key={target}>{targetTitle(target, t.forecast)} ({targetUnit(target, language)})</th>)}
            </tr></thead>
            <tbody>{forecastYears.map((year) => (
              <tr key={year}>
                <th scope="row">{formatYear(year, language)}</th>
                {OUTLOOK_TARGETS.map((target) => {
                  const item = result.forecasts_by_year[String(year)][target]
                  return <td className="numeric-cell" key={target}>{item.status === 'available' ? `${outlookNumber(item.value, language, target === 'yield' ? 2 : 0)} ${targetUnit(target, language)}` : t.forecast.notAvailable}</td>
                })}
              </tr>
            ))}</tbody>
          </table>
          </div>
        </details>
      </SectionCard>

      <SectionCard id="forecast-detail-water" title={t.forecast.waterOutlook} subtitle={t.forecast.historicalOnly} className="outlook-context-grid">
        <HistoricalSeriesPanel series={context.crop_water} title={t.forecast.cropWaterHistory} forecastYears={forecastYears} forecastYear={endYear} unitNote={DISPLAY_UNITS[language].water} showChange />
        <HistoricalSeriesPanel series={context.governorate_water} title={t.forecast.governorateWaterContext} forecastYears={forecastYears} forecastYear={endYear} unitNote={DISPLAY_UNITS[language].water} />
      </SectionCard>

      <SectionCard id="forecast-detail-trade" title={t.forecast.nationalContext} subtitle={t.forecast.historicalOnly} className="outlook-context-grid">
        <HistoricalSeriesPanel series={context.national_per_capita} title={t.forecast.perCapitaHistory} forecastYears={forecastYears} forecastYear={endYear} unitNote={DISPLAY_UNITS[language].perCapita} />
        {tradeSeries.map(([key, series]) => (
          <HistoricalSeriesPanel key={key} series={series} title={t.forecast.tradeLabels[key as keyof typeof t.forecast.tradeLabels]} forecastYears={forecastYears} forecastYear={endYear} unitNote={key.endsWith('_value') ? DISPLAY_UNITS[language].tradeValue : DISPLAY_UNITS[language].tradeQuantity} />
        ))}
      </SectionCard>

      <SectionCard title={t.forecast.otherDatasets} subtitle={t.forecast.scenarioDataNote} className="outlook-context-grid">
        {[{ title: t.forecast.climateOutlook, data: context.climate }, { title: t.forecast.nationalIndicators, data: context.national_indicators }].map(({ title, data }) => (
          <article className="series-forecast-item" key={title}>
            <h3>{title}</h3>
            <p className="series-scope-note">{data.reason}</p>
            <div className="scenario-context-years">
              {(data.records ?? []).filter((record) => record.year >= 2025).map((record) => (
                <div className="scenario-year-values" key={record.year}>
                  <strong>{formatYear(record.year, language)}</strong>
                  {(title === t.forecast.climateOutlook
                    ? ['temp_mean', 'temp_max', 'precipitation', 'humidity_2m', 'wind_speed_2m']
                    : data.value_columns
                  ).filter((name) => name in record.values).map((name) => {
                    const value = record.values[name]
                    const isClimate = title === t.forecast.climateOutlook
                    const unit = isClimate ? climateUnit(name, language) : nationalUnit(name, language)
                    const label = isClimate ? climateTitle(name, language) : nationalTitle(name, language)
                    const detail = record.forecast_details?.[name]
                    return (
                      <span key={name}>
                        <small>{label}{unit ? ` (${unit})` : ''}</small>
                        <strong>{value === null ? t.forecast.missingValue : outlookNumber(value, language, 1)}</strong>
                        {detail?.status === 'available' && detail.strategy && (
                          <small>{t.forecast.selectedMethodLabel}: {selectedMethodTitle(detail.strategy, t.forecast)}</small>
                        )}
                        {detail?.evaluation_wape_fraction != null && (
                          <small>{t.forecast.historicalWape}: {outlookNumber(detail.evaluation_wape_fraction * 100, language, 1)}%</small>
                        )}
                      </span>
                    )
                  })}
                </div>
              ))}
            </div>
          </article>
        ))}
      </SectionCard>

    </div>
  )
}

function ForecastContent({ metadata }: { metadata: DatasetMetadata }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const [searchParams] = useSearchParams()
  const [crop, setCrop] = useState(searchParams.get('crop') ?? '')
  const [governorate, setGovernorate] = useState(searchParams.get('governorate') ?? '')
  const [seasonChoice, setSeasonChoice] = useState(searchParams.get('season') ?? '')
  const [startYear, setStartYear] = useState(String(DEFAULT_FORECAST_START_YEAR))
  const [forecastYear, setForecastYear] = useState(String(DEFAULT_FORECAST_END_YEAR))
  const [submission, setSubmission] = useState<OutlookRequest | null>(null)
  const availableCrops = metadata.dataset.outlook_crops ?? metadata.dataset.crops
  const selectedCrop = availableCrops.includes(crop) ? crop : ''
  const seasons = selectedCrop ? (metadata.dataset.seasons_by_crop[selectedCrop] ?? []) : []
  const season = seasons.length === 1 ? seasons[0] : seasonChoice
  const forecastYearValue = Number(forecastYear)
  const startYearValue = Number(startYear)
  const canSubmit = availableCrops.includes(selectedCrop)
    && (!governorate || metadata.dataset.governorates.includes(governorate))
    && seasons.includes(season)
    && Number.isInteger(startYearValue)
    && startYearValue >= MIN_DISPLAY_YEAR
    && startYearValue <= forecastYearValue
    && forecastYearValue >= MIN_FORECAST_YEAR
    && forecastYearValue <= MAX_FORECAST_YEAR
  const requestKey = submission ? JSON.stringify(submission) : ''
  const loader = useCallback((signal: AbortSignal) => {
    if (!submission) return Promise.reject(new Error('Choose a complete crop outlook before requesting a result.'))
    return fetchCropOutlook(submission, signal)
  }, [submission])
  const state = useApiRequest<CropOutlookResponse>(requestKey, loader)
  const heroResult = state.status === 'success' ? state.data : null

  const updateCrop = (value: string) => {
    setCrop(value)
    setSeasonChoice('')
    setSubmission(null)
  }
  const updateGovernorate = (value: string) => {
    setGovernorate(value)
    setSubmission(null)
  }
  const updateSeason = (value: string) => {
    setSeasonChoice(value)
    setSubmission(null)
  }
  const updateStartYear = (value: string) => {
    const nextStartYear = Number(value)
    setStartYear(value)
    if (nextStartYear > forecastYearValue) setForecastYear(String(Math.max(MIN_FORECAST_YEAR, nextStartYear)))
    setSubmission(null)
  }
  const updateYear = (value: string) => {
    setForecastYear(value)
    setSubmission(null)
  }
  const handleSubmit = (event: FormEvent) => {
    event.preventDefault()
    if (!canSubmit) return
    const year = Number(forecastYear)
    setSubmission({
      crop,
      governorate: governorate || undefined,
      season,
      forecast_year: year,
    })
  }

  return (
    <>
    <PageIntro eyebrow={t.forecast.eyebrow} title={t.forecast.title} description={t.forecast.subtitle} />
    <form className="filter-panel forecast-form" onSubmit={handleSubmit}>
        <div className="filter-grid forecast-filter-grid">
          <SelectField label={t.shared.crop} value={selectedCrop} onChange={updateCrop} placeholder={t.forecast.chooseCropWithData} options={availableCrops.map((item) => ({ value: item, label: displayCropName(item, language) }))} />
          <SelectField label={t.shared.governorate} value={governorate} onChange={updateGovernorate} placeholder={t.forecast.allEgyptPlaceholder} options={metadata.dataset.governorates.map((item) => ({ value: item, label: item }))} />
          {seasons.length > 1 ? (
            <SelectField label={t.shared.season} value={seasonChoice} onChange={updateSeason} placeholder={t.comparison.seasonRequired} options={seasons.map((item) => ({ value: item, label: item }))} />
          ) : (
            <div className="fixed-season-field"><span>{t.shared.season}</span><strong>{season || '—'}</strong></div>
          )}
          <div className="fixed-season-field"><span>{t.forecast.outlookType}</span><strong>{t.forecast.completeOutlook}</strong></div>
          <SelectField
            label={t.forecast.fromYear}
            value={startYear}
            onChange={updateStartYear}
            options={Array.from({ length: MAX_FORECAST_YEAR - MIN_DISPLAY_YEAR + 1 }, (_, index) => MIN_DISPLAY_YEAR + index).map((year) => ({ value: String(year), label: formatYear(year, language) }))}
          />
          <SelectField
            label={t.forecast.toYear}
            value={forecastYear}
            onChange={updateYear}
            options={Array.from({ length: MAX_FORECAST_YEAR - Math.max(MIN_FORECAST_YEAR, startYearValue) + 1 }, (_, index) => Math.max(MIN_FORECAST_YEAR, startYearValue) + index).map((year) => ({ value: String(year), label: formatYear(year, language) }))}
          />
          <button className="button button-primary filter-submit" type="submit" disabled={!canSubmit}>
            {t.forecast.runOutlook}<ChevronRight size={15} aria-hidden="true" />
          </button>
        </div>
      </form>
      <p className="forecast-range-help">{t.forecast.rangeSelectionHelp}</p>

      {submission && (
        <ForecastHero
          crop={submission.crop}
          governorate={submission.governorate ?? t.forecast.allEgyptLabel}
          season={submission.season}
          startYear={startYearValue}
          endYear={submission.forecast_year}
          result={heroResult}
        />
      )}

      {submission ? (
        <RequestBoundary state={state}>
          {(result) => <OutlookResult result={result} startYear={startYearValue} endYear={forecastYearValue} />}
        </RequestBoundary>
      ) : (
        <SelectionHint text={t.forecast.noSelection} />
      )}
    </>
  )
}

export function ForecastScreen() {
  return (
    <PageFrame showEvidenceBadge={false}>
      <MetadataBoundary>{(metadata) => <ForecastContent metadata={metadata} />}</MetadataBoundary>
    </PageFrame>
  )
}

function MethodologyPanel({
  title,
  body,
  formula,
}: {
  title: string
  body: string
  formula?: string
}) {
  const { language } = useAppPreferences()
  const t = copy[language]
  return (
    <details className="methodology-panel">
      <summary>
        <span>{title}</span>
        <ChevronRight size={16} aria-hidden="true" />
      </summary>
      <div className="methodology-content">
        <p>{body}</p>
        {formula && <div className="methodology-formula"><strong>{t.methodology.formula}</strong><p>{formula}</p></div>}
      </div>
    </details>
  )
}

function MethodologyContent({ metadata }: { metadata: DatasetMetadata }) {
  const { language } = useAppPreferences()
  const t = copy[language]
  const summary = metadata.dataset.summary
  return (
    <>
      <PageIntro eyebrow={t.methodology.eyebrow} title={t.methodology.title} description={t.methodology.subtitle} />
      <div className="metric-grid">
        <MetricCard label={t.dashboard.records} value={formatNumber(summary.rows, language)} detail={metadata.dataset.name} icon={<Database size={18} />} />
        <MetricCard label={t.dashboard.cropCategories} value={formatNumber(summary.crop_count, language)} detail={t.shared.crop} icon={<Wheat size={18} />} accent="teal" />
        <MetricCard label={t.dashboard.governorates} value={formatNumber(summary.governorate_count, language)} detail={t.shared.governorate} icon={<MapPin size={18} />} accent="blue" />
        <MetricCard label={t.shared.observedYears} value={`${formatYear(summary.first_year, language)}–${formatYear(summary.latest_year, language)}`} detail={`${formatNumber(summary.dataset_year_count, language)} ${t.shared.observedYears.toLowerCase()}`} icon={<CalendarDays size={18} />} accent="amber" />
      </div>
      <SectionCard title={t.methodology.recentEvidence} subtitle={t.methodology.scopeBody} className="methodology-card">
        <div className="methodology-list">
          <MethodologyPanel title={t.methodology.scope} body={t.methodology.scopeBody} />
          <MethodologyPanel title={t.methodology.coverage} body={t.methodology.coverageBody} />
          <MethodologyPanel title={t.methodology.zeroMissing} body={t.methodology.zeroMissingBody} />
          <MethodologyPanel title={`${t.methodology.productionArea} · ${t.methodology.weightedYield}`} body={`${t.methodology.productionBody} ${t.methodology.yieldBody}`} formula={t.methodology.weightedYieldFormula} />
          <MethodologyPanel title={t.methodology.stability} body={t.methodology.stabilityBody} formula={t.methodology.stabilityFormula} />
          <MethodologyPanel title={t.methodology.persistence} body={t.methodology.persistenceBody} formula={t.methodology.persistenceFormula} />
          <MethodologyPanel title={t.methodology.limits} body={t.methodology.limitsBody} />
        </div>
      </SectionCard>
    </>
  )
}

export function MethodologyScreen() {
  return (
    <PageFrame>
      <MetadataBoundary>{(metadata) => <MethodologyContent metadata={metadata} />}</MetadataBoundary>
    </PageFrame>
  )
}
