import type { ReactNode } from 'react'
import { AlertCircle, ArrowUpRight, Database, RefreshCw } from 'lucide-react'
import { ApiError } from './api'
import { useAppPreferences } from './preferencesContext'
import { copy } from './translations'
import type { RequestState } from './useApiRequest'

export function ScreenIntro({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string
  title: string
  description: string
  action?: ReactNode
}) {
  return (
    <div className="screen-intro">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  )
}

export function MetricCard({
  label,
  value,
  detail,
  icon,
  accent = 'green',
}: {
  label: string
  value: string
  detail?: string
  icon: ReactNode
  accent?: 'green' | 'teal' | 'blue' | 'amber'
}) {
  return (
    <article className={`metric-card accent-${accent}`}>
      <div className="metric-card-top">
        <span className="metric-label">{label}</span>
        <span className="metric-icon" aria-hidden="true">{icon}</span>
      </div>
      <strong className="metric-value">{value}</strong>
      {detail && <span className="metric-detail">{detail}</span>}
    </article>
  )
}

export function SelectField({
  label,
  value,
  options,
  onChange,
  placeholder,
  disabled = false,
}: {
  label: string
  value: string
  options: Array<{ value: string; label: string }>
  onChange: (value: string) => void
  placeholder?: string
  disabled?: boolean
}) {
  return (
    <label className="field-control">
      <span>{label}</span>
      <select
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
      >
        {placeholder !== undefined && <option value="">{placeholder}</option>}
        {options.map((option) => (
          <option value={option.value} key={option.value}>{option.label}</option>
        ))}
      </select>
    </label>
  )
}

export function RequestBoundary<T>({
  state,
  children,
}: {
  state: RequestState<T>
  children: (data: T) => ReactNode
}) {
  const { language } = useAppPreferences()
  const t = copy[language]

  if (state.status === 'idle') return null
  if (state.status === 'loading') {
    return (
      <div className="loading-panel" role="status" aria-busy="true">
        <span className="loading-spinner" aria-hidden="true" />
        <span>{t.shared.loading}</span>
      </div>
    )
  }
  if (state.status === 'error') {
    const noData = state.error instanceof ApiError && state.error.code === 'no_matching_data'
    const outdatedApi = state.error instanceof ApiError && (
      state.error.code === 'not_found'
      || state.error.code === 'internal_error'
      || (state.error.code === 'invalid_forecast_request' && /one.step|one step|2025|latest agricultural source year/i.test(state.error.message))
    )
    return (
      <div className={noData ? 'empty-panel' : 'error-panel'} role={noData ? 'status' : 'alert'}>
        <div className="state-icon" aria-hidden="true">
          {noData ? <Database size={19} /> : <AlertCircle size={19} />}
        </div>
        <div className="state-copy">
          <strong>{noData ? t.errors.noDataTitle : outdatedApi ? t.errors.outdatedApiTitle : t.errors.title}</strong>
          <p>{noData ? t.errors.noDataBody : outdatedApi ? t.errors.outdatedApiBody : t.errors.body}</p>
          {state.error instanceof ApiError && state.error.requestId && (
            <small>Request ID: <bdi>{state.error.requestId}</bdi></small>
          )}
        </div>
        {!noData && (
          <button type="button" className="button button-secondary retry-button" onClick={state.retry}>
            <RefreshCw size={15} aria-hidden="true" />
            {t.shared.retry}
          </button>
        )}
      </div>
    )
  }
  return children(state.data)
}

export function SectionCard({
  id,
  title,
  subtitle,
  action,
  children,
  className = '',
}: {
  id?: string
  title: string
  subtitle?: string
  action?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section id={id} className={`section-card ${className}`}>
      <div className="section-card-heading">
        <div>
          <h3>{title}</h3>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  )
}

export function LinkAction({ children }: { children: ReactNode }) {
  return (
    <span className="link-action">
      {children}
      <ArrowUpRight size={15} aria-hidden="true" />
    </span>
  )
}
