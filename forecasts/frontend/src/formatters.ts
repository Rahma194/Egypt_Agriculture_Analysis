export function formatNumber(value: number | null | undefined, language: 'en' | 'ar'): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return new Intl.NumberFormat(language === 'ar' ? 'ar-EG-u-nu-latn' : 'en-EG', {
    maximumFractionDigits: 2,
    useGrouping: true,
  }).format(value)
}

export function formatYear(value: number | null | undefined, language: 'en' | 'ar'): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return new Intl.NumberFormat(language === 'ar' ? 'ar-EG-u-nu-latn' : 'en-EG', {
    maximumFractionDigits: 0,
    useGrouping: false,
  }).format(value)
}

export function formatYearCoverage(years: number[], language: 'en' | 'ar'): string {
  if (years.length === 0) return '—'
  return `${formatNumber(years.length, language)} · ${formatYear(years[0], language)}–${formatYear(years.at(-1), language)}`
}
