import type { EChartsOption } from 'echarts'
import * as echarts from 'echarts/core'
import ReactEChartsCore from 'echarts-for-react/lib/core'
import { BarChart, LineChart } from 'echarts/charts'
import {
  GridComponent,
  LegendComponent,
  TooltipComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { formatNumber } from './formatters'

echarts.use([
  BarChart,
  CanvasRenderer,
  GridComponent,
  LegendComponent,
  LineChart,
  TooltipComponent,
])

export interface ChartPoint {
  year: number
  value: number | null
}

function interpolateGaps(points: ChartPoint[], years: number[]) {
  const actual = new Map(points.map((point) => [point.year, point.value]))
  const known = years.map((year, index) => actual.get(year) == null ? null : { index, value: actual.get(year)! })
    .filter((point): point is { index: number; value: number } => point !== null)
  const bridged = new Map<number, number>()
  for (let pointIndex = 0; pointIndex < known.length - 1; pointIndex += 1) {
    const left = known[pointIndex]
    const right = known[pointIndex + 1]
    if (right.index - left.index < 2) continue
    for (let index = left.index; index <= right.index; index += 1) {
      const fraction = (index - left.index) / (right.index - left.index)
      bridged.set(years[index], left.value + (right.value - left.value) * fraction)
    }
  }
  return bridged
}

function chartColors(theme: 'light' | 'dark') {
  return theme === 'dark'
    ? { text: '#C2CEC4', muted: '#9AA99D', grid: '#34443A', primary: '#34D399', teal: '#2DD4BF', amber: '#FBBF24', background: '#18221C' }
    : { text: '#526158', muted: '#68766E', grid: '#DCE4DD', primary: '#059669', teal: '#0D9488', amber: '#B45309', background: '#FFFFFF' }
}

export function AnnualCountChart({
  points,
  label,
  theme,
}: {
  points: Array<{ year: number; record_count: number }>
  label: string
  theme: 'light' | 'dark'
}) {
  const colors = chartColors(theme)
  const option: EChartsOption = {
    animationDuration: 450,
    grid: { top: 16, right: 12, bottom: 12, left: 12, containLabel: true },
    tooltip: { trigger: 'axis', confine: true },
    xAxis: {
      type: 'category',
      data: points.map((point) => String(point.year)),
      boundaryGap: true,
      axisLabel: { color: colors.muted, fontFamily: 'inherit', fontSize: 11 },
      axisLine: { lineStyle: { color: colors.grid } },
      axisTick: { show: false },
    },
    yAxis: {
      type: 'value',
      name: label,
      nameTextStyle: { color: colors.muted, fontFamily: 'inherit', fontSize: 10, padding: [0, 0, 8, 0] },
      axisLabel: { color: colors.muted, fontFamily: 'inherit', fontSize: 10 },
      splitLine: { lineStyle: { color: colors.grid, type: 'dashed' } },
    },
    series: [{
      type: 'bar',
      name: label,
      data: points.map((point) => point.record_count),
      barMaxWidth: 26,
      itemStyle: { color: colors.primary, borderRadius: [5, 5, 0, 0] },
      emphasis: { itemStyle: { color: colors.teal } },
    }],
  }
  return (
    <div className="chart-frame" role="img" aria-label={`${label}: ${points.map((point) => `${point.year} ${point.record_count}`).join(', ')}`}>
      <ReactEChartsCore echarts={echarts} option={option} notMerge lazyUpdate style={{ height: 282, width: '100%' }} />
    </div>
  )
}

export function EvidenceBarChart({
  categories,
  values,
  label,
  unavailableLabel,
  theme,
}: {
  categories: string[]
  values: Array<number | null>
  label: string
  unavailableLabel: string
  theme: 'light' | 'dark'
}) {
  const colors = chartColors(theme)
  const height = Math.max(270, Math.min(540, categories.length * 38 + 55))
  const option: EChartsOption = {
    animationDuration: 350,
    grid: { top: 10, right: 22, bottom: 14, left: 8, containLabel: true },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, confine: true },
    xAxis: {
      type: 'value',
      name: label,
      nameLocation: 'middle',
      nameGap: 28,
      nameTextStyle: { color: colors.muted, fontFamily: 'inherit', fontSize: 10 },
      axisLabel: { color: colors.muted, fontFamily: 'inherit', fontSize: 10 },
      splitLine: { lineStyle: { color: colors.grid, type: 'dashed' } },
    },
    yAxis: {
      type: 'category',
      data: categories,
      inverse: true,
      axisLabel: { color: colors.text, fontFamily: 'inherit', fontSize: 11, width: 140, overflow: 'truncate' },
      axisLine: { show: false },
      axisTick: { show: false },
    },
    series: [{
      type: 'bar',
      name: label,
      data: values,
      barMaxWidth: 20,
      itemStyle: { color: colors.primary, borderRadius: [0, 5, 5, 0] },
      emphasis: { itemStyle: { color: colors.teal } },
    }],
  }
  return (
    <div className="chart-frame" role="img" aria-label={`${label}: ${categories.map((category, index) => `${category} ${values[index] ?? unavailableLabel}`).join('; ')}`}>
      <ReactEChartsCore echarts={echarts} option={option} notMerge lazyUpdate style={{ height, width: '100%' }} />
    </div>
  )
}

export function HistoricalLineChart({
  years,
  points,
  label,
  unit = '',
  language = 'en',
  unavailableLabel,
  theme,
  forecast,
  bridgeGaps = false,
  simulatedLabel = 'Illustrative interpolation',
}: {
  years: number[]
  points: ChartPoint[]
  label: string
  unit?: string
  language?: 'en' | 'ar'
  unavailableLabel: string
  theme: 'light' | 'dark'
  forecast?: { latestYear: number; forecastYear: number; value: number; label: string; values?: ChartPoint[] }
  bridgeGaps?: boolean
  simulatedLabel?: string
}) {
  const colors = chartColors(theme)
  const valueByYear = new Map(points.map((point) => [point.year, point.value]))
  const forecastByYear = new Map((forecast?.values ?? []).map((point) => [point.year, point.value]))
  const bridgedByYear = bridgeGaps ? interpolateGaps(points, years) : new Map<number, number>()
  const series: NonNullable<EChartsOption['series']> = [{
    type: 'line',
    name: label,
    data: years.map((year) => valueByYear.get(year) ?? null),
    connectNulls: false,
    showSymbol: true,
    symbolSize: 7,
    lineStyle: { color: colors.primary, width: 2.5 },
    itemStyle: { color: colors.primary, borderColor: colors.background, borderWidth: 2 },
    areaStyle: forecast ? undefined : { color: colors.primary, opacity: theme === 'dark' ? 0.1 : 0.08 },
  }]
  if (bridgedByYear.size > 0) {
    series.push({
      type: 'line',
      name: simulatedLabel,
      data: years.map((year) => bridgedByYear.get(year) ?? null),
      connectNulls: false,
      showSymbol: true,
      symbolSize: 5,
      lineStyle: { color: colors.teal, width: 2, type: 'dotted' },
      itemStyle: { color: colors.teal, borderColor: colors.background, borderWidth: 1 },
    })
  }
  if (forecast) {
    series.push({
      type: 'line',
      name: forecast.label,
      data: years.map((year) => (
        year === forecast.latestYear
          ? valueByYear.get(year) ?? null
          : forecastByYear.has(year) ? forecastByYear.get(year) : year === forecast.forecastYear ? forecast.value : null
      )),
      connectNulls: true,
      showSymbol: true,
      symbolSize: 8,
      lineStyle: { color: colors.amber, width: 2.5, type: 'dashed' },
      itemStyle: { color: colors.amber, borderColor: colors.background, borderWidth: 2 },
    })
  }
  const option: EChartsOption = {
    animationDuration: 350,
    grid: { top: 26, right: 30, bottom: forecast || bridgedByYear.size ? 68 : 34, left: 72, containLabel: true },
    tooltip: {
      trigger: 'item',
      confine: false,
      appendToBody: true,
      valueFormatter: (value) => `${formatNumber(Number(value), language)}${unit ? ` ${unit}` : ''}`,
      textStyle: { fontFamily: 'Tahoma, Arial, sans-serif', fontSize: 14 },
    },
    legend: forecast || bridgedByYear.size ? {
      bottom: 0,
      data: [label, ...(bridgedByYear.size ? [simulatedLabel] : []), ...(forecast ? [forecast.label] : [])],
      textStyle: { color: colors.muted, fontFamily: 'inherit', fontSize: 12 },
      itemWidth: 16,
      itemHeight: 10,
    } : undefined,
    xAxis: {
      type: 'category',
      data: years.map(String),
      boundaryGap: true,
      axisLabel: { color: colors.muted, fontFamily: 'Tahoma, Arial, sans-serif', fontSize: 13, margin: 14, interval: Math.max(0, Math.ceil(years.length / 7) - 1), hideOverlap: true },
      axisLine: { lineStyle: { color: colors.grid } },
      axisTick: { show: false },
    },
    yAxis: {
      type: 'value',
      name: unit,
      nameLocation: 'middle',
      nameGap: 32,
      scale: true,
      splitNumber: 4,
      nameTextStyle: { color: colors.muted, fontFamily: 'Tahoma, Arial, sans-serif', fontSize: 12 },
      axisLabel: { color: colors.muted, fontFamily: 'Tahoma, Arial, sans-serif', fontSize: 13, margin: 12, formatter: (value) => formatNumber(Number(value), language) },
      splitLine: { lineStyle: { color: colors.grid, type: 'dashed' } },
    },
    series,
  }
  const accessibleSummary = years.map((year) => {
    const value = valueByYear.get(year)
    if (forecast && forecastByYear.get(year) !== null && forecastByYear.has(year)) return `${year}: ${forecast.label} ${formatNumber(forecastByYear.get(year), language)} ${unit}`
    if (forecast?.forecastYear === year) return `${year}: ${forecast.label} ${forecast.value}`
    return `${year}: ${value === null || value === undefined ? unavailableLabel : value}`
  }).join('; ')
  return (
    <div className="chart-frame" role="img" aria-label={`${label}${unit ? ` (${unit})` : ''}. ${accessibleSummary}`}>
      <ReactEChartsCore echarts={echarts} option={option} notMerge lazyUpdate style={{ height: 310, width: '100%' }} />
    </div>
  )
}
