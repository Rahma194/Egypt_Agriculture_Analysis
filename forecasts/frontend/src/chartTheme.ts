import { useAppPreferences } from './preferencesContext'

export function useChartTheme(): 'light' | 'dark' {
  return useAppPreferences().resolvedTheme
}
