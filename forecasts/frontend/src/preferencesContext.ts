import { createContext, useContext } from 'react'
import type { Language } from './translations'

export type ThemePreference = 'light' | 'dark' | 'system'
export type Preferences = { version: 1; language: Language; theme: ThemePreference }

export function subscribeToColorScheme(onChange: () => void): () => void {
  const media = window.matchMedia('(prefers-color-scheme: dark)')
  media.addEventListener('change', onChange)
  return () => media.removeEventListener('change', onChange)
}

export function getSystemDarkPreference(): boolean {
  return window.matchMedia('(prefers-color-scheme: dark)').matches
}

type PreferenceContextValue = Preferences & {
  resolvedTheme: 'light' | 'dark'
  setLanguage: (language: Language) => void
  setTheme: (theme: ThemePreference) => void
}

export const PreferenceContext = createContext<PreferenceContextValue | null>(null)

export function useAppPreferences(): PreferenceContextValue {
  const context = useContext(PreferenceContext)
  if (!context) throw new Error('useAppPreferences must be used inside PreferencesProvider.')
  return context
}
