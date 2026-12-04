import { useEffect, useMemo, useState, useSyncExternalStore } from 'react'
import type { ReactNode } from 'react'
import {
  PreferenceContext,
  type Preferences,
  type ThemePreference,
  subscribeToColorScheme,
  getSystemDarkPreference,
} from './preferencesContext'

const STORAGE_KEY = 'agri-intelligence-preferences'
const fallback: Preferences = { version: 1, language: 'en', theme: 'system' }

function isPreferences(value: unknown): value is Preferences {
  return typeof value === 'object'
    && value !== null
    && 'version' in value && value.version === 1
    && 'language' in value && (value.language === 'en' || value.language === 'ar')
    && 'theme' in value
    && (value.theme === 'light' || value.theme === 'dark' || value.theme === 'system')
}

function readPreferences(): Preferences {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null')
    if (isPreferences(saved)) return saved
  } catch {
    return fallback
  }
  return fallback
}

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [preferences, setPreferences] = useState<Preferences>(readPreferences)
  const systemDark = useSyncExternalStore(
    subscribeToColorScheme,
    getSystemDarkPreference,
    () => false,
  )
  const resolvedTheme = preferences.theme === 'system'
    ? (systemDark ? 'dark' : 'light')
    : preferences.theme

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(preferences))
    } catch {
      // Preferences remain available for the current page when storage is disabled.
    }
    document.documentElement.lang = preferences.language
    document.documentElement.dir = preferences.language === 'ar' ? 'rtl' : 'ltr'

    document.documentElement.dataset.theme = resolvedTheme
    document.documentElement.dataset.themePreference = preferences.theme
    document.documentElement.style.colorScheme = resolvedTheme
  }, [preferences, resolvedTheme])

  const value = useMemo(() => ({
    ...preferences,
    resolvedTheme,
    setLanguage: (language: 'en' | 'ar') => setPreferences((current) => ({ ...current, language })),
    setTheme: (theme: ThemePreference) => setPreferences((current) => ({ ...current, theme })),
  }), [preferences, resolvedTheme])

  return <PreferenceContext.Provider value={value}>{children}</PreferenceContext.Provider>
}
