import { useCallback, useEffect, useState } from 'react'
import {
  ChevronDown,
  ChevronRight,
  Globe2,
  Lightbulb,
  MapPinned,
  Menu,
  Moon,
  PanelRightClose,
  Sprout,
  Sun,
} from 'lucide-react'
import { Navigate, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { useAppPreferences } from './preferencesContext'
import { MetadataContext } from './metadataContext'
import { fetchMetadata } from './api'
import { useApiRequest } from './useApiRequest'
import { ForecastScreen, GovernorateScreen, RecommendationsScreen } from './screens'
import { copy, type Language } from './translations'
import './App.css'

const navigation = [
  { to: '/forecasts', key: 'forecasts', icon: Sprout },
  { to: '/governorates', key: 'governorates', icon: MapPinned },
  { to: '/recommendations', key: 'recommendations', icon: Lightbulb },
] as const

const routeKeys: Record<string, keyof typeof copy.en.navigation> = {
  '/governorates': 'governorates',
  '/forecasts': 'forecasts',
  '/recommendations': 'recommendations',
}

function ApplicationShell() {
  const { language, setLanguage, theme, setTheme } = useAppPreferences()
  const [drawerOpen, setDrawerOpen] = useState(false)
  const t = copy[language]
  const location = useLocation()
  const pageKey = routeKeys[location.pathname] ?? 'forecasts'
  const isRtl = language === 'ar'
  const metadataLoader = useCallback((signal: AbortSignal) => fetchMetadata(signal), [])
  const metadataState = useApiRequest('dataset-metadata', metadataLoader)

  useEffect(() => {
    if (!drawerOpen) return
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setDrawerOpen(false)
    }
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [drawerOpen])

  return (
    <div className={`app-shell${isRtl ? ' is-rtl' : ''}`}>
      {drawerOpen && (
        <button
          className="drawer-scrim"
          type="button"
          aria-label={t.shared.closeNavigation}
          onClick={() => setDrawerOpen(false)}
        />
      )}
      <aside className={`sidebar${drawerOpen ? ' is-open' : ''}`} aria-label={t.shared.primaryNavigation}>
        <NavLink className="brand-lockup" to="/forecasts" aria-label={t.product.name}>
          <span className="brand-mark"><Sprout size={21} strokeWidth={2} /></span>
          <span className="brand-text">
            <strong>{t.product.name}</strong>
            <small>{t.product.edition}</small>
          </span>
          <span className="brand-mobile-close" aria-hidden="true"><PanelRightClose size={17} /></span>
        </NavLink>

        <div className="sidebar-label">{t.shared.workspace}</div>
        <nav className="primary-nav" aria-label={t.shared.primaryNavigation}>
          {navigation.map(({ to, key, icon: Icon }) => (
            <NavLink
              className={({ isActive }) => `nav-link${isActive ? ' is-active' : ''}`}
              key={to}
              to={to}
              onClick={() => setDrawerOpen(false)}
            >
              <Icon size={18} strokeWidth={1.8} aria-hidden="true" />
              <span>{t.navigation[key]}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-spacer" />
        <div className="sidebar-footer">
          <span className="footer-status"><span className="status-dot" />{t.shared.readOnlyMode}</span>
          <span className="footer-version">v1.0</span>
        </div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-leading">
            <button
              className="icon-button mobile-menu-button"
              type="button"
              aria-label={t.shared.openNavigation}
              aria-expanded={drawerOpen}
              onClick={() => setDrawerOpen(true)}
            >
              <Menu size={20} />
            </button>
            <div className="breadcrumbs">
              <span>{t.product.shortName}</span>
              <ChevronRight className="breadcrumb-chevron" size={14} aria-hidden="true" />
              <strong>{t.navigation[pageKey]}</strong>
            </div>
          </div>
          <div className="topbar-actions">
            <label className="language-control">
              <Globe2 size={16} aria-hidden="true" />
              <span className="visually-hidden">{t.settings.languageTitle}</span>
              <select
                aria-label={t.settings.languageTitle}
                value={language}
                onChange={(event) => setLanguage(event.target.value as Language)}
              >
                <option value="en">EN</option>
                <option value="ar">ع</option>
              </select>
              <ChevronDown size={13} aria-hidden="true" />
            </label>
            <label className="theme-control">
              <span className="visually-hidden">{t.settings.themeTitle}</span>
              <select
                aria-label={t.settings.themeTitle}
                value={theme}
                onChange={(event) => setTheme(event.target.value as 'light' | 'dark' | 'system')}
              >
                <option value="light">{t.settings.light}</option>
                <option value="dark">{t.settings.dark}</option>
                <option value="system">{t.settings.system}</option>
              </select>
              {theme === 'dark' ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}
              <ChevronDown size={13} aria-hidden="true" />
            </label>
          </div>
        </header>

        <main className="main-content">
          <MetadataContext.Provider value={metadataState}>
            <Routes>
              <Route path="/forecasts" element={<ForecastScreen />} />
              <Route path="/governorates" element={<GovernorateScreen />} />
              <Route path="/recommendations" element={<RecommendationsScreen />} />
              <Route path="*" element={<Navigate to="/forecasts" replace />} />
            </Routes>
          </MetadataContext.Provider>
        </main>
      </div>
    </div>
  )
}

export default function App() {
  return <ApplicationShell />
}
