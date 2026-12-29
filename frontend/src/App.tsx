import { createContext, lazy, Suspense, useContext, useEffect, useMemo, useState } from 'react'
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation, useNavigate } from 'react-router-dom'
import { ArrowRight, BookOpen, ChartNoAxesCombined, Compass, Menu, Moon, Search, Sun, X } from 'lucide-react'
import { api, type Session } from './api'
import { Home } from './pages/Home'
import { Discover } from './pages/Discover'
import { ArticlePage } from './pages/ArticlePage'
import { HistoryPage } from './pages/HistoryPage'
const Insights = lazy(() => import('./pages/Insights').then(module => ({ default: module.Insights })))

type AppContextValue = {
  session: Session; categories: string[]; historyCount: number; refreshHistory: () => Promise<void>;
  setSession: (session: Session) => void; toast: (message: string) => void; feedKey: number; refreshFeed: () => void;
}
const AppContext = createContext<AppContextValue | null>(null)
export function useApp() { const value = useContext(AppContext); if (!value) throw new Error('App context missing'); return value }

function Shell() {
  const [session, setSession] = useState<Session | null>(null)
  const [categories, setCategories] = useState<string[]>([])
  const [historyCount, setHistoryCount] = useState(0)
  const [bootError, setBootError] = useState('')
  const [busy, setBusy] = useState(true)
  const [message, setMessage] = useState('')
  const [feedKey, setFeedKey] = useState(0)
  const [menuOpen, setMenuOpen] = useState(false)
  const [theme, setTheme] = useState(() => localStorage.getItem('goodnews-theme') || 'light')
  const location = useLocation()
  const navigate = useNavigate()

  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem('goodnews-theme', theme) }, [theme])
  useEffect(() => { setMenuOpen(false) }, [location.pathname])
  useEffect(() => { if (!message) return; const timer = setTimeout(() => setMessage(''), 5000); return () => clearTimeout(timer) }, [message])

  async function boot() {
    setBusy(true); setBootError('')
    try {
      // Establish the cookie before any other request; concurrent first requests would create separate sessions.
      const current = await api.session()
      const [catalogue, history] = await Promise.all([api.articles({ page_size: 1, track_impression: false }), api.history()])
      setSession(current); setCategories(catalogue.categories); setHistoryCount(history.count)
    } catch (error) { setBootError(error instanceof Error ? error.message : 'Unable to load GoodNews.') }
    finally { setBusy(false) }
  }
  useEffect(() => { void boot() }, [])

  const value = useMemo<AppContextValue | null>(() => session ? ({
    session, categories, historyCount,
    refreshHistory: async () => { const data = await api.history(); setHistoryCount(data.count) },
    setSession, toast: setMessage, feedKey, refreshFeed: () => setFeedKey(key => key + 1),
  }) : null, [session, categories, historyCount, feedKey])

  return <div className="app-shell">
    <div className="research-strip"><span className="tiny-spark">✳</span> {session?.historical_research_data === false ? 'Synthetic demonstration' : 'GoodNews research archive'} <span className="strip-separator">·</span> {session?.historical_research_data === false ? 'Fictional articles and rule-based recommendations' : 'Historical news, not live coverage'}</div>
    <header className="site-header">
      <div className="header-inner">
        <Link to="/" className="brand" aria-label="GoodNews home"><span className="brand-mark">G<span>.</span></span><span className="brand-word">GoodNews</span></Link>
        <nav className={`main-nav ${menuOpen ? 'open' : ''}`} aria-label="Primary">
          <NavLink to="/" end><BookOpen size={17}/> For You</NavLink>
          <NavLink to="/discover"><Compass size={17}/> Discover</NavLink>
          <NavLink to="/history"><BookOpen size={17}/> History{historyCount > 0 && <span className="nav-count">{historyCount}</span>}</NavLink>
          <NavLink to="/insights"><ChartNoAxesCombined size={17}/> Insights</NavLink>
        </nav>
        <div className="header-actions">
          <button className="icon-button search-action" aria-label="Search articles" onClick={() => navigate('/discover')}><Search size={20}/></button>
          <button className="icon-button" aria-label={theme === 'light' ? 'Switch to dark theme' : 'Switch to light theme'} onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}>{theme === 'light' ? <Moon size={19}/> : <Sun size={19}/>}</button>
          <button className="icon-button mobile-menu" aria-label={menuOpen ? 'Close menu' : 'Open menu'} onClick={() => setMenuOpen(!menuOpen)}>{menuOpen ? <X size={22}/> : <Menu size={22}/>}</button>
        </div>
      </div>
    </header>
    {busy ? <main className="container loading-page"><div className="loading-orb"/><p>Opening the archive…</p></main> : bootError ? <main className="container state-page"><h1>We couldn't open the archive.</h1><p>{bootError}</p><button className="button primary" onClick={() => void boot()}>Retry connection <ArrowRight size={16}/></button><p className="muted small">Start the local FastAPI service on port 8000, then try again.</p></main> : value && <AppContext.Provider value={value}>
      <Routes>
        <Route path="/" element={<Home/>}/>
        <Route path="/discover" element={<Discover/>}/>
        <Route path="/articles/:articleId" element={<ArticlePage/>}/>
        <Route path="/history" element={<HistoryPage/>}/>
        <Route path="/insights" element={<Suspense fallback={<main className="container loading-page"><div className="loading-orb"/><p>Preparing insights…</p></main>}><Insights/></Suspense>}/>
        <Route path="*" element={<main className="container state-page"><h1>Page not found.</h1><Link className="text-link" to="/">Return to the front page <ArrowRight size={16}/></Link></main>}/>
      </Routes>
    </AppContext.Provider>}
    <footer className="footer"><div className="container footer-inner"><div><span className="footer-brand">GoodNews<span>.</span></span><p>Discover what matters to you.</p></div><div className="footer-note">{session?.historical_research_data === false ? 'Synthetic demonstration with fictional articles and rules.' : 'A local research experience using historical MIND news data.'}<br/>Not live news. No account required.</div><Link to="/insights">Behind the recommendations <ArrowRight size={16}/></Link></div></footer>
    {message && <div className="toast" role="status">{message}<button onClick={() => setMessage('')} aria-label="Dismiss message"><X size={16}/></button></div>}
  </div>
}

export default function App() { return <BrowserRouter><Shell/></BrowserRouter> }
