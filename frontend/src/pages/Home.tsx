import { useEffect, useState } from 'react'
import { ArrowRight, ArrowUpRight, RefreshCw, Search, Sparkles } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import { api, type ArticleList, type Feed } from '../api'
import { useApp } from '../App'
import { ArticleCard, SkeletonCards, useArticleEvents } from '../components/ArticleCard'

export function Home() {
  const { session, categories, historyCount, setSession, toast, feedKey, refreshFeed } = useApp()
  const { openArticle } = useArticleEvents()
  const [feed, setFeed] = useState<Feed | null>(null)
  const [popular, setPopular] = useState<ArticleList | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const [selected, setSelected] = useState<string[]>([])
  const [onboarding, setOnboarding] = useState(false)
  const [saving, setSaving] = useState(false)
  const navigate = useNavigate()

  useEffect(() => {
    const skipKey = `goodnews-onboarding-skipped:${session.created_at}`
    setOnboarding(historyCount === 0 && session.onboarding_categories.length === 0 && localStorage.getItem(skipKey) !== 'yes')
  }, [session, historyCount])
  useEffect(() => {
    let active = true
    setLoading(true); setError('')
    void Promise.all([api.feed(), api.popular()]).then(([nextFeed, nextPopular]) => {
      if (active) { setFeed(nextFeed); setPopular(nextPopular) }
    }).catch((cause) => { if (active) setError(cause instanceof Error ? cause.message : 'Feed unavailable') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [feedKey])

  async function saveInterests() {
    setSaving(true)
    try {
      const next = await api.createSession(selected)
      setSession(next); setOnboarding(false); refreshFeed()
      toast(selected.length ? 'Your interests are ready. Your feed has been refreshed.' : 'Your feed is ready.')
    } catch (cause) { toast(cause instanceof Error ? cause.message : 'Unable to save interests') }
    finally { setSaving(false) }
  }

  return <main>
    <section className="hero container">
      <div className="hero-copy"><div className="section-kicker"><span className="pulse-dot"/> A DIFFERENT KIND OF DISCOVERY</div><h1>Stories worth<br/><em>your attention.</em></h1><p>Discover what matters to you. A thoughtfully ranked reading list shaped by your interests and the stories you explore.</p><div className="hero-buttons"><a href="#for-you" className="button primary">Explore your feed <ArrowRight size={18}/></a><Link to="/insights" className="button quiet">How it works <ArrowUpRight size={18}/></Link></div><div className="hero-meta"><span>✳</span> {session.historical_research_data ? 'An open research experience' : 'A fictional demonstration'} <span className="mid-dot">·</span> No account needed</div></div>
      <div className="hero-art" aria-hidden="true"><div className="hero-art-inner"><span className="hero-art-top">THE EDITION <span>01 / GOODNEWS</span></span><div className="hero-orbit orbit-one"/><div className="hero-orbit orbit-two"/><div className="hero-sun"/><span className="hero-art-title">A world of<br/><i>perspectives.</i></span><span className="hero-art-bottom">{session.historical_research_data ? 'RESEARCH ARCHIVE' : 'SYNTHETIC DEMO'} <span>{session.historical_research_data ? 'EST. 2019' : 'FICTIONAL'}</span></span></div><div className="hero-art-label">CURATED FOR CURIOUS MINDS <span>↗</span></div></div>
    </section>

    <section className="search-band"><div className="container search-band-inner"><div><div className="section-kicker">GO FURTHER</div><h2>Find your next perspective.</h2></div><form onSubmit={event => { event.preventDefault(); navigate(`/discover?q=${encodeURIComponent(search)}`) }} className="hero-search"><Search size={21}/><input value={search} onChange={event => setSearch(event.target.value)} placeholder={session.historical_research_data ? 'Search the historical archive' : 'Search fictional articles'} aria-label="Search articles"/><button type="submit" aria-label="Submit search"><ArrowRight size={20}/></button></form></div></section>

    <section className="container category-section"><div className="section-heading compact-heading"><div><div className="section-kicker">EXPLORE BY INTEREST</div><h2>Follow your curiosity.</h2></div><Link to="/discover" className="text-link">All topics <ArrowRight size={16}/></Link></div><div className="category-row">{categories.slice(0, 8).map(category => <Link key={category} to={`/discover?category=${encodeURIComponent(category)}`} className="category-pill">{category}<ArrowUpRight size={15}/></Link>)}</div></section>

    <section className="container feed-section" id="for-you"><div className="section-heading"><div><div className="section-kicker"><Sparkles size={14}/> YOUR DAILY EDITION</div><h2>For you<span className="red-period">.</span></h2><p>{historyCount ? 'A reading list shaped by your saved clicks.' : session.onboarding_categories.length ? `Exploring ${session.onboarding_categories.join(', ')} and beyond.` : 'A fresh starting point. Explore a story to shape what comes next.'}</p></div><button className="button outline" onClick={refreshFeed} disabled={loading}><RefreshCw size={16} className={loading ? 'spin' : ''}/> Refresh stories</button></div>
      {error ? <div className="inline-state"><h3>We couldn't refresh your edition.</h3><p>{error}</p><button className="button primary" onClick={refreshFeed}>Try again <ArrowRight size={16}/></button></div> : loading ? <SkeletonCards/> : feed?.articles.length ? <><div className="feed-meta"><span><span className="live-dot"/> Personalized selection · {feed.articles.length} stories</span><span>{feed.historical_research_data ? 'Historical archive · Model' : 'Synthetic demo · Rules'} {feed.model_version}</span></div><div className="article-grid">{feed.articles.map((article, index) => <ArticleCard key={`${feed.impression_id}:${article.article_id}`} article={article} impressionId={feed.impression_id} featured={index === 0}/>)}</div></> : <div className="inline-state"><h3>No stories are available.</h3><p>Try refreshing your recommendations.</p><button className="button primary" onClick={refreshFeed}>Refresh feed</button></div>}
    </section>

    <section className="container popular-section"><div className="section-heading compact-heading"><div><div className="section-kicker">{session.historical_research_data ? 'FROM THE ARCHIVE' : 'SYNTHETIC SELECTION'}</div><h2>{session.historical_research_data ? 'Popular in the research catalogue.' : 'Explore fictional stories.'}</h2><p>{session.historical_research_data ? 'Based on training-period smoothed click-through counts.' : 'A deterministic sample from the fictional catalogue; no popularity model.'}</p></div><Link className="text-link" to="/discover">Browse more <ArrowRight size={16}/></Link></div><div className="popular-list">{(popular?.articles ?? []).map((article, index) => <Link to={`/articles/${article.article_id}`} className="popular-row" key={article.article_id} onClick={event => void openArticle(event, article.article_id, popular?.impression_id ?? undefined)}><span className="popular-number">{String(index + 1).padStart(2, '0')}</span><span><span className="popular-category">{article.category} / {article.subcategory}</span><strong>{article.title}</strong></span><ArrowUpRight size={20}/></Link>)}</div></section>

    {onboarding && <div className="modal-backdrop" role="presentation"><div className="onboarding-modal" role="dialog" aria-modal="true" aria-labelledby="onboarding-title"><button className="modal-close icon-button" aria-label="Skip onboarding" onClick={() => { localStorage.setItem(`goodnews-onboarding-skipped:${session.created_at}`, 'yes'); setOnboarding(false) }}><span>Skip</span> ×</button><div className="section-kicker"><Sparkles size={14}/> MAKE IT YOURS</div><h2 id="onboarding-title">What catches<br/><em>your eye?</em></h2><p>Pick a few interests to shape your first edition. Your choices stay in this anonymous browser session.</p><div className="interest-grid">{categories.slice(0, 16).map(category => <button key={category} type="button" className={`interest-chip ${selected.includes(category) ? 'selected' : ''}`} aria-pressed={selected.includes(category)} onClick={() => setSelected(current => current.includes(category) ? current.filter(item => item !== category) : current.length < 5 ? [...current, category] : current)}>{category}<span>{selected.includes(category) ? '✓' : '+'}</span></button>)}</div><div className="modal-bottom"><span>Choose up to five. You can reset later.</span><button className="button primary" onClick={() => void saveInterests()} disabled={saving}>{saving ? 'Saving…' : 'Create my edition'} <ArrowRight size={17}/></button></div></div></div>}
  </main>
}
