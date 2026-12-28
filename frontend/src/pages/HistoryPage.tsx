import { useEffect, useState } from 'react'
import { ArrowRight, RotateCcw } from 'lucide-react'
import { Link } from 'react-router-dom'
import { api, type Article } from '../api'
import { useApp } from '../App'
import { ArticleCard, SkeletonCards } from '../components/ArticleCard'

export function HistoryPage() {
  const { refreshHistory, refreshFeed, setSession, toast } = useApp()
  const [articles, setArticles] = useState<Article[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [resetting, setResetting] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    let active = true
    setLoading(true); setError('')
    void api.history().then(result => { if (active) setArticles(result.articles) })
      .catch(cause => { if (active) setError(cause instanceof Error ? cause.message : 'History unavailable') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [retry])
  async function reset() {
    setResetting(true)
    try {
      await api.reset()
      const current = await api.session()
      setSession(current); setArticles([]); setConfirm(false)
      await refreshHistory(); refreshFeed(); toast('Your saved clicks and interests were cleared.')
    } catch (cause) { toast(cause instanceof Error ? cause.message : 'Reset failed') }
    finally { setResetting(false) }
  }
  return <main className="container history-page"><div className="page-intro"><div className="section-kicker">YOUR READING TRAIL</div><h1>Stories you've<br/><em>explored.</em></h1><p>Only confirmed clicks from your anonymous GoodNews session appear here. They help shape future recommendations.</p></div><div className="history-toolbar"><span>{articles.length} saved {articles.length === 1 ? 'story' : 'stories'}</span><button className="button outline danger" disabled={loading || resetting} onClick={() => setConfirm(true)}><RotateCcw size={16}/> Reset preferences</button></div>
    {error ? <div className="inline-state"><h3>History is unavailable.</h3><p>{error}</p><button className="button primary" onClick={() => setRetry(value => value + 1)}>Retry</button></div> : loading ? <SkeletonCards count={3}/> : articles.length ? <div className="article-grid">{articles.map(article => <ArticleCard article={article} key={article.article_id}/>)}</div> : <div className="inline-state history-empty"><div className="empty-symbol">↗</div><h3>A fresh page.</h3><p>Open a story from your For You feed to begin your reading history.</p><Link className="button primary" to="/">Explore your feed <ArrowRight size={16}/></Link></div>}
    {confirm && <div className="modal-backdrop"><div className="confirm-modal" role="dialog" aria-modal="true" aria-labelledby="reset-title"><div className="section-kicker">START FRESH</div><h2 id="reset-title">Reset your preferences?</h2><p>This clears your saved clicks, interests and recorded impressions from this anonymous session. Your next feed starts fresh.</p><div className="confirm-actions"><button className="button outline" onClick={() => setConfirm(false)}>Keep my history</button><button className="button primary" disabled={resetting} onClick={() => void reset()}>{resetting ? 'Resetting…' : 'Reset preferences'}</button></div></div></div>}
  </main>
}
