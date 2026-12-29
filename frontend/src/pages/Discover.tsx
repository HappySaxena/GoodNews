import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, Search, SlidersHorizontal, X } from 'lucide-react'
import { useSearchParams } from 'react-router-dom'
import { api, type ArticleList } from '../api'
import { useApp } from '../App'
import { ArticleCard, SkeletonCards } from '../components/ArticleCard'

export function Discover() {
  const { categories, session } = useApp()
  const [params, setParams] = useSearchParams()
  const query = params.get('q') || ''
  const category = params.get('category') || ''
  const page = Math.max(1, Number(params.get('page') || '1') || 1)
  const [draft, setDraft] = useState(query)
  const [data, setData] = useState<ArticleList | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)

  useEffect(() => { setDraft(query) }, [query])
  useEffect(() => {
    let active = true
    setLoading(true); setError('')
    void api.articles({ q: query, category, page, page_size: 12 }).then(result => { if (active) setData(result) })
      .catch(cause => { if (active) setError(cause instanceof Error ? cause.message : 'Search unavailable') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [query, category, page, retry])
  function update(next: { q?: string; category?: string; page?: number }) {
    const values = { q: next.q ?? query, category: next.category ?? category, page: String(next.page ?? 1) }
    setParams(Object.fromEntries(Object.entries(values).filter(([, value]) => value && value !== '1')))
  }

  return <main className="container discover-page"><div className="page-intro"><div className="section-kicker"><Search size={14}/> {session.historical_research_data ? 'THE ARCHIVE' : 'SYNTHETIC DEMO'}</div><h1>Every story starts<br/><em>somewhere.</em></h1><p>{session.historical_research_data ? 'Search historical research news by title or explore a topic that interests you.' : 'Search fictional demonstration articles by title or explore a topic that interests you.'}</p></div>
    <div className="discovery-toolbar"><form className="discovery-search" onSubmit={event => { event.preventDefault(); update({ q: draft }) }}><Search size={20}/><input aria-label="Search titles" placeholder="Search article titles…" value={draft} onChange={event => setDraft(event.target.value)}/>{draft && <button type="button" aria-label="Clear search" onClick={() => { setDraft(''); update({ q: '' }) }}><X size={17}/></button>}<button type="submit" className="button primary">Search</button></form><div className="filter-caption"><SlidersHorizontal size={16}/> Browse by category</div><div className="filter-scroll"><button className={`filter-chip ${!category ? 'active' : ''}`} onClick={() => update({ category: '' })}>All stories</button>{categories.map(item => <button key={item} className={`filter-chip ${item === category ? 'active' : ''}`} onClick={() => update({ category: item })}>{item}</button>)}</div></div>
    <div className="results-heading"><div><div className="section-kicker">DISCOVERY / {category || 'ALL TOPICS'}</div><h2>{query ? `Results for “${query}”` : category || 'Explore the archive'}</h2></div><span>{data && !loading ? data.total.toLocaleString() : '—'} stories</span></div>
    {error ? <div className="inline-state"><h3>Search is unavailable.</h3><p>{error}</p><button className="button primary" onClick={() => setRetry(value => value + 1)}>Try again</button></div> : loading ? <SkeletonCards/> : data?.articles.length ? <><div className="article-grid discovery-grid">{data.articles.map(article => <ArticleCard key={article.article_id} article={article} impressionId={data.impression_id ?? undefined}/>)}</div><div className="pagination"><button className="button outline" disabled={page <= 1} onClick={() => update({ page: page - 1 })}><ArrowLeft size={16}/> Previous</button><span>Page {page} of {Math.max(1, Math.ceil(data.total / 12))}</span><button className="button outline" disabled={page * 12 >= data.total} onClick={() => update({ page: page + 1 })}>Next <ArrowRight size={16}/></button></div></> : <div className="inline-state"><h3>No stories found.</h3><p>Try a broader title search or a different category.</p><button className="button outline" onClick={() => { setDraft(''); setParams({}) }}>Clear filters</button></div>}
  </main>
}
