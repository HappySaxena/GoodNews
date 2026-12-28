import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, ArrowUpRight, Link2 } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { api, type Article } from '../api'
import { ArticleCard, SkeletonCards } from '../components/ArticleCard'
import { useApp } from '../App'

type Detail = Article & { related_articles: Article[] }
export function ArticlePage() {
  const { session } = useApp()
  const { articleId } = useParams()
  const [article, setArticle] = useState<Detail | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    if (!articleId) return
    let active = true
    setLoading(true); setError('')
    void api.detail(articleId).then(result => { if (active) setArticle(result) })
      .catch(cause => { if (active) setError(cause instanceof Error ? cause.message : 'Article unavailable') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [articleId, retry])
  return <main className="container article-page"><Link to="/" className="back-link"><ArrowLeft size={17}/> Back to GoodNews</Link>
    {error ? <div className="state-page"><h1>We couldn't find that story.</h1><p>{error}</p><button className="button primary" onClick={() => setRetry(value => value + 1)}>Retry <ArrowRight size={16}/></button></div> : loading ? <div className="detail-loading"><div className="skeleton skeleton-line short"/><div className="skeleton skeleton-title"/><div className="skeleton skeleton-title"/><SkeletonCards count={2}/></div> : article && <><div className="article-detail-header"><div className="section-kicker">{article.category} <span className="eyebrow-slash">/</span> {article.subcategory}</div><h1>{article.title || 'Untitled article'}</h1><div className="detail-subline">{session.historical_research_data ? 'GOODNEWS RESEARCH ARCHIVE' : 'SYNTHETIC DEMONSTRATION'} <span>·</span> {article.article_id}</div></div><div className="article-detail-layout"><div className="article-detail-main"><div className="detail-visual"><span>G<span>.</span></span><p>{session.historical_research_data ? <>HISTORICAL NEWS<br/>RESEARCH ARCHIVE</> : <>FICTIONAL NEWS<br/>SYNTHETIC DEMO</>}</p></div><div className="detail-copy"><div className="section-kicker">ARTICLE SUMMARY</div>{article.abstract ? <p>{article.abstract}</p> : <p className="muted">No abstract is available for this article in the research catalogue.</p>}<div className="source-box"><div><Link2 size={21}/><div><strong>Original source</strong><span>{article.url ? 'Read the full article on the source website.' : 'No original link is available in the archive.'}</span></div></div>{article.url ? <a className="button primary" href={article.url} target="_blank" rel="noopener noreferrer">Open original <ArrowUpRight size={17}/></a> : <span className="button outline disabled">Link unavailable</span>}</div><p className="archive-note">{session.historical_research_data ? 'GoodNews displays only metadata provided in the historical research dataset. Full article content is not stored here.' : 'This fictional article was written for the synthetic demonstration. No MIND content or model artifacts are used.'}</p></div></div><aside className="detail-aside"><div className="section-kicker">A CLOSER LOOK</div><h2>Explore more from<br/>the archive.</h2><p>{session.historical_research_data ? 'Related stories use frozen article text similarity. Similarity does not imply endorsement or a verified topic connection.' : 'Related fictional stories share a category. No learned similarity model is used.'}</p><Link className="text-link" to={`/discover?category=${encodeURIComponent(article.category)}`}>More in {article.category} <ArrowRight size={16}/></Link></aside></div>{article.related_articles.length > 0 && <section className="related-section"><div className="section-heading compact-heading"><div><div className="section-kicker">KEEP READING</div><h2>Related perspectives.</h2></div></div><div className="article-grid">{article.related_articles.slice(0, 3).map(item => <ArticleCard article={item} key={item.article_id}/>)}</div></section>}</>}
  </main>
}
