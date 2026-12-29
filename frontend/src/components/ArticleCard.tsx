import { useCallback, useEffect, useRef } from 'react'
import { ArrowUpRight, Sparkles } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import { api, ApiError, type Article, type FeedArticle } from '../api'
import { useApp } from '../App'

const sent = new Set<string>()

export function useArticleEvents() {
  const navigate = useNavigate()
  const { refreshHistory, refreshFeed, setSession, toast } = useApp()

  const handleEventError = useCallback(async (error: unknown) => {
    if (error instanceof ApiError && (error.status === 401 || error.status === 403)) {
      try { setSession(await api.session()); refreshFeed() } catch { /* retry is available on the feed */ }
      toast('This feed belongs to an older anonymous session. Refresh recommendations and open a story again to save it.')
    } else toast('This interaction could not be saved. Refresh the feed to retry.')
  }, [refreshFeed, setSession, toast])

  const openArticle = useCallback(async (event: React.MouseEvent<HTMLAnchorElement>, articleId: string, impressionId?: string) => {
    if (!impressionId) return
    const modified = event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0
    if (!modified) event.preventDefault()
    const key = `${impressionId}:${articleId}:click`
    if (!sent.has(key)) {
      sent.add(key)
      try {
        await api.event(impressionId, articleId, 'click')
        await refreshHistory()
      } catch (error) {
        sent.delete(key)
        await handleEventError(error)
      }
    }
    if (!modified) navigate(`/articles/${articleId}`)
  }, [handleEventError, navigate, refreshHistory])

  return { handleEventError, openArticle }
}

export function ArticleCard({ article, impressionId, featured = false, compact = false }: {
  article: Article | FeedArticle; impressionId?: string; featured?: boolean; compact?: boolean
}) {
  const ref = useRef<HTMLElement>(null)
  const { session } = useApp()
  const { handleEventError, openArticle } = useArticleEvents()
  const feedArticle = 'position' in article ? article : null
  useEffect(() => {
    if (!impressionId || !ref.current || !('IntersectionObserver' in window)) return
    const key = `${impressionId}:${article.article_id}:exposure`
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting && entry.intersectionRatio >= 0.5) && !sent.has(key)) {
        sent.add(key)
        void api.event(impressionId, article.article_id, 'exposure').catch((error: unknown) => {
          sent.delete(key)
          void handleEventError(error)
        })
        observer.disconnect()
      }
    }, { threshold: [0.5] })
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [article.article_id, impressionId, handleEventError])

  function open(event: React.MouseEvent<HTMLAnchorElement>) {
    void openArticle(event, article.article_id, impressionId)
  }

  const hue = categoryHue(article.category)
  return <article ref={ref} className={`article-card ${featured ? 'featured' : ''} ${compact ? 'compact' : ''}`}>
    <Link to={`/articles/${article.article_id}`} className="article-art" style={{ '--art-hue': hue } as React.CSSProperties} onClick={open} aria-label={`Read ${article.title}`}>
      <span className="art-rule"/><span className="art-glyph">{article.category.slice(0, 1).toUpperCase()}</span><span className="art-corner">{session.historical_research_data ? 'GOODNEWS / ARCHIVE' : 'GOODNEWS / FICTIONAL'}</span>
    </Link>
    <div className="card-body">
      <div className="eyebrow"><span className="eyebrow-dot"/>{article.category}<span className="eyebrow-slash">/</span>{article.subcategory || 'Archive'}</div>
      <Link to={`/articles/${article.article_id}`} className="card-title-link" onClick={open}><h3>{article.title || 'Untitled article'}</h3></Link>
      {article.abstract && <p className="card-abstract">{article.abstract}</p>}
      {feedArticle && <p className="card-explanation"><Sparkles size={13}/>{feedArticle.explanation}</p>}
      <div className="card-bottom"><span>{session.historical_research_data ? 'Research archive' : 'Synthetic demo'} <span className="mid-dot">·</span> {article.article_id}</span><Link to={`/articles/${article.article_id}`} aria-label={`Open ${article.title}`} onClick={open}><ArrowUpRight size={19}/></Link></div>
    </div>
  </article>
}

function categoryHue(category: string) {
  const palette = ['#e7d8c6', '#c8d5cc', '#d4d8e7', '#e2cfca', '#d7d4ba', '#c6d6d7']
  let hash = 0
  for (const character of category) hash = (hash * 31 + character.charCodeAt(0)) >>> 0
  return palette[hash % palette.length]
}

export function SkeletonCards({ count = 6 }: { count?: number }) {
  return <div className="article-grid" aria-label="Loading articles">{Array.from({ length: count }, (_, index) => <div className="skeleton-card" key={index}><div className="skeleton skeleton-art"/><div className="skeleton skeleton-line short"/><div className="skeleton skeleton-line"/><div className="skeleton skeleton-line"/><div className="skeleton skeleton-line short"/></div>)}</div>
}
