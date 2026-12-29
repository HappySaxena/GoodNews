import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import App from '../App'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.history.pushState({}, '', '/')
})

const makeArticle = (id: string, title: string, category = 'News') => ({
  article_id: id, title, abstract: `Summary for ${title}`, category, subcategory: 'Top', url: null,
})

describe('Multi-surface confirmed click tracking', () => {
  it('records 5 distinct article clicks across feed, related, popular, and discover and shows all 5 in history', async () => {
    const now = new Date().toISOString()
    const impFeed = '11111111-1111-4111-8111-111111111111'
    const impPop = '22222222-2222-4222-8222-222222222222'
    const impRel = '33333333-3333-4333-8333-333333333333'
    const impDisc = '44444444-4444-4444-8444-444444444444'
    const catalogue: Record<string, ReturnType<typeof makeArticle>> = {
      N1: makeArticle('N1', 'Feed Story One', 'News'),
      N2: makeArticle('N2', 'Related Story Two', 'News'),
      N3: makeArticle('N3', 'Popular Story Three', 'Sports'),
      N4: makeArticle('N4', 'Discover Story Four', 'Finance'),
      N5: makeArticle('N5', 'Discover Story Five', 'Finance'),
    }
    const clicked: string[] = []
    const sentEvents: Array<{ impression_id: string; article_id: string; event_type: string }> = []

    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/session')) {
        return new Response(JSON.stringify({ anonymous: true, created_at: '2026-01-01T00:00:00Z', expires_at: now, onboarding_categories: ['News'], historical_research_data: true }), { status: 200 })
      }
      if (url.includes('/api/articles?')) {
        const isBoot = url.includes('track_impression=false')
        const items = url.includes('category=Finance') ? [catalogue.N5] : [catalogue.N4, catalogue.N5]
        return new Response(JSON.stringify({ impression_id: isBoot ? null : impDisc, articles: items, page: 1, page_size: 12, total: items.length, categories: ['News', 'Sports', 'Finance'] }), { status: 200 })
      }
      if (url.includes('/api/popular')) {
        return new Response(JSON.stringify({ impression_id: impPop, articles: [catalogue.N3], page: 1, page_size: 6, total: 1, categories: ['News', 'Sports', 'Finance'] }), { status: 200 })
      }
      if (url.includes('/api/feed')) {
        const feedItems = Object.values(catalogue).filter(a => !clicked.includes(a.article_id)).map((a, i) => ({
          ...a, position: i + 1, selected_by: 'popularity', retrieval_sources: ['popularity'], explanation: 'Ranked from history.',
        }))
        return new Response(JSON.stringify({ impression_id: impFeed, articles: feedItems, candidate_count: 500, model_version: 'm1', index_version: 'i1', historical_research_data: true, expires_at: now }), { status: 200 })
      }
      if (url.includes('/api/articles/')) {
        const id = url.split('/').pop()!
        const art = catalogue[id] ?? catalogue.N1
        return new Response(JSON.stringify({ ...art, impression_id: impRel, related_articles: [catalogue.N2] }), { status: 200 })
      }
      if (url.endsWith('/api/events')) {
        const body = JSON.parse(String(init?.body)) as { impression_id: string; article_id: string; event_type: string }
        sentEvents.push(body)
        if (body.event_type === 'click' && !clicked.includes(body.article_id)) clicked.push(body.article_id)
        return new Response(JSON.stringify({ status: 'recorded', event_type: body.event_type, history_length: clicked.length, expires_at: now }), { status: 200 })
      }
      if (url.endsWith('/api/history')) {
        const articles = clicked.map(id => catalogue[id])
        return new Response(JSON.stringify({ articles, count: articles.length, expires_at: now }), { status: 200 })
      }
      return new Response('{}', { status: 404 })
    })
    vi.stubGlobal('fetch', fetcher)

    render(<App />)
    await screen.findByText('Feed Story One')

    // 1. Click For You card and wait for ArticlePage to load
    fireEvent.click(await screen.findByRole('link', { name: 'Feed Story One' }))
    await screen.findByText('Summary for Feed Story One')

    // 2. Click Related perspectives card on ArticlePage
    fireEvent.click(await screen.findByRole('link', { name: 'Related Story Two' }))
    await screen.findByText('Summary for Related Story Two')

    // 3. Return home and click Popular story
    fireEvent.click(screen.getByRole('link', { name: /For You/i }))
    await waitFor(() => expect(document.querySelector('.popular-row')).toBeTruthy())
    fireEvent.click(document.querySelector('.popular-row')!)
    await screen.findByText('Summary for Popular Story Three')

    // 4 & 5. Go to Discover, click one article, filter by category, click fifth article
    fireEvent.click(screen.getByRole('link', { name: /Discover/i }))
    fireEvent.click(await screen.findByRole('link', { name: 'Discover Story Four' }))
    await screen.findByText('Summary for Discover Story Four')

    fireEvent.click(screen.getByRole('link', { name: /Discover/i }))
    fireEvent.click(await screen.findByRole('button', { name: 'Finance' }))
    await waitFor(() => expect(screen.queryByRole('link', { name: 'Discover Story Four' })).toBeNull())
    fireEvent.click(await screen.findByRole('link', { name: 'Discover Story Five' }))

    // Verify History page displays all 5 saved stories
    await waitFor(() => expect(sentEvents.filter(e => e.event_type === 'click').map(e => e.article_id)).toEqual(['N1', 'N2', 'N3', 'N4', 'N5']))
    fireEvent.click(screen.getByRole('link', { name: /History/i }))
    await screen.findByText('5 saved stories')
    for (const title of ['Feed Story One', 'Related Story Two', 'Popular Story Three', 'Discover Story Four', 'Discover Story Five']) {
      expect(screen.getByText(title)).toBeInTheDocument()
    }
  })
})
