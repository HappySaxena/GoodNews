import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import App from '../App'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.history.pushState({}, '', '/')
})

function mockArticleApp(article: {
  article_id: string
  title: string
  abstract: string | null
  category: string
  subcategory: string
  url: string | null
}, historical = true) {
  const now = new Date().toISOString()
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    if (url.endsWith('/api/session')) {
      return new Response(JSON.stringify({
        anonymous: true, created_at: '2026-01-01T00:00:00Z', expires_at: now,
        onboarding_categories: [], historical_research_data: historical,
      }), { status: 200 })
    }
    if (url.includes('/api/articles?')) {
      return new Response(JSON.stringify({
        impression_id: null, articles: [], page: 1, page_size: 1, total: 0, categories: ['News'],
      }), { status: 200 })
    }
    if (url.endsWith('/api/history')) {
      return new Response(JSON.stringify({ articles: [], count: 0, expires_at: now }), { status: 200 })
    }
    if (url.endsWith(`/api/articles/${article.article_id}`)) {
      return new Response(JSON.stringify({ ...article, impression_id: null, related_articles: [] }), { status: 200 })
    }
    return new Response('{}', { status: 404 })
  }))
  window.history.pushState({}, '', `/articles/${article.article_id}`)
  render(<App />)
}

describe('ArticlePage source link handling', () => {
  it('replaces expired MIND URLs with an encoded Google search link in a new tab', async () => {
    mockArticleApp({
      article_id: 'N123',
      title: 'U.S. & EU: Markets Rise 5%?',
      abstract: 'Historical summary.',
      category: 'finance',
      subcategory: 'markets',
      url: 'https://assets.msn.com/labs/mind/AAGH0ET.html',
    }, true)

    await screen.findByText('The historical dataset source URL has expired.')
    const link = screen.getByRole('link', { name: /Find original article/i })
    expect(link).toHaveAttribute('href', 'https://www.google.com/search?q=U.S.%20%26%20EU%3A%20Markets%20Rise%205%25%3F')
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    expect(screen.queryByRole('link', { name: /Open original/i })).toBeNull()
  })

  it('preserves verified direct publisher URLs', async () => {
    mockArticleApp({
      article_id: 'N456',
      title: 'Verified Direct Story',
      abstract: 'Summary.',
      category: 'news',
      subcategory: 'world',
      url: 'https://www.example.com/news/story-1',
    }, true)

    await screen.findByText('Read the full article on the source website.')
    const link = screen.getByRole('link', { name: /Open original/i })
    expect(link).toHaveAttribute('href', 'https://www.example.com/news/story-1')
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')
  })

  it('preserves unavailable link state for synthetic articles without a URL', async () => {
    mockArticleApp({
      article_id: 'N900001',
      title: 'Fictional Story',
      abstract: 'Synthetic summary.',
      category: 'Science',
      subcategory: 'Demonstration',
      url: null,
    }, false)

    await screen.findByText('No original link is available in the archive.')
    expect(screen.getByText('Link unavailable')).toBeInTheDocument()
  })
})
