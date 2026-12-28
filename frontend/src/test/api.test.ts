import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError, analyticsSchema, feedSchema } from '../api'

afterEach(() => vi.unstubAllGlobals())

describe('API contract validation', () => {
  it('rejects a feed whose model version or historical-data marker is missing', () => {
    const parsed = feedSchema.safeParse({ impression_id: crypto.randomUUID(), articles: [], candidate_count: 500, index_version: 'index', expires_at: new Date().toISOString() })
    expect(parsed.success).toBe(false)
  })

  it('keeps full-test, sampled-test, validation and live analytics separate', () => {
    const parsed = analyticsSchema.safeParse({
      offline_full_test_logged: { ranking: [], reranking: [], dataset: {} },
      offline_sampled_test_2048: { retrieval: [], ablations: [], latency: {} },
      validation_comparisons: { retrieval: [], ranking: [], reranking: [], mmr_tradeoffs: [] },
      faiss_validation: { latency: [], ann_overlap: [], index_memory: {} },
      live_interactions: { confirmed_clicks: 0 }, local_api_benchmark: null, catalogue: 'historical', versions: {},
    })
    expect(parsed.success).toBe(true)
  })

  it('sends an attributed event with browser cookies and a unique event id', async () => {
    const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ status: 'recorded', event_type: 'click', history_length: 1, expires_at: new Date().toISOString() }) })
    vi.stubGlobal('fetch', fetcher)
    const impression = crypto.randomUUID()
    await api.event(impression, 'N42', 'click')
    const [url, init] = fetcher.mock.calls[0]
    const body = JSON.parse(init.body)
    expect(url).toContain('/api/events')
    expect(init.credentials).toBe('include')
    expect(body).toMatchObject({ impression_id: impression, article_id: 'N42', event_type: 'click' })
    expect(body.event_id).toMatch(/^[0-9a-f-]{36}$/)
  })

  it('reports malformed API payloads rather than rendering them', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ articles: 'invalid' }) }))
    await expect(api.feed()).rejects.toBeInstanceOf(ApiError)
  })
})
