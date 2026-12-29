import { z } from 'zod'

const article = z.object({
  article_id: z.string(), title: z.string(), abstract: z.string().nullable(),
  category: z.string(), subcategory: z.string(), url: z.string().nullable(),
})
export type Article = z.infer<typeof article>
export const feedArticle = article.extend({
  position: z.number().int(), selected_by: z.string(), retrieval_sources: z.array(z.string()), explanation: z.string(),
})
export type FeedArticle = z.infer<typeof feedArticle>
export const feedSchema = z.object({
  impression_id: z.string().uuid(), articles: z.array(feedArticle), candidate_count: z.number().int(),
  model_version: z.string(), index_version: z.string(), historical_research_data: z.boolean(), expires_at: z.string(),
})
export type Feed = z.infer<typeof feedSchema>
export const listSchema = z.object({ impression_id: z.string().uuid().nullable().optional(), articles: z.array(article), page: z.number().int(), page_size: z.number().int(), total: z.number().int(), categories: z.array(z.string()) })
export type ArticleList = z.infer<typeof listSchema>
export const detailSchema = article.extend({ impression_id: z.string().uuid().nullable().optional(), related_articles: z.array(article) })
export const sessionSchema = z.object({ anonymous: z.literal(true), created_at: z.string(), expires_at: z.string(), onboarding_categories: z.array(z.string()), historical_research_data: z.boolean() })
export type Session = z.infer<typeof sessionSchema>
export const historySchema = z.object({ articles: z.array(article), count: z.number().int(), expires_at: z.string() })
export const eventSchema = z.object({ status: z.enum(['recorded', 'duplicate']), event_type: z.enum(['exposure', 'click']), history_length: z.number().int(), expires_at: z.string() })

const metricRow = z.record(z.string(), z.union([z.string(), z.number(), z.null()]))
export const analyticsSchema = z.object({
  offline_full_test_logged: z.object({ ranking: z.array(metricRow), reranking: z.array(metricRow), dataset: z.record(z.string(), z.unknown()) }),
  offline_sampled_test_2048: z.object({ retrieval: z.array(metricRow), ablations: z.array(metricRow), latency: z.record(z.string(), z.unknown()) }),
  validation_comparisons: z.object({ retrieval: z.array(metricRow), ranking: z.array(metricRow), reranking: z.array(metricRow), mmr_tradeoffs: z.array(metricRow) }),
  faiss_validation: z.object({ latency: z.array(metricRow), ann_overlap: z.array(metricRow), index_memory: z.record(z.string(), z.unknown()) }),
  live_interactions: z.record(z.string(), z.number()),
  local_api_benchmark: z.record(z.string(), z.unknown()).nullable(), catalogue: z.string(), versions: z.record(z.string(), z.string()),
})
export type Analytics = z.infer<typeof analyticsSchema>

const apiBase = (import.meta.env.VITE_API_BASE_URL === undefined ? 'http://127.0.0.1:8000' : import.meta.env.VITE_API_BASE_URL).replace(/\/$/, '')

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message) }
}

async function request<T>(path: string, schema: z.ZodType<T>, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${apiBase}${path}`, {
      credentials: 'include', headers: { 'Content-Type': 'application/json' }, ...init,
    })
  } catch {
    throw new ApiError(0, 'The local GoodNews API is unavailable. Start the backend and retry.')
  }
  if (!response.ok) {
    let detail = `Request failed (${response.status})`
    try { const body = await response.json() as { detail?: string }; if (typeof body.detail === 'string') detail = body.detail } catch { /* retain status message */ }
    throw new ApiError(response.status, detail)
  }
  const json: unknown = await response.json()
  const parsed = schema.safeParse(json)
  if (!parsed.success) throw new ApiError(0, `The API returned an unexpected response for ${path}.`)
  return parsed.data
}

export const api = {
  session: () => request('/api/session', sessionSchema),
  createSession: (categories: string[]) => request('/api/sessions', sessionSchema, { method: 'POST', body: JSON.stringify({ categories }) }),
  feed: (limit: 10 | 20 = 20) => request(`/api/feed?limit=${limit}`, feedSchema),
  articles: (params: { q?: string; category?: string; page?: number; page_size?: number; track_impression?: boolean } = {}) => {
    const query = new URLSearchParams()
    Object.entries(params).forEach(([key, value]) => { if (value !== undefined && value !== '') query.set(key, String(value)) })
    return request(`/api/articles?${query}`, listSchema)
  },
  popular: () => request('/api/popular?limit=6', listSchema),
  detail: (id: string) => request(`/api/articles/${encodeURIComponent(id)}`, detailSchema),
  history: () => request('/api/history', historySchema),
  reset: () => request('/api/preferences/reset', z.object({ history_cleared: z.literal(true), expires_at: z.string() }), { method: 'POST' }),
  analytics: () => request('/api/analytics', analyticsSchema),
  event: (impression_id: string, article_id: string, event_type: 'exposure' | 'click', event_id = crypto.randomUUID()) =>
    request('/api/events', eventSchema, { method: 'POST', keepalive: true, body: JSON.stringify({ impression_id, article_id, event_type, event_id }) }),
}
