"""Local, test-eligible historical news metadata and frozen-vector discovery."""
from __future__ import annotations

import pyarrow.parquet as pq


class ArticleCatalogue:
    def __init__(self, news_path, eligible, article_store):
        rows = pq.read_table(news_path, columns=["news_id", "title", "abstract", "category", "subcategory", "url"]).to_pylist()
        self.articles = {}
        for row in rows:
            nid = row["news_id"]
            if nid not in eligible:
                continue
            self.articles[nid] = {"article_id": nid, "title": row["title"] or "",
                                  "abstract": row["abstract"] or None,
                                  "category": row["category"] or "[unknown]",
                                  "subcategory": row["subcategory"] or "[unknown]",
                                  "url": row["url"] or None}
        if set(self.articles) != set(eligible):
            raise ValueError("historical research catalogue differs from frozen eligibility")
        self.categories = sorted({row["category"] for row in self.articles.values()}, key=str.casefold)
        self._ordered = sorted(self.articles, key=lambda nid: (self.articles[nid]["title"].casefold(), nid))
        self.store = article_store

    def get(self, article_id):
        return self.articles.get(article_id)

    def search(self, *, query=None, category=None, page=1, page_size=20):
        needle = query.strip().casefold() if query else None
        cat = category.strip().casefold() if category else None
        matches = [self.articles[nid] for nid in self._ordered
                   if (needle is None or needle in self.articles[nid]["title"].casefold())
                   and (cat is None or self.articles[nid]["category"].casefold() == cat)]
        start = (page-1)*page_size
        return matches[start:start+page_size], len(matches)

    def related(self, article_id, limit=5):
        if article_id not in self.articles:
            return []
        index = self.store.index.get(article_id)
        if index is None or self.store.text[index].nnz == 0:
            return []
        scores = (self.store.text @ self.store.text[index].T).toarray().ravel()
        ids = [nid for nid in self.articles if nid != article_id]
        ids.sort(key=lambda nid: (-float(scores[self.store.index[nid]]), nid))
        return [self.articles[nid] for nid in ids[:limit] if scores[self.store.index[nid]] > 0]
