"""Validated public API contracts; anonymous tokens remain cookie-only."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionCreate(StrictModel):
    categories: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("categories")
    @classmethod
    def clean_categories(cls, values):
        cleaned = [value.strip() for value in values]
        if any(not value or len(value) > 80 for value in cleaned) or len({v.casefold() for v in cleaned}) != len(cleaned):
            raise ValueError("categories must be distinct nonempty names of at most 80 characters")
        return cleaned


class SessionResponse(StrictModel):
    anonymous: Literal[True] = True
    created_at: datetime
    expires_at: datetime
    onboarding_categories: list[str]
    historical_research_data: bool = True


class Article(StrictModel):
    article_id: str
    title: str
    abstract: str | None
    category: str
    subcategory: str
    url: str | None


class FeedArticle(Article):
    position: int
    selected_by: str
    retrieval_sources: list[str]
    explanation: str


class FeedResponse(StrictModel):
    impression_id: UUID
    articles: list[FeedArticle]
    candidate_count: int
    model_version: str
    index_version: str
    historical_research_data: bool = True
    expires_at: datetime


class ArticleListResponse(StrictModel):
    impression_id: UUID | None = None
    articles: list[Article]
    page: int
    page_size: int
    total: int
    categories: list[str]
    historical_research_data: bool = True


class ArticleDetail(Article):
    impression_id: UUID | None = None
    related_articles: list[Article]
    historical_research_data: bool = True


class EventKind(str, Enum):
    exposure = "exposure"
    click = "click"


class EventRequest(StrictModel):
    event_id: UUID
    impression_id: UUID
    article_id: str = Field(pattern=r"^N[0-9]+$", max_length=32)
    event_type: EventKind


class EventResponse(StrictModel):
    status: Literal["recorded", "duplicate"]
    event_type: EventKind
    history_length: int
    expires_at: datetime


class HistoryResponse(StrictModel):
    articles: list[Article]
    count: int
    expires_at: datetime


class ResetResponse(StrictModel):
    history_cleared: Literal[True] = True
    onboarding_categories: list[str] = Field(default_factory=list)
    expires_at: datetime


class HealthResponse(StrictModel):
    ready: bool
    catalogue_size: int | None = None
    model_version: str | None = None
    index_version: str | None = None
