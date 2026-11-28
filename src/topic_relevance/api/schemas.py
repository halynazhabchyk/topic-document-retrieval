"""Схеми запитів і відповідей REST API (валідація та документація OpenAPI)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from topic_relevance.core.models import SearchResponse


class SearchRequest(BaseModel):
    query: str = Field(
        description="Тематика пошуку (ключові слова англійською)", examples=["oscar nominations"]
    )
    top_k: int = Field(
        default=10, ge=1, description="Кількість результатів (обмежується конфігурацією)"
    )


class TermContributionOut(BaseModel):
    term: str
    contribution: float


class SearchResultOut(BaseModel):
    rank: int
    doc_id: str
    title: str
    score: float = Field(description="Косинусна схожість, [0, 1]")
    confidence: float = Field(description="Ступінь достовірності, [0, 1]")
    level: str = Field(description="висока / середня / низька")
    topic: str | None
    explanation: list[TermContributionOut]


class SearchResponseOut(BaseModel):
    query: str
    matched_documents: int
    calibrated: bool
    known_terms: list[str]
    unknown_terms: list[str]
    results: list[SearchResultOut]

    @classmethod
    def from_domain(cls, response: SearchResponse) -> SearchResponseOut:
        return cls(
            query=response.query,
            matched_documents=response.matched_documents,
            calibrated=response.calibrated,
            known_terms=list(response.known_terms),
            unknown_terms=list(response.unknown_terms),
            results=[
                SearchResultOut(
                    rank=r.rank,
                    doc_id=r.doc_id,
                    title=r.title,
                    score=r.score,
                    confidence=r.confidence,
                    level=r.level.value,
                    topic=r.label,
                    explanation=[
                        TermContributionOut(term=t.term, contribution=t.contribution)
                        for t in r.explanation
                    ],
                )
                for r in response.results
            ],
        )


class CollectionOut(BaseModel):
    title: str
    documents: int
    topics: list[str]
    max_top_k: int


class DocumentOut(BaseModel):
    doc_id: str
    text: str


class ErrorOut(BaseModel):
    detail: str
