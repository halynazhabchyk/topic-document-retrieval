"""Доменні моделі: документ, колекція, запит, результат пошуку."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from topic_relevance.core.errors import DataError


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    title: str
    text: str
    label: str | None = None


class Corpus(Sequence[Document]):
    def __init__(self, documents: Sequence[Document]) -> None:
        self._documents: tuple[Document, ...] = tuple(documents)
        self._positions: dict[str, int] = {}
        for position, document in enumerate(self._documents):
            if document.doc_id in self._positions:
                raise DataError(f"Повторюваний ідентифікатор документа: {document.doc_id}")
            self._positions[document.doc_id] = position

    def __len__(self) -> int:
        return len(self._documents)

    def __getitem__(self, index: int) -> Document:  # type: ignore[override]
        return self._documents[index]

    def __iter__(self) -> Iterator[Document]:
        return iter(self._documents)

    def get(self, doc_id: str) -> Document:
        return self._documents[self._positions[doc_id]]

    @property
    def labels(self) -> tuple[str | None, ...]:
        return tuple(document.label for document in self._documents)


@dataclass(frozen=True, slots=True)
class Query:
    query_id: str
    text: str
    topics: tuple[str, ...]
    kind: str
    split: str


class ConfidenceLevel(StrEnum):
    HIGH = "висока"
    MEDIUM = "середня"
    LOW = "низька"


@dataclass(frozen=True, slots=True)
class TermContribution:
    term: str
    contribution: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    rank: int
    doc_id: str
    title: str
    score: float
    confidence: float
    level: ConfidenceLevel
    label: str | None
    explanation: tuple[TermContribution, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class TextSegment:
    text: str
    highlighted: bool


@dataclass(frozen=True, slots=True)
class SearchResponse:
    query: str
    results: tuple[SearchResult, ...]
    known_terms: tuple[str, ...]
    unknown_terms: tuple[str, ...]
    matched_documents: int
    calibrated: bool
