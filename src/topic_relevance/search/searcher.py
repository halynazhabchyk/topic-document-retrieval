"""Пошук: запит → валідація → вектор → схожість → top-k → достовірність → пояснення."""

from __future__ import annotations

import unicodedata

import numpy as np

from topic_relevance.core.errors import InvalidQueryError
from topic_relevance.core.models import SearchResponse, SearchResult, TermContribution
from topic_relevance.index.inverted_index import FloatArray, IntArray, InvertedIndex
from topic_relevance.search.confidence import ConfidenceLevels, ConfidenceModel
from topic_relevance.search.query import QueryVector, QueryVectorizer
from topic_relevance.search.similarity import InvertedIndexBackend, SimilarityBackend
from topic_relevance.text.analyzer import Analyzer

_CONTROL_CATEGORY = "C"


class QueryValidator:
    def __init__(self, max_chars: int) -> None:
        if max_chars < 1:
            raise ValueError("max_chars має бути >= 1")
        self._max_chars = max_chars

    def clean(self, text: str) -> str:
        printable = "".join(
            " " if unicodedata.category(ch).startswith(_CONTROL_CATEGORY) else ch for ch in text
        )
        cleaned = " ".join(printable.split())
        if not cleaned:
            raise InvalidQueryError("Enter a search topic")
        if len(cleaned) > self._max_chars:
            raise InvalidQueryError(
                f"The query is too long (more than {self._max_chars} characters)"
            )
        return cleaned


class Searcher:
    def __init__(
        self,
        index: InvertedIndex,
        analyzer: Analyzer,
        validator: QueryValidator,
        confidence: ConfidenceModel,
        levels: ConfidenceLevels,
        backend: SimilarityBackend | None = None,
    ) -> None:
        self._index = index
        self._backend = backend or InvertedIndexBackend(index)
        self._vectorizer = QueryVectorizer(index, analyzer)
        self._validator = validator
        self._confidence = confidence
        self._levels = levels

    @property
    def index(self) -> InvertedIndex:
        return self._index

    def scores(self, text: str) -> FloatArray:
        return self._backend.scores(self._vectorizer.vectorize(self._validator.clean(text)))

    def search(self, text: str, top_k: int, explain_terms: int) -> SearchResponse:
        if top_k < 1:
            raise ValueError("top_k має бути >= 1")
        cleaned = self._validator.clean(text)
        query = self._vectorizer.vectorize(cleaned)
        scores = self._backend.scores(query)
        positions = top_positions(scores, top_k)
        probabilities = self._confidence.probabilities(scores[positions])
        results = tuple(
            self._result(
                rank,
                int(position),
                float(scores[position]),
                float(probability),
                query,
                explain_terms,
            )
            for rank, (position, probability) in enumerate(
                zip(positions, probabilities, strict=True), start=1
            )
        )
        return SearchResponse(
            query=cleaned,
            results=results,
            known_terms=query.known_terms,
            unknown_terms=query.unknown_terms,
            matched_documents=int(np.count_nonzero(scores > 0.0)),
            calibrated=self._confidence.calibrated,
        )

    def _result(
        self,
        rank: int,
        position: int,
        score: float,
        probability: float,
        query: QueryVector,
        explain_terms: int,
    ) -> SearchResult:
        meta = self._index.documents[position]
        return SearchResult(
            rank=rank,
            doc_id=meta.doc_id,
            title=meta.title,
            score=score,
            confidence=probability,
            level=self._levels.level(probability),
            label=meta.label,
            explanation=self._explain(query, position, explain_terms),
        )

    def _explain(
        self, query: QueryVector, position: int, n_terms: int
    ) -> tuple[TermContribution, ...]:
        contributions = self._backend.contributions(query, position)
        ranked = sorted(contributions.items(), key=lambda item: (-item[1], item[0]))[:n_terms]
        return tuple(TermContribution(self._index.terms[tid], value) for tid, value in ranked)


def top_positions(scores: FloatArray, top_k: int) -> IntArray:
    candidates = np.flatnonzero(scores > 0.0)
    if candidates.size == 0:
        return candidates.astype(np.int64)
    k = min(top_k, candidates.size)
    best = candidates[np.argpartition(-scores[candidates], k - 1)[:k]]
    order = np.lexsort((best, -scores[best]))
    return best[order].astype(np.int64)
