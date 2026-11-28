"""Рушій косинусної схожості: спільний протокол і власний інвертований індекс."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from topic_relevance.index.inverted_index import FloatArray, InvertedIndex
from topic_relevance.search.query import QueryVector


class SimilarityBackend(Protocol):
    def scores(self, query: QueryVector) -> FloatArray: ...

    def contributions(self, query: QueryVector, position: int) -> dict[int, float]: ...


class InvertedIndexBackend:
    def __init__(self, index: InvertedIndex) -> None:
        self._index = index

    def scores(self, query: QueryVector) -> FloatArray:
        return cosine_scores(self._index, query)

    def contributions(self, query: QueryVector, position: int) -> dict[int, float]:
        return term_contributions(self._index, query, position)


def cosine_scores(index: InvertedIndex, query: QueryVector) -> FloatArray:
    dots = np.zeros(index.n_documents, dtype=np.float64)
    query_norm = query.norm
    if query_norm == 0.0:
        return dots
    for term_id, query_weight in query.weights.items():
        postings = index.postings(term_id)
        dots[postings.doc_positions] += query_weight * postings.weights
    denominators = index.doc_norms * query_norm
    scores = np.zeros_like(dots)
    np.divide(dots, denominators, out=scores, where=denominators > 0)
    return scores


def term_contributions(index: InvertedIndex, query: QueryVector, position: int) -> dict[int, float]:
    denominator = query.norm * float(index.doc_norms[position])
    if denominator == 0.0:
        return {}
    contributions: dict[int, float] = {}
    for term_id, query_weight in query.weights.items():
        doc_weight = index.weight(term_id, position)
        if doc_weight > 0.0:
            contributions[term_id] = query_weight * doc_weight / denominator
    return contributions
