"""Еталонна реалізація TF-IDF на готових засобах scikit-learn."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from topic_relevance.core.models import Document
from topic_relevance.index.inverted_index import InvertedIndex
from topic_relevance.search.query import QueryVector
from topic_relevance.text.analyzer import Analyzer


class ReferenceTfIdf:
    def __init__(self, documents: Sequence[Document], analyzer: Analyzer) -> None:
        vectorizer = CountVectorizer(analyzer=analyzer.analyze)
        counts = vectorizer.fit_transform([d.text for d in documents]).astype(np.float64).tocsr()
        n_documents = counts.shape[0]
        document_frequency = np.asarray((counts > 0).sum(axis=0)).ravel()
        idf = np.log2(n_documents / document_frequency)
        row_max = counts.max(axis=1).toarray().ravel()
        row_max[row_max == 0] = 1.0
        self.weights: Any = counts.multiply(1.0 / row_max[:, None]).multiply(idf[None, :]).tocsr()
        self.column_of: dict[str, int] = {str(t): int(c) for t, c in vectorizer.vocabulary_.items()}

    def query_row(self, query: QueryVector, index: InvertedIndex) -> np.ndarray:
        row = np.zeros((1, len(self.column_of)), dtype=np.float64)
        for term_id, weight in query.weights.items():
            row[0, self.column_of[index.terms[term_id]]] = weight
        return row

    def cosine(self, query_row: np.ndarray) -> np.ndarray:
        return np.asarray(cosine_similarity(self.weights, query_row)).ravel()

    def dot_all(self, query_row: np.ndarray) -> np.ndarray:
        return np.asarray(self.weights @ query_row.ravel()).ravel()

    def norms(self) -> np.ndarray:
        squares = np.asarray(self.weights.multiply(self.weights).sum(axis=1), dtype=np.float64)
        return np.sqrt(squares.ravel())


@dataclass(frozen=True, slots=True)
class VerificationResult:
    vocabulary_match: bool
    max_abs_diff_norms: float
    max_abs_diff_cosine: float
    queries_checked: int


def verify(
    index: InvertedIndex,
    reference: ReferenceTfIdf,
    queries: Sequence[QueryVector],
    own_scores: Callable[[QueryVector], np.ndarray],
) -> VerificationResult:
    vocabulary_match = set(index.terms) == set(reference.column_of)
    norm_diff = float(np.max(np.abs(index.doc_norms - reference.norms())))
    cosine_diff = 0.0
    checked = 0
    for query in queries:
        if not query.weights:
            continue
        expected = reference.cosine(reference.query_row(query, index))
        cosine_diff = max(cosine_diff, float(np.max(np.abs(own_scores(query) - expected))))
        checked += 1
    return VerificationResult(vocabulary_match, norm_diff, cosine_diff, checked)
