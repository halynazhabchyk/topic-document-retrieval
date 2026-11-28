"""Перетворення запиту на розріджений вектор TF-IDF у просторі термів індексу."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from topic_relevance.index.inverted_index import InvertedIndex
from topic_relevance.index.weighting import max_normalized_tf
from topic_relevance.text.analyzer import Analyzer


@dataclass(frozen=True, slots=True)
class QueryVector:
    weights: dict[int, float]
    known_terms: tuple[str, ...]
    unknown_terms: tuple[str, ...]

    @property
    def norm(self) -> float:
        return math.sqrt(sum(w * w for w in self.weights.values()))


class QueryVectorizer:
    def __init__(self, index: InvertedIndex, analyzer: Analyzer) -> None:
        self._index = index
        self._analyzer = analyzer

    def vectorize(self, text: str) -> QueryVector:
        counts = Counter(self._analyzer.analyze(text))
        known = {t: c for t, c in counts.items() if self._index.term_id(t) is not None}
        unknown = tuple(sorted(t for t in counts if t not in known))
        weights: dict[int, float] = {}
        for term, tf in max_normalized_tf(known).items():
            term_id = self._index.term_id(term)
            if term_id is not None:
                weight = tf * self._index.idf(term_id)
                if weight > 0.0:
                    weights[term_id] = weight
        return QueryVector(weights, tuple(sorted(known)), unknown)
