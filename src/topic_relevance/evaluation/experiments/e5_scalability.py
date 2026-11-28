"""E5. Масштабованість на S / M / L: час побудови, розмір індексу проти матриці, час запиту."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from topic_relevance.evaluation.experiments.context import DatasetContext, ExperimentOutput
from topic_relevance.evaluation.experiments.timing import median_seconds, query_ms
from topic_relevance.evaluation.reference import ReferenceTfIdf
from topic_relevance.index.inverted_index import build_index
from topic_relevance.search.query import QueryVector, QueryVectorizer
from topic_relevance.search.similarity import cosine_scores

_BYTES_PER_FLOAT = 8
_MB = 2**20


def measure(context: DatasetContext, reference: ReferenceTfIdf, repeats: int) -> ExperimentOutput:
    corpus, analyzer, index = context.dataset.corpus, context.analyzer, context.index
    build_seconds = median_seconds(lambda: build_index(corpus, analyzer), repeats)
    vectorizer = QueryVectorizer(index, analyzer)
    queries = [v for q in context.dataset.queries if (v := vectorizer.vectorize(q.text)).weights]
    row: dict[str, Any] = {
        "dataset": context.dataset.name,
        "documents": index.n_documents,
        "vocabulary": index.vocabulary_size,
        "postings": index.n_postings,
        "density": index.n_postings / (index.n_documents * index.vocabulary_size),
        "build_seconds": build_seconds,
        "index_memory_mb": sum(a.nbytes for a in index.arrays.values()) / _MB,
        "dense_matrix_mb": index.n_documents * index.vocabulary_size * _BYTES_PER_FLOAT / _MB,
        "query_ms_inverted": query_ms(lambda q: cosine_scores(index, q), queries, repeats),
        "query_ms_matrix": query_ms(_matrix_scorer(context, reference), queries, repeats),
    }
    return ExperimentOutput(tables={"e5_scalability": [row]}, summary=row)


def _matrix_scorer(
    context: DatasetContext, reference: ReferenceTfIdf
) -> Callable[[QueryVector], np.ndarray]:
    norms = reference.norms()

    def score(query: QueryVector) -> np.ndarray:
        dots = reference.dot_all(reference.query_row(query, context.index))
        denominators = norms * query.norm
        scores = np.zeros_like(dots)
        np.divide(dots, denominators, out=scores, where=denominators > 0)
        return scores

    return score
