"""Еталонна релевантність і виконання тестових запитів."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from topic_relevance.core.errors import EvaluationDataError
from topic_relevance.core.models import Query
from topic_relevance.evaluation.metrics import (
    BoolArray,
    FloatArray,
    average_precision,
    precision_at_k,
)


def relevant_mask(labels: Sequence[str | None], query: Query) -> BoolArray:
    # Документ релевантний, якщо його тематика входить до списку тематик запиту.
    if not any(labels):
        raise EvaluationDataError("У колекції немає еталонних міток тематик")
    mask: BoolArray = np.isin(
        np.asarray([label or "" for label in labels], dtype=object), query.topics
    )
    if not mask.any():
        raise EvaluationDataError(f"Тематики запиту {query.query_id} не знайдено в колекції")
    return mask


@dataclass(frozen=True, slots=True)
class QueryRun:
    query: Query
    scores: FloatArray
    relevant: BoolArray


def run_queries(
    queries: Sequence[Query],
    score: Callable[[str], FloatArray],
    labels: Sequence[str | None],
) -> list[QueryRun]:
    return [QueryRun(q, score(q.text), relevant_mask(labels, q)) for q in queries]


def query_metrics(run: QueryRun, precision_k: int) -> dict[str, float]:
    return {
        "p_at_k": precision_at_k(run.scores, run.relevant, precision_k),
        "average_precision": average_precision(run.scores, run.relevant),
        "relevant_total": float(run.relevant.sum()),
        "retrieved": float((run.scores > 0).sum()),
    }
