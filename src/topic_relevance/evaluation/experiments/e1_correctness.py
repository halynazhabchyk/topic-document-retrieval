"""E1. Перевірка правильності: власна реалізація проти еталону scikit-learn."""

from __future__ import annotations

from topic_relevance.evaluation.experiments.context import DatasetContext, ExperimentOutput
from topic_relevance.evaluation.reference import ReferenceTfIdf, verify
from topic_relevance.search.query import QueryVectorizer
from topic_relevance.search.similarity import cosine_scores


def check(context: DatasetContext, reference: ReferenceTfIdf) -> ExperimentOutput:
    vectorizer = QueryVectorizer(context.index, context.analyzer)
    queries = [vectorizer.vectorize(q.text) for q in context.dataset.queries]
    result = verify(context.index, reference, queries, lambda q: cosine_scores(context.index, q))
    row = {
        "dataset": context.dataset.name,
        "vocabulary_match": result.vocabulary_match,
        "max_abs_diff_norms": result.max_abs_diff_norms,
        "max_abs_diff_cosine": result.max_abs_diff_cosine,
        "queries_checked": result.queries_checked,
    }
    return ExperimentOutput(tables={"e1_correctness": [row]}, summary=row)
