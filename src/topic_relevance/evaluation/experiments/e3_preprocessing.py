"""E3. Вплив попередньої обробки (лише набір M): стоп-слова × стемінг."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import Any

from topic_relevance.application.factory import make_analyzer, make_searcher
from topic_relevance.core.config import AppConfig
from topic_relevance.data.corpus import TEST
from topic_relevance.evaluation.experiments.context import DatasetContext, ExperimentOutput
from topic_relevance.evaluation.experiments.e2_quality import per_query_rows, summarize
from topic_relevance.evaluation.relevance import run_queries
from topic_relevance.index.inverted_index import build_index


def ablation(context: DatasetContext, config: AppConfig) -> ExperimentOutput:
    rows: list[dict[str, Any]] = []
    dataset = context.dataset
    for stopwords, stemming in product((False, True), repeat=2):
        settings = replace(config.preprocessing, remove_stopwords=stopwords, stemming=stemming)
        variant = replace(config, preprocessing=settings)
        index = build_index(dataset.corpus, make_analyzer(settings))
        searcher = make_searcher(variant, index)
        runs = run_queries(dataset.split(TEST), searcher.scores, dataset.corpus.labels)
        summary = summarize(per_query_rows(dataset.name, runs, config.evaluation.precision_k))
        rows.append(
            {
                "dataset": dataset.name,
                "stopwords": stopwords,
                "stemming": stemming,
                "vocabulary": index.vocabulary_size,
                "postings": index.n_postings,
                **summary,
            }
        )
    return ExperimentOutput(tables={"e3_preprocessing": rows}, summary={"variants": rows})
