"""Розвідувальний аналіз даних (EDA): обсяг, тематики, довжини, словник, воронка обробки."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from statistics import mean, median
from typing import Any

from topic_relevance.application.indexing_service import build_dataset_index
from topic_relevance.core.config import DATASET_NAMES, AppConfig
from topic_relevance.data.cleaning import word_count
from topic_relevance.data.corpus import TEST, TRAIN
from topic_relevance.data.datasets import LoadedDataset, load_dataset
from topic_relevance.evaluation.results import ResultsWriter
from topic_relevance.text.analyzer import STOP_WORDS, Analyzer, tokenize

logger = logging.getLogger(__name__)

EDA_DIR = "eda"


def describe(config: AppConfig, dataset: LoadedDataset) -> dict[str, list[dict[str, Any]]]:
    index = build_dataset_index(dataset, config)
    lengths = [word_count(document.text) for document in dataset.corpus]
    topics = Counter(label or "—" for label in dataset.corpus.labels)
    row = {
        "dataset": dataset.name,
        "title": dataset.title,
        "documents": len(dataset.corpus),
        "topics": len(topics),
        "mean_words": round(mean(lengths), 1),
        "median_words": median(lengths),
        "vocabulary": index.vocabulary_size,
        "postings": index.n_postings,
        "density": index.n_postings / (index.n_documents * index.vocabulary_size),
        "queries_train": len(dataset.split(TRAIN)),
        "queries_test": len(dataset.split(TEST)),
    }
    return {
        "datasets": [row],
        "topics": [
            {"dataset": dataset.name, "topic": topic, "documents": count}
            for topic, count in sorted(topics.items())
        ],
        "lengths": [{"dataset": dataset.name, "words": n} for n in lengths],
        "preprocessing_funnel": [preprocessing_funnel(config, dataset)],
    }


def preprocessing_funnel(config: AppConfig, dataset: LoadedDataset) -> dict[str, Any]:
    # Скільки слів лишається після кожного кроку попередньої обробки (налаштування з конфігурації).
    settings = config.preprocessing
    stemmer = Analyzer(stemming=True)
    words = tokens = content_tokens = 0
    terms: set[str] = set()
    for document in dataset.corpus:
        words += word_count(document.text)
        found = tokenize(document.text, settings.lowercase, settings.min_token_length)
        content = [token for token in found if token not in STOP_WORDS]
        tokens += len(found)
        content_tokens += len(content)
        terms.update(content)
    return {
        "dataset": dataset.name,
        "words": words,
        "tokens": tokens,
        "tokens_without_stopwords": content_tokens,
        "terms_before_stemming": len(terms),
        "terms_after_stemming": len({stemmer.stem(term) for term in terms}),
    }


def run_eda(config: AppConfig, datasets: Sequence[str] = DATASET_NAMES) -> dict[str, Any]:
    tables: dict[str, list[dict[str, Any]]] = {}
    for name in datasets:
        logger.info("%s: розвідувальний аналіз", name)
        for table_name, rows in describe(config, load_dataset(config, name)).items():
            tables.setdefault(table_name, []).extend(rows)
    writer = ResultsWriter(config.paths.results / EDA_DIR)
    for table_name, rows in tables.items():
        writer.table(table_name, rows)
    summary = {"datasets": tables["datasets"]}
    writer.summary(summary)
    return summary
