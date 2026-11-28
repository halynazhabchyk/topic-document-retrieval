"""Composition root: єдине місце, де конкретні реалізації з'єднуються між собою."""

from __future__ import annotations

import os
from functools import cache

from qdrant_client import QdrantClient

from topic_relevance.core.config import GENERAL_CALIBRATION, AppConfig, PreprocessingSettings
from topic_relevance.evaluation.platt import load_calibration
from topic_relevance.index.inverted_index import InvertedIndex
from topic_relevance.search.confidence import ConfidenceLevels, ConfidenceModel, IdentityConfidence
from topic_relevance.search.qdrant import (
    QdrantBackend,
    delete_other_uploads,
    store_index,
    upload_collection,
)
from topic_relevance.search.searcher import QueryValidator, Searcher
from topic_relevance.search.similarity import InvertedIndexBackend, SimilarityBackend
from topic_relevance.text.analyzer import Analyzer


def make_analyzer(settings: PreprocessingSettings) -> Analyzer:
    return Analyzer(
        lowercase=settings.lowercase,
        min_token_length=settings.min_token_length,
        remove_stopwords=settings.remove_stopwords,
        stemming=settings.stemming,
    )


def load_confidence(config: AppConfig, dataset: str) -> ConfidenceModel:
    return load_calibration(config.calibration_file(dataset), dataset) or IdentityConfidence()


def load_general_confidence(config: AppConfig) -> ConfidenceModel:
    calibration = load_calibration(config.general_calibration_file(), GENERAL_CALIBRATION)
    return calibration or IdentityConfidence()


def make_searcher(
    config: AppConfig,
    index: InvertedIndex,
    confidence: ConfidenceModel | None = None,
    backend: SimilarityBackend | None = None,
) -> Searcher:
    return Searcher(
        index=index,
        analyzer=make_analyzer(config.preprocessing),
        validator=QueryValidator(config.retrieval.max_query_chars),
        confidence=confidence or IdentityConfidence(),
        levels=ConfidenceLevels(
            config.confidence.high_threshold, config.confidence.medium_threshold
        ),
        backend=backend,
    )


# --- рушій схожості: Qdrant, якщо задано адресу сервера, інакше власний інвертований індекс ---

QDRANT_URL_ENV = "QDRANT_URL"  # адреса сервера Qdrant (Docker); ":memory:" — у тестах


def qdrant_client(config: AppConfig) -> QdrantClient | None:
    url = os.environ.get(QDRANT_URL_ENV) or config.qdrant.url
    return _client(url) if url else None


@cache
def _client(url: str) -> QdrantClient:
    # Один клієнт на адресу: колекції ":memory:" існують лише всередині свого клієнта.
    return QdrantClient(location=url)


def open_backend(config: AppConfig, index: InvertedIndex, collection: str) -> SimilarityBackend:
    client = qdrant_client(config)
    if client is None:
        return InvertedIndexBackend(index)
    return QdrantBackend(client, collection, index.n_documents)


def publish_index(config: AppConfig, index: InvertedIndex, collection: str) -> None:
    client = qdrant_client(config)
    if client is not None:
        store_index(client, collection, index, config.qdrant.batch_size)


def open_upload_backend(
    config: AppConfig, index: InvertedIndex, fingerprint: str
) -> SimilarityBackend:
    client = qdrant_client(config)
    if client is None:
        return InvertedIndexBackend(index)
    collection = upload_collection(fingerprint)
    delete_other_uploads(client, keep=collection)  # тримаємо лише останню колекцію користувача
    if not client.collection_exists(collection):
        store_index(client, collection, index, config.qdrant.batch_size)
    return QdrantBackend(client, collection, index.n_documents)
