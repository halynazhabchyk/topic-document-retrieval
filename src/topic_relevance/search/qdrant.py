"""Векторна база Qdrant: зберігання нормованих векторів TF-IDF і пошук (другий рушій схожості)."""

from __future__ import annotations

import numpy as np
from qdrant_client import QdrantClient, models

from topic_relevance.core.errors import DataError
from topic_relevance.index.inverted_index import FloatArray, InvertedIndex
from topic_relevance.search.query import QueryVector

VECTOR_NAME = "tfidf"
COLLECTION_PREFIX = "topic_relevance_"
UPLOAD_PREFIX = f"{COLLECTION_PREFIX}upload_"


def dataset_collection(dataset: str) -> str:
    return f"{COLLECTION_PREFIX}{dataset}"


def upload_collection(fingerprint: str) -> str:
    return f"{UPLOAD_PREFIX}{fingerprint}"


def store_index(
    client: QdrantClient, collection: str, index: InvertedIndex, batch_size: int
) -> int:
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config={},
        sparse_vectors_config={VECTOR_NAME: models.SparseVectorParams()},
    )
    batch: list[models.PointStruct] = []
    stored = 0
    for position, term_ids, weights in index.document_vectors():
        norm = float(index.doc_norms[position])
        if norm == 0.0:
            continue
        vector = models.SparseVector(indices=term_ids.tolist(), values=(weights / norm).tolist())
        batch.append(models.PointStruct(id=position, vector={VECTOR_NAME: vector}))
        if len(batch) >= batch_size:
            client.upsert(collection, points=batch)
            stored, batch = stored + len(batch), []
    if batch:
        client.upsert(collection, points=batch)
        stored += len(batch)
    return stored


def delete_other_uploads(client: QdrantClient, keep: str) -> None:
    for description in client.get_collections().collections:
        if description.name.startswith(UPLOAD_PREFIX) and description.name != keep:
            client.delete_collection(description.name)


class QdrantBackend:
    def __init__(self, client: QdrantClient, collection: str, n_documents: int) -> None:
        if not client.collection_exists(collection):
            raise DataError(
                f"Колекцію Qdrant «{collection}» не знайдено. Запустіть scripts/build_index.py"
            )
        self._client = client
        self._collection = collection
        self._n_documents = n_documents

    def scores(self, query: QueryVector) -> FloatArray:
        scores = np.zeros(self._n_documents, dtype=np.float64)
        if not query.weights:
            return scores
        response = self._client.query_points(
            self._collection,
            query=_normalized(query),
            using=VECTOR_NAME,
            limit=self._n_documents,
            with_payload=False,
        )
        for point in response.points:
            scores[int(point.id)] = point.score
        clipped: FloatArray = np.clip(scores, 0.0, 1.0)  # похибка округлення float32
        return clipped

    def contributions(self, query: QueryVector, position: int) -> dict[int, float]:
        records = self._client.retrieve(
            self._collection, ids=[position], with_vectors=[VECTOR_NAME]
        )
        if not records or not query.weights or not isinstance(records[0].vector, dict):
            return {}
        stored = records[0].vector[VECTOR_NAME]
        if not isinstance(stored, models.SparseVector):
            return {}
        document = dict(zip(stored.indices, stored.values, strict=True))
        norm = query.norm
        return {t: w / norm * document[t] for t, w in query.weights.items() if t in document}


def _normalized(query: QueryVector) -> models.SparseVector:
    norm = query.norm
    term_ids = list(query.weights)
    return models.SparseVector(indices=term_ids, values=[query.weights[t] / norm for t in term_ids])
