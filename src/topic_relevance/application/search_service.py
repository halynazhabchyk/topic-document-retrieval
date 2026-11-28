"""Сценарій «пошук» для UI: еталонний набір (готовий індекс) або колекція користувача."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from topic_relevance.application.factory import (
    load_confidence,
    load_general_confidence,
    make_analyzer,
    make_searcher,
    open_backend,
    open_upload_backend,
)
from topic_relevance.application.upload_service import (
    UploadReport,
    corpus_from_upload,
    upload_fingerprint,
)
from topic_relevance.core.config import AppConfig
from topic_relevance.core.models import Corpus, SearchResponse, TextSegment
from topic_relevance.data.corpus import DOCUMENTS_FILE, read_documents
from topic_relevance.data.upload_files import UploadedFile
from topic_relevance.index.inverted_index import build_index
from topic_relevance.index.store import load_index
from topic_relevance.search.highlight import highlight
from topic_relevance.search.qdrant import dataset_collection
from topic_relevance.search.searcher import Searcher

USER_COLLECTION_TITLE = "My collection"


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    title: str
    documents: int
    topics: tuple[str, ...]
    transferred_calibration: bool = False


class SearchService:
    def __init__(
        self, config: AppConfig, corpus: Corpus, searcher: Searcher, info: DatasetInfo
    ) -> None:
        self._config = config
        self._corpus = corpus
        self._searcher = searcher
        self._analyzer = make_analyzer(config.preprocessing)
        self.info = info

    @classmethod
    def from_dataset(cls, config: AppConfig, dataset: str | None = None) -> SearchService:
        name = dataset or config.active_dataset
        corpus = read_documents(
            config.dataset_dir(name) / DOCUMENTS_FILE, config.preparation.max_documents
        )
        index = load_index(config.index_dir(name))
        backend = open_backend(config, index, dataset_collection(name))
        searcher = make_searcher(config, index, load_confidence(config, name), backend)
        topics = tuple(sorted({label for label in corpus.labels if label}))
        return cls(
            config, corpus, searcher, DatasetInfo(config.dataset_titles[name], len(corpus), topics)
        )

    @classmethod
    def from_upload(
        cls, config: AppConfig, files: Sequence[UploadedFile]
    ) -> tuple[SearchService, UploadReport]:
        corpus, report = corpus_from_upload(config, files)
        confidence = load_general_confidence(config)
        index = build_index(corpus, make_analyzer(config.preprocessing))
        backend = open_upload_backend(config, index, upload_fingerprint(files))
        searcher = make_searcher(config, index, confidence, backend)
        info = DatasetInfo(USER_COLLECTION_TITLE, len(corpus), (), confidence.calibrated)
        return cls(config, corpus, searcher, info), report

    @property
    def top_k_range(self) -> tuple[int, int, int]:
        return 1, self._config.retrieval.max_top_k, self._config.retrieval.top_k

    def search(self, text: str, top_k: int) -> SearchResponse:
        low, high, _ = self.top_k_range
        bounded = max(low, min(high, top_k))
        return self._searcher.search(text, bounded, self._config.retrieval.explain_terms)

    def document_text(self, doc_id: str) -> str:
        return self._corpus.get(doc_id).text

    def highlighted_text(self, doc_id: str, terms: Sequence[str]) -> tuple[TextSegment, ...]:
        return highlight(self._corpus.get(doc_id).text, frozenset(terms), self._analyzer)
