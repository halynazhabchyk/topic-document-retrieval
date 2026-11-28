"""Завантаження підготовленого набору даних: колекція документів і тестові запити."""

from __future__ import annotations

from dataclasses import dataclass

from topic_relevance.core.config import AppConfig
from topic_relevance.core.models import Corpus, Query
from topic_relevance.data.corpus import DOCUMENTS_FILE, QUERIES_FILE, read_documents, read_queries


@dataclass(frozen=True, slots=True)
class LoadedDataset:
    name: str
    title: str
    corpus: Corpus
    queries: tuple[Query, ...]

    def split(self, name: str) -> tuple[Query, ...]:
        return tuple(q for q in self.queries if q.split == name)


def load_dataset(config: AppConfig, dataset: str) -> LoadedDataset:
    directory = config.dataset_dir(dataset)
    corpus = read_documents(directory / DOCUMENTS_FILE, config.preparation.max_documents)
    queries = read_queries(directory / QUERIES_FILE)
    return LoadedDataset(dataset, config.dataset_titles[dataset], corpus, queries)
