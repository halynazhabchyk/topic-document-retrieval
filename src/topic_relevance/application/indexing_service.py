"""Сценарій «побудова індексу»: documents.jsonl → індекс → калібрування Платта."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from topic_relevance.application.factory import make_analyzer, make_searcher, publish_index
from topic_relevance.core.config import GENERAL_CALIBRATION, AppConfig
from topic_relevance.data.corpus import TRAIN
from topic_relevance.data.datasets import LoadedDataset, load_dataset
from topic_relevance.evaluation.platt import PlattConfidence, fit_platt, save_calibration
from topic_relevance.evaluation.relevance import QueryRun, run_queries
from topic_relevance.index.inverted_index import InvertedIndex, build_index
from topic_relevance.index.store import load_index, save_index
from topic_relevance.search.qdrant import dataset_collection
from topic_relevance.search.searcher import Searcher

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IndexBuildSummary:
    documents: int
    vocabulary: int
    postings: int
    calibration: PlattConfidence


def build_dataset_index(dataset: LoadedDataset, config: AppConfig) -> InvertedIndex:
    return build_index(dataset.corpus, make_analyzer(config.preprocessing))


def run_split(dataset: LoadedDataset, searcher: Searcher, split: str) -> list[QueryRun]:
    return run_queries(dataset.split(split), searcher.scores, dataset.corpus.labels)


def build_and_calibrate(config: AppConfig, name: str) -> IndexBuildSummary:
    dataset = load_dataset(config, name)
    index = build_dataset_index(dataset, config)
    save_index(index, config.index_dir(name))
    publish_index(config, index, dataset_collection(name))
    runs = run_split(dataset, make_searcher(config, index), TRAIN)
    calibration = fit_platt(runs, config.evaluation.platt_c)
    save_calibration(config.calibration_file(name), calibration, name)
    logger.info("%s: індекс і калібрування збережено", name)
    return IndexBuildSummary(
        index.n_documents, index.vocabulary_size, index.n_postings, calibration
    )


def build_general_calibration(config: AppConfig, names: Sequence[str]) -> PlattConfidence:
    # Загальне калібрування — той самий Платт на train-запитах усіх наборів разом.
    runs: list[QueryRun] = []
    for name in names:
        dataset = load_dataset(config, name)
        searcher = make_searcher(config, load_index(config.index_dir(name)))
        runs.extend(run_split(dataset, searcher, TRAIN))
    calibration = fit_platt(runs, config.evaluation.platt_c)
    save_calibration(config.general_calibration_file(), calibration, GENERAL_CALIBRATION)
    logger.info("Загальне калібрування збережено (%s)", ", ".join(names))
    return calibration
