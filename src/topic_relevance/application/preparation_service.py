"""Сценарій «підготовка набору»: оригінал (data/raw) → documents.jsonl + manifest.json."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from topic_relevance.core.config import AppConfig
from topic_relevance.core.errors import DataError
from topic_relevance.core.models import Document
from topic_relevance.data.cleaning import (
    deduplicate,
    drop_short,
    normalize_documents,
    stratified_sample,
)
from topic_relevance.data.corpus import (
    DOCUMENTS_FILE,
    MANIFEST_FILE,
    sha256_file,
    write_documents,
    write_manifest,
)
from topic_relevance.data.files import SafeTextReader
from topic_relevance.data.sources import SOURCES
from topic_relevance.data.sources.base import DatasetSource

logger = logging.getLogger(__name__)

AG_NEWS = "ag_news"


@dataclass(frozen=True, slots=True)
class PreparationReport:
    documents_read: int
    skipped: tuple[tuple[str, str], ...]
    too_short: tuple[str, ...]
    duplicates: tuple[tuple[str, str], ...]
    documents_written: int
    distribution: dict[str, int]


def prepare_dataset(config: AppConfig, dataset: str) -> PreparationReport:
    settings = config.preparation
    source = SOURCES[dataset]
    raw_dir = config.paths.raw / dataset
    _require_raw_files(source, raw_dir)

    # 1. читання і специфічне очищення (своє для кожного набору)
    raw = source.read(raw_dir, SafeTextReader(settings.encodings), settings)
    # 2–4. спільне очищення
    documents = normalize_documents(raw.documents)
    documents, too_short = drop_short(documents, settings.min_document_words)
    documents, duplicates = deduplicate(documents)
    # 5. вибірка — лише для AG News
    if dataset == AG_NEWS:
        documents = stratified_sample(
            documents, settings.ag_news_documents_per_topic, config.random_seed
        )

    report = PreparationReport(
        documents_read=len(raw.documents),
        skipped=raw.skipped,
        too_short=too_short,
        duplicates=duplicates,
        documents_written=len(documents),
        distribution=_distribution(documents),
    )
    # 6. запис корпусу і маніфесту
    directory = config.dataset_dir(dataset)
    write_documents(directory / DOCUMENTS_FILE, documents)
    write_manifest(directory / MANIFEST_FILE, _manifest(config, dataset, source, raw_dir, report))
    logger.info("%s: записано %d документів", dataset, report.documents_written)
    return report


def _require_raw_files(source: DatasetSource, raw_dir: Path) -> None:
    missing = [raw_dir / name for name in source.raw_files if not (raw_dir / name).is_file()]
    if missing:
        raise DataError(f"Немає оригінальних файлів: {', '.join(map(str, missing))}")


def _distribution(documents: list[Document]) -> dict[str, int]:
    return dict(sorted(Counter(d.label or "—" for d in documents).items()))


def _manifest(
    config: AppConfig,
    dataset: str,
    source: DatasetSource,
    raw_dir: Path,
    report: PreparationReport,
) -> dict[str, Any]:
    directory = config.dataset_dir(dataset)
    return {
        "dataset": dataset,
        "source": source.description,
        "raw_files_sha256": {name: sha256_file(raw_dir / name) for name in source.raw_files},
        "parameters": {
            "min_document_words": config.preparation.min_document_words,
            "random_seed": config.random_seed,
        },
        **asdict(report),
        "documents_sha256": sha256_file(directory / DOCUMENTS_FILE),
    }
