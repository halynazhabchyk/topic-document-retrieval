"""Конфігурація: ``config/default.toml`` → типізовані незмінні ``dataclass``."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

from topic_relevance.core.errors import ConfigurationError

DEFAULT_CONFIG = Path("config/default.toml")
DATASET_NAMES = ("bbc", "20news", "ag_news")
GENERAL_CALIBRATION = "general"
MIN_COLLECTION_SIZE = 2  # для N = 1 усі IDF = log2(1/1) = 0, і пошук неможливий

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PathSettings:
    datasets: Path
    raw: Path
    indexes: Path
    results: Path


@dataclass(frozen=True, slots=True)
class PreparationSettings:
    min_document_words: int
    max_file_bytes: int
    max_documents: int
    encodings: tuple[str, ...]
    max_source_bytes: int
    ag_news_documents_per_topic: int


@dataclass(frozen=True, slots=True)
class PreprocessingSettings:
    lowercase: bool
    remove_stopwords: bool
    stemming: bool
    min_token_length: int


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    top_k: int
    max_top_k: int
    max_query_chars: int
    explain_terms: int


@dataclass(frozen=True, slots=True)
class ConfidenceSettings:
    high_threshold: float
    medium_threshold: float


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    precision_k: int
    platt_c: float
    timing_repeats: int


@dataclass(frozen=True, slots=True)
class QdrantSettings:
    url: str  # порожньо — Qdrant вимкнено, пошук через власний індекс
    batch_size: int


@dataclass(frozen=True, slots=True)
class UploadSettings:
    max_files: int
    min_documents: int
    max_total_bytes: int
    csv_text_column: str
    csv_title_column: str


@dataclass(frozen=True, slots=True)
class AppConfig:
    random_seed: int
    paths: PathSettings
    active_dataset: str
    dataset_titles: Mapping[str, str]
    preparation: PreparationSettings
    preprocessing: PreprocessingSettings
    retrieval: RetrievalSettings
    confidence: ConfidenceSettings
    evaluation: EvaluationSettings
    upload: UploadSettings
    qdrant: QdrantSettings

    def dataset_dir(self, dataset: str) -> Path:
        return self.paths.datasets / dataset

    def index_dir(self, dataset: str) -> Path:
        return self.paths.indexes / dataset

    def calibration_file(self, dataset: str) -> Path:
        return self.paths.results / "calibration" / f"{dataset}.json"

    def general_calibration_file(self) -> Path:
        return self.calibration_file(GENERAL_CALIBRATION)


def load_config(path: Path = DEFAULT_CONFIG) -> AppConfig:
    if not path.is_file():
        raise ConfigurationError(f"Файл конфігурації не знайдено: {path}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(f"Некоректний TOML у {path}: {exc}") from exc
    try:
        config = _build(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Некоректна конфігурація {path}: {exc}") from exc
    _validate(config)
    return config


def _build(raw: dict[str, Any]) -> AppConfig:
    _expect_keys(
        raw,
        {
            "project",
            "paths",
            "dataset",
            "datasets",
            "preparation",
            "preprocessing",
            "retrieval",
            "confidence",
            "evaluation",
            "upload",
            "qdrant",
        },
        "",
    )
    preparation = dict(raw["preparation"])
    ag_news = preparation.pop("ag_news", {})
    _expect_keys(ag_news, {"documents_per_topic"}, "preparation.ag_news")
    preparation["encodings"] = tuple(preparation["encodings"])
    preparation["ag_news_documents_per_topic"] = ag_news["documents_per_topic"]
    _expect_keys(raw["project"], {"random_seed"}, "project")
    _expect_keys(raw["dataset"], {"active"}, "dataset")
    return AppConfig(
        random_seed=_typed(raw["project"]["random_seed"], int, "project.random_seed"),
        paths=_section(PathSettings, {k: Path(v) for k, v in raw["paths"].items()}, "paths"),
        active_dataset=str(raw["dataset"]["active"]),
        dataset_titles={name: str(sec["title"]) for name, sec in raw["datasets"].items()},
        preparation=_section(PreparationSettings, preparation, "preparation"),
        preprocessing=_section(PreprocessingSettings, raw["preprocessing"], "preprocessing"),
        retrieval=_section(RetrievalSettings, raw["retrieval"], "retrieval"),
        confidence=_section(ConfidenceSettings, raw["confidence"], "confidence"),
        evaluation=_section(EvaluationSettings, raw["evaluation"], "evaluation"),
        upload=_section(UploadSettings, raw["upload"], "upload"),
        qdrant=_section(QdrantSettings, raw["qdrant"], "qdrant"),
    )


def _section(cls: type[T], values: Mapping[str, Any], name: str) -> T:
    allowed = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    _expect_keys(values, set(allowed), name)
    typed = {}
    for key, value in values.items():
        expected = allowed[key].type
        typed[key] = _typed(value, float, f"{name}.{key}") if expected == "float" else value
        if expected in ("int", "bool") and type(value).__name__ != expected:
            raise TypeError(f"{name}.{key}: очікувався {expected}, отримано {type(value).__name__}")
    return cls(**typed)


def _typed(value: Any, kind: type[T], name: str) -> T:
    if kind is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)  # type: ignore[return-value]
    if type(value) is not kind:
        raise TypeError(f"{name}: очікувався {kind.__name__}, отримано {type(value).__name__}")
    return value


def _expect_keys(values: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(values) - allowed
    missing = allowed - set(values)
    if unknown:
        raise ValueError(f"невідомі ключі в [{name}]: {sorted(unknown)}")
    if missing:
        raise ValueError(f"відсутні ключі в [{name}]: {sorted(missing)}")


def _validate(config: AppConfig) -> None:
    checks = {
        "dataset.active має бути одним із " + ", ".join(DATASET_NAMES): config.active_dataset
        in DATASET_NAMES,
        "[datasets] має описувати всі набори": set(config.dataset_titles) == set(DATASET_NAMES),
        "preparation: усі ліміти мають бути > 0": min(
            config.preparation.min_document_words,
            config.preparation.max_file_bytes,
            config.preparation.max_documents,
            config.preparation.ag_news_documents_per_topic,
        )
        > 0,
        "preprocessing.min_token_length має бути в [1, 10]": 1
        <= config.preprocessing.min_token_length
        <= 10,
        "retrieval: 1 <= top_k <= max_top_k": 1
        <= config.retrieval.top_k
        <= config.retrieval.max_top_k,
        "retrieval: max_query_chars, explain_terms > 0": config.retrieval.max_query_chars > 0
        and config.retrieval.explain_terms > 0,
        "confidence: 0 < medium_threshold < high_threshold <= 1": 0
        < config.confidence.medium_threshold
        < config.confidence.high_threshold
        <= 1,
        "evaluation: precision_k, timing_repeats, platt_c мають бути > 0": min(
            config.evaluation.precision_k,
            config.evaluation.timing_repeats,
            config.evaluation.platt_c,
        )
        > 0,
        "upload: max_files >= 1, min_documents >= 2, max_total_bytes > 0": config.upload.max_files
        >= 1
        and config.upload.min_documents >= MIN_COLLECTION_SIZE
        and config.upload.max_total_bytes > 0,
        "qdrant: batch_size > 0": config.qdrant.batch_size > 0,
        "upload: назви стовпців CSV не мають бути порожніми": bool(
            config.upload.csv_text_column.strip() and config.upload.csv_title_column.strip()
        ),
    }
    failed = [message for message, ok in checks.items() if not ok]
    if failed:
        raise ConfigurationError("Некоректна конфігурація: " + "; ".join(failed))
