"""Файли набору даних: documents.jsonl (корпус), queries.json (запити), manifest.json (паспорт)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from topic_relevance.core.errors import DataError, EmptyCorpusError, EvaluationDataError
from topic_relevance.core.models import Corpus, Document, Query

logger = logging.getLogger(__name__)

DOCUMENTS_FILE = "documents.jsonl"
_REQUIRED_FIELDS = ("doc_id", "title", "text")


def write_documents(path: Path, documents: Iterable[Document]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for document in documents:
            record = {
                "doc_id": document.doc_id,
                "title": document.title,
                "text": document.text,
                "label": document.label,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_documents(path: Path, max_documents: int) -> Corpus:
    if not path.is_file():
        raise DataError(f"Файл колекції не знайдено: {path}. Запустіть scripts/prepare_dataset.py")
    documents: list[Document] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if len(documents) >= max_documents:
                raise DataError(f"У {path.name} більше {max_documents} документів")
            document = _parse_line(line, line_number)
            if document is not None:
                documents.append(document)
    if not documents:
        raise EmptyCorpusError(f"У {path} немає жодного коректного документа")
    return Corpus(documents)


def _parse_line(line: str, line_number: int) -> Document | None:
    if not line.strip():
        return None
    try:
        record = json.loads(line)
        if not all(isinstance(record.get(key), str) for key in _REQUIRED_FIELDS):
            raise ValueError("відсутні або некоректні обов'язкові поля")
        label = record.get("label")
        if label is not None and not isinstance(label, str):
            raise ValueError("label має бути рядком або null")
    except (json.JSONDecodeError, ValueError, AttributeError) as exc:
        logger.warning("Пропущено рядок %d: %s", line_number, exc)
        return None
    return Document(record["doc_id"], record["title"], record["text"], label)


QUERIES_FILE = "queries.json"
TRAIN, TEST = "train", "test"
_SPLITS = frozenset({TRAIN, TEST})
_MAX_BYTES = 1_048_576


def read_queries(path: Path) -> tuple[Query, ...]:
    if not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise EvaluationDataError(f"Файл запитів відсутній або завеликий: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        queries = tuple(_parse(raw) for raw in payload["queries"])
    except (KeyError, TypeError, ValueError) as exc:
        raise EvaluationDataError(f"Некоректний файл запитів {path}: {exc}") from exc
    ids = [q.query_id for q in queries]
    if len(ids) != len(set(ids)):
        raise EvaluationDataError(f"Ідентифікатори запитів у {path} мають бути унікальними")
    return queries


def _parse(raw: dict[str, Any]) -> Query:
    split = str(raw["split"])
    topics = tuple(str(topic) for topic in raw["topics"])
    if split not in _SPLITS:
        raise ValueError(f"невідомий split «{split}» у запиті {raw['id']}")
    if not topics:
        raise ValueError(f"порожній список topics у запиті {raw['id']}")
    return Query(str(raw["id"]), str(raw["text"]), topics, str(raw["kind"]), split)


MANIFEST_FILE = "manifest.json"
_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
