"""Колекція, завантажена користувачем в інтерфейсі (.txt, .zip, .csv) → перевірена колекція."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import PurePath

from topic_relevance.core.config import AppConfig
from topic_relevance.core.errors import DataError
from topic_relevance.core.models import Corpus, Document
from topic_relevance.data.cleaning import (
    deduplicate,
    drop_short,
    first_line_title,
    normalize_documents,
)
from topic_relevance.data.upload_files import READERS, UploadedFile, UploadedText

SUPPORTED = ", ".join(sorted(READERS))

__all__ = ["UploadReport", "UploadedFile", "corpus_from_upload", "upload_fingerprint"]

_FINGERPRINT_CHARS = 16


@dataclass(frozen=True, slots=True)
class UploadReport:
    accepted: int
    skipped: tuple[tuple[str, str], ...]


def corpus_from_upload(
    config: AppConfig, files: Sequence[UploadedFile]
) -> tuple[Corpus, UploadReport]:
    _check_totals(config, files)
    texts, skipped = _read_all(config, files)
    if len(texts) > config.upload.max_files:
        raise DataError(f"Too many documents: {len(texts)} (maximum {config.upload.max_files})")
    documents = normalize_documents(_documents(texts))
    documents, too_short = drop_short(documents, config.preparation.min_document_words)
    documents, duplicates = deduplicate(documents)
    rejected = (
        *skipped,
        *((doc_id, "document is too short") for doc_id in too_short),
        *((doc_id, f"duplicate of {kept}") for doc_id, kept in duplicates),
    )
    if len(documents) < config.upload.min_documents:
        raise DataError(
            f"At least {config.upload.min_documents} usable documents are required, "
            f"got {len(documents)}"
        )
    return Corpus(documents), UploadReport(len(documents), tuple(rejected))


def upload_fingerprint(files: Sequence[UploadedFile]) -> str:
    digest = hashlib.sha256()
    for file in sorted(files, key=lambda f: f.name):
        digest.update(file.name.encode("utf-8") + b"\0" + hashlib.sha256(file.content).digest())
    return digest.hexdigest()[:_FINGERPRINT_CHARS]


def _check_totals(config: AppConfig, files: Sequence[UploadedFile]) -> None:
    if len(files) > config.upload.max_files:
        raise DataError(f"Too many files: {len(files)} (maximum {config.upload.max_files})")
    if sum(len(f.content) for f in files) > config.upload.max_total_bytes:
        raise DataError("The total size of the files is too large")


def _read_all(
    config: AppConfig, files: Sequence[UploadedFile]
) -> tuple[list[UploadedText], list[tuple[str, str]]]:
    texts: list[UploadedText] = []
    skipped: list[tuple[str, str]] = []
    for file in files:
        name = PurePath(file.name).name  # лише ім'я, без шляхів з браузера
        read = READERS.get(PurePath(name).suffix.lower())
        if read is None:
            skipped.append((name, f"supported formats: {SUPPORTED}"))
            continue
        try:
            result = read(replace(file, name=name), config)
        except DataError as exc:
            skipped.append((name, str(exc)))
            continue
        texts.extend(result.texts)
        skipped.extend(result.skipped)
    return texts, skipped


def _documents(texts: Sequence[UploadedText]) -> tuple[Document, ...]:
    used: set[str] = set()
    documents = []
    for item in texts:
        doc_id = _unique(item.name, used)
        title = item.title or first_line_title(item.text, doc_id)
        documents.append(Document(doc_id, title, item.text, label=None))
    return tuple(documents)


def _unique(name: str, used: set[str]) -> str:
    candidate, number = name, 1
    while candidate in used:
        number += 1
        candidate = f"{name} ({number})"
    used.add(candidate)
    return candidate
