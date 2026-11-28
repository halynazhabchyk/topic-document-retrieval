"""Спільне для джерел: результат читання і опис джерела (файли оригіналу + функція читання)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from topic_relevance.core.config import PreparationSettings
from topic_relevance.core.models import Document
from topic_relevance.data.files import SafeTextReader


@dataclass(frozen=True, slots=True)
class SourceReadResult:
    documents: tuple[Document, ...]
    skipped: tuple[tuple[str, str], ...] = field(default_factory=tuple)


ReadFunction = Callable[[Path, SafeTextReader, PreparationSettings], SourceReadResult]


@dataclass(frozen=True, slots=True)
class DatasetSource:
    description: str
    raw_files: tuple[str, ...]
    read: ReadFunction
