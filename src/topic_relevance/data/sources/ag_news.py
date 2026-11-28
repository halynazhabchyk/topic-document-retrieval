"""AG News (Zhang, Zhao, LeCun, 2015): ``train.csv``, ``test.csv`` (клас, заголовок, анотація)."""

from __future__ import annotations

import csv
import html
import io
import re
from pathlib import Path

from topic_relevance.core.config import PreparationSettings
from topic_relevance.core.errors import DataError
from topic_relevance.core.models import Document
from topic_relevance.data.files import SafeTextReader
from topic_relevance.data.sources.base import DatasetSource, SourceReadResult

_SPLITS = ("train", "test")
_CLASSES_FILE = "classes.txt"
_SPACED_APOSTROPHE = re.compile(r" #39;(?=\w)")  # артефакт оригіналу: «aren #39;t»
_ENTITY_NUMERIC = re.compile(r"(?<!&)#(\d+);")
_ENTITY_NAMED = re.compile(r"(?<!&)\b(quot|amp|lt|gt|nbsp|apos);")
_TAG = re.compile(r"<[^>]{0,200}>")
_TRAILING_SOURCE = re.compile(r"\s*\([^()]{1,40}\)\s*$")
_DATELINE = re.compile(r"^[A-Z][A-Za-z .,'/-]{0,40}\([^()]{1,30}\)\s*-+\s*")
_SOURCE_PREFIX = re.compile(r"^[A-Za-z0-9.&' ]{2,30}\s-+\s")
_FIELDS = 3


def read(raw_dir: Path, reader: SafeTextReader, settings: PreparationSettings) -> SourceReadResult:
    classes = _classes(raw_dir, reader, settings.max_source_bytes)
    documents: list[Document] = []
    skipped: list[tuple[str, str]] = []
    for split in _SPLITS:
        text = reader.read(raw_dir / f"{split}.csv", settings.max_source_bytes)
        for number, row in enumerate(csv.reader(io.StringIO(text)), start=1):
            doc_id = f"{split}/{number}"
            try:
                documents.append(_document(doc_id, row, classes))
            except (DataError, ValueError, IndexError) as exc:
                skipped.append((doc_id, str(exc)))
    return SourceReadResult(tuple(documents), tuple(skipped))


def _classes(raw_dir: Path, reader: SafeTextReader, max_bytes: int) -> dict[str, str]:
    text = reader.read(raw_dir / _CLASSES_FILE, max_bytes)
    names = [line.strip() for line in text.splitlines() if line.strip()]
    return {str(i): name for i, name in enumerate(names, start=1)}


def _document(doc_id: str, row: list[str], classes: dict[str, str]) -> Document:
    if len(row) != _FIELDS:
        raise ValueError(f"очікувалося {_FIELDS} поля, отримано {len(row)}")
    label = classes.get(row[0])
    if label is None:
        raise DataError(f"невідомий клас «{row[0]}»")
    title = clean_title(row[1])
    return Document(
        doc_id=doc_id, title=title, text=f"{title}\n\n{clean_description(row[2])}", label=label
    )


def clean_markup(text: str) -> str:
    text = _SPACED_APOSTROPHE.sub("#39;", text)
    text = _ENTITY_NAMED.sub(r"&\1;", _ENTITY_NUMERIC.sub(r"&#\1;", text))
    text = _TAG.sub(" ", html.unescape(text))
    return " ".join(text.replace("\\", " ").split())


def clean_title(title: str) -> str:
    return _TRAILING_SOURCE.sub("", clean_markup(title)).strip()


def clean_description(description: str) -> str:
    text = clean_markup(description)
    stripped = _DATELINE.sub("", text)
    return stripped if stripped != text else _SOURCE_PREFIX.sub("", text)


SOURCE = DatasetSource(
    description="AG News (X. Zhang, J. Zhao, Y. LeCun, NIPS 2015), 4 тематики, 2004–2005 рр.",
    raw_files=(*(f"{split}.csv" for split in _SPLITS), _CLASSES_FILE),
    read=read,
)
