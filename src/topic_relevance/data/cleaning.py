"""Спільне очищення корпусу: нормалізація, короткі документи, дублікати, стратифікована вибірка."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

from topic_relevance.core.errors import DataError
from topic_relevance.core.models import Document

_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def word_count(text: str) -> int:
    return len(text.split())


def fingerprint(text: str) -> str:
    canonical = " ".join(text.split()).casefold()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def first_line_title(text: str, fallback: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), fallback)


def normalize_documents(documents: Sequence[Document]) -> list[Document]:
    return [replace(document, text=normalize_text(document.text)) for document in documents]


def drop_short(
    documents: Sequence[Document], min_words: int
) -> tuple[list[Document], tuple[str, ...]]:
    kept = [d for d in documents if word_count(d.text) >= min_words]
    too_short = tuple(d.doc_id for d in documents if word_count(d.text) < min_words)
    return kept, too_short


def deduplicate(
    documents: Sequence[Document],
) -> tuple[list[Document], tuple[tuple[str, str], ...]]:
    first_by_fingerprint: dict[str, str] = {}
    unique: list[Document] = []
    duplicates: list[tuple[str, str]] = []
    for document in documents:
        key = fingerprint(document.text)
        if key in first_by_fingerprint:
            duplicates.append((document.doc_id, first_by_fingerprint[key]))
            continue
        first_by_fingerprint[key] = document.doc_id
        unique.append(document)
    return unique, tuple(duplicates)


def stratified_sample(documents: Sequence[Document], per_topic: int, seed: int) -> list[Document]:
    if per_topic < 1:
        raise ValueError("per_topic має бути >= 1")
    positions_by_topic: dict[str, list[int]] = defaultdict(list)
    for position, document in enumerate(documents):
        positions_by_topic[document.label or ""].append(position)
    rng = random.Random(seed)
    chosen: list[int] = []
    for topic in sorted(positions_by_topic):
        positions = positions_by_topic[topic]
        if len(positions) < per_topic:
            raise DataError(f"У тематиці «{topic}» лише {len(positions)} документів")
        chosen.extend(rng.sample(positions, per_topic))
    return [documents[position] for position in sorted(chosen)]
