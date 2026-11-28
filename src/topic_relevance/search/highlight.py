"""Підсвічування в тексті документа слів, що відповідають термам запиту."""

from __future__ import annotations

from collections.abc import Collection

from topic_relevance.core.models import TextSegment
from topic_relevance.text.analyzer import WORD_PATTERN, Analyzer


def highlight(text: str, terms: Collection[str], analyzer: Analyzer) -> tuple[TextSegment, ...]:
    segments: list[TextSegment] = []
    cache: dict[str, bool] = {}
    position = 0
    for match in WORD_PATTERN.finditer(text):
        word = match.group(0)
        if word not in cache:
            cache[word] = any(term in terms for term in analyzer.analyze(word))
        if cache[word]:
            if match.start() > position:
                segments.append(TextSegment(text[position : match.start()], highlighted=False))
            segments.append(TextSegment(word, highlighted=True))
            position = match.end()
    if position < len(text):
        segments.append(TextSegment(text[position:], highlighted=False))
    return tuple(segments)
