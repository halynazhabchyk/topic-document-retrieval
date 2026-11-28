"""Джерела наборів даних: формат оригіналу і специфічне (лише необхідне) очищення."""

from __future__ import annotations

from topic_relevance.data.sources import ag_news, bbc, newsgroups
from topic_relevance.data.sources.base import DatasetSource

SOURCES: dict[str, DatasetSource] = {
    "bbc": bbc.SOURCE,
    "20news": newsgroups.SOURCE,
    "ag_news": ag_news.SOURCE,
}
