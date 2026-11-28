"""Вимірювання часу для експериментів: медіана кількох повторів."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from functools import partial

import numpy as np

from topic_relevance.search.query import QueryVector

_MS = 1000


def median_seconds(action: Callable[[], object], repeats: int) -> float:
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def query_ms(
    score: Callable[[QueryVector], np.ndarray], queries: Sequence[QueryVector], repeats: int
) -> float:
    per_query = [median_seconds(partial(score, query), repeats) * _MS for query in queries]
    return statistics.median(per_query)
