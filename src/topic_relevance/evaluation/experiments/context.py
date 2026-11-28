"""Спільний контекст експериментів: набір, індекс і результати запитів (обчислюються один раз)."""

from __future__ import annotations

import ctypes
import platform
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sklearn

from topic_relevance.application.factory import make_analyzer, make_searcher
from topic_relevance.application.indexing_service import build_dataset_index, run_split
from topic_relevance.core.config import AppConfig
from topic_relevance.data.corpus import TEST, TRAIN
from topic_relevance.data.datasets import LoadedDataset, load_dataset
from topic_relevance.evaluation.relevance import QueryRun
from topic_relevance.index.inverted_index import InvertedIndex
from topic_relevance.search.searcher import Searcher
from topic_relevance.text.analyzer import Analyzer


@dataclass(frozen=True, slots=True)
class ExperimentOutput:
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DatasetContext:
    dataset: LoadedDataset
    analyzer: Analyzer
    index: InvertedIndex
    searcher: Searcher
    train_runs: list[QueryRun]
    test_runs: list[QueryRun]


def build_context(config: AppConfig, name: str) -> DatasetContext:
    dataset = load_dataset(config, name)
    index = build_dataset_index(dataset, config)
    searcher = make_searcher(config, index)
    return DatasetContext(
        dataset=dataset,
        analyzer=make_analyzer(config.preprocessing),
        index=index,
        searcher=searcher,
        train_runs=run_split(dataset, searcher, TRAIN),
        test_runs=run_split(dataset, searcher, TEST),
    )


def environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "ram_gb": _total_ram_gb(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }


class _MemoryStatus(ctypes.Structure):
    _fields_ = [  # noqa: RUF012 — формат структури Windows API
        ("length", ctypes.c_ulong),
        ("memory_load", ctypes.c_ulong),
        ("total_phys", ctypes.c_ulonglong),
        ("avail_phys", ctypes.c_ulonglong),
        ("total_page_file", ctypes.c_ulonglong),
        ("avail_page_file", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong),
        ("avail_virtual", ctypes.c_ulonglong),
        ("avail_extended_virtual", ctypes.c_ulonglong),
    ]


def _total_ram_gb() -> float | None:
    if sys.platform != "win32":
        return None
    status = _MemoryStatus()
    status.length = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    total_bytes = int(status.total_phys)
    return round(total_bytes / 2**30, 1)
