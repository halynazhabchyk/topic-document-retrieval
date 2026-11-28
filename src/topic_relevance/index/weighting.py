"""Формули зважування термів (методичні вимоги, Тема 1)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt


def max_normalized_tf(counts: Mapping[str, int]) -> dict[str, float]:
    if not counts:
        return {}
    max_count = max(counts.values())
    return {term: count / max_count for term, count in counts.items()}


def log2_idf(
    document_frequency: npt.NDArray[np.int64], n_documents: int
) -> npt.NDArray[np.float64]:
    df = np.asarray(document_frequency, dtype=np.float64)
    if n_documents <= 0 or np.any(df < 1) or np.any(df > n_documents):
        raise ValueError("Некоректні документні частоти")
    return np.log2(n_documents / df)
