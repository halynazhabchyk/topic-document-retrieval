"""Метрики: P@k і AP для ранжування; показник Браєра і точність за рівнями для достовірності."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from topic_relevance.core.models import ConfidenceLevel
from topic_relevance.search.confidence import ConfidenceLevels, ConfidenceModel

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def ranked_relevance(scores: FloatArray, relevant: BoolArray) -> npt.NDArray[np.int8]:
    order = np.argsort(-scores, kind="stable")
    return (relevant[order] & (scores[order] > 0)).astype(np.int8)


def precision_at_k(scores: FloatArray, relevant: BoolArray, k: int) -> float:
    if k <= 0:
        raise ValueError("k має бути > 0")
    return float(ranked_relevance(scores, relevant)[:k].sum()) / k


def average_precision(scores: FloatArray, relevant: BoolArray) -> float:
    total = int(relevant.sum())
    if total == 0:
        return 0.0
    rel = ranked_relevance(scores, relevant)
    precision = np.cumsum(rel) / np.arange(1, len(rel) + 1)
    return float(np.sum(precision * rel) / total)


def probabilities(model: ConfidenceModel, scores: np.ndarray) -> np.ndarray:
    return model.probabilities(np.asarray(scores, dtype=np.float64))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((probs - labels.astype(np.float64)) ** 2))


@dataclass(frozen=True, slots=True)
class LevelPrecision:
    level: ConfidenceLevel
    precision: float
    count: int


def precision_by_level(
    probs: np.ndarray, labels: np.ndarray, levels: ConfidenceLevels
) -> list[LevelPrecision]:
    assigned = [levels.level(float(p)) for p in probs]
    return [_level_precision(level, assigned, labels) for level in ConfidenceLevel]


def _level_precision(
    level: ConfidenceLevel, assigned: Sequence[ConfidenceLevel], labels: np.ndarray
) -> LevelPrecision:
    mask = np.fromiter((a == level for a in assigned), bool, len(assigned))
    count = int(mask.sum())
    return LevelPrecision(level, float(labels[mask].mean()) if count else float("nan"), count)
