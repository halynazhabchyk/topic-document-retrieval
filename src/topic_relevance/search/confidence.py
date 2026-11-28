"""Достовірність: спільний контракт моделей, режим без калібрування, рівні достовірності."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from topic_relevance.core.models import ConfidenceLevel
from topic_relevance.index.inverted_index import FloatArray


class ConfidenceModel(Protocol):
    @property
    def calibrated(self) -> bool: ...

    def probabilities(self, scores: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...


class IdentityConfidence:
    @property
    def calibrated(self) -> bool:
        return False

    def probabilities(self, scores: FloatArray) -> FloatArray:
        return np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class ConfidenceLevels:
    high: float
    medium: float

    def __post_init__(self) -> None:
        if not 0.0 < self.medium < self.high <= 1.0:
            raise ValueError("Має виконуватися 0 < medium < high <= 1")

    def level(self, probability: float) -> ConfidenceLevel:
        if probability >= self.high:
            return ConfidenceLevel.HIGH
        if probability >= self.medium:
            return ConfidenceLevel.MEDIUM
        return ConfidenceLevel.LOW
