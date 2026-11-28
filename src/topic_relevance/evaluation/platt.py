"""Калібрування Платта: логістична регресія scikit-learn навчається й рахує ймовірність."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from topic_relevance.core.errors import DataError, EvaluationDataError
from topic_relevance.evaluation.relevance import QueryRun
from topic_relevance.index.inverted_index import FloatArray

_MAX_ITERATIONS = 1000
_CLASSES = np.array([0, 1])


class PlattConfidence:
    def __init__(self, a: float, b: float) -> None:
        if not (math.isfinite(a) and math.isfinite(b)) or a < 0:
            raise ValueError("Параметри Платта мають бути скінченними, a >= 0")
        # Модель відновлюється з двох збережених параметрів — без pickle.
        self._model = LogisticRegression()
        self._model.coef_ = np.array([[a]])
        self._model.intercept_ = np.array([b])
        self._model.classes_ = _CLASSES
        self._model.n_features_in_ = 1

    @property
    def a(self) -> float:
        return float(self._model.coef_[0][0])

    @property
    def b(self) -> float:
        return float(self._model.intercept_[0])

    @property
    def calibrated(self) -> bool:
        return True

    def probabilities(self, scores: FloatArray) -> FloatArray:
        features = np.asarray(scores, dtype=np.float64).reshape(-1, 1)
        # Жодного знайденого документа: scikit-learn не приймає порожній масив.
        if features.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        result: FloatArray = self._model.predict_proba(features)[:, 1]
        return result


def fit_platt(runs: Sequence[QueryRun], regularization_c: float) -> PlattConfidence:
    scores, labels = calibration_pairs(runs)
    if len(np.unique(labels)) < 2:
        raise EvaluationDataError(
            "Для калібрування потрібні і релевантні, і нерелевантні документи"
        )
    model = LogisticRegression(C=regularization_c, max_iter=_MAX_ITERATIONS)
    model.fit(scores.reshape(-1, 1), labels)
    return PlattConfidence(a=max(0.0, float(model.coef_[0][0])), b=float(model.intercept_[0]))


def calibration_pairs(runs: Sequence[QueryRun]) -> tuple[np.ndarray, np.ndarray]:
    # Документи з нульовою схожістю пошук не знаходить, тому вони в навчання не входять.
    scores = np.concatenate([run.scores for run in runs]) if runs else np.zeros(0)
    labels = np.concatenate([run.relevant for run in runs]) if runs else np.zeros(0, bool)
    found = scores > 0
    return scores[found], labels[found].astype(np.int64)


def save_calibration(path: Path, model: PlattConfidence, dataset: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": dataset, "a": model.a, "b": model.b}
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def load_calibration(path: Path, dataset: str) -> PlattConfidence | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = PlattConfidence(float(payload["a"]), float(payload["b"]))
        saved_for = str(payload["dataset"])
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise DataError(f"Пошкоджений файл калібрування {path}: {exc}") from exc
    if saved_for != dataset:
        raise DataError(f"Калібрування {path} створено для набору «{saved_for}», а не «{dataset}»")
    return model
