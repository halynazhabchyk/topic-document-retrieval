"""E4. Достовірність: Платт на train → точність за рівнями і показник Браєра на test."""

from __future__ import annotations

from typing import Any

from topic_relevance.core.config import AppConfig
from topic_relevance.evaluation.experiments.context import DatasetContext, ExperimentOutput
from topic_relevance.evaluation.metrics import brier_score, precision_by_level, probabilities
from topic_relevance.evaluation.platt import calibration_pairs, fit_platt, save_calibration
from topic_relevance.search.confidence import ConfidenceLevels, IdentityConfidence


def evaluate(context: DatasetContext, config: AppConfig) -> ExperimentOutput:
    name = context.dataset.name
    model = fit_platt(context.train_runs, config.evaluation.platt_c)
    save_calibration(config.calibration_file(name), model, name)
    scores, labels = calibration_pairs(context.test_runs)
    platt = probabilities(model, scores)
    levels = ConfidenceLevels(config.confidence.high_threshold, config.confidence.medium_threshold)
    summary: dict[str, Any] = {
        "dataset": name,
        "a": model.a,
        "b": model.b,
        "test_pairs": len(scores),
        "brier_platt": brier_score(platt, labels),
        "brier_similarity": brier_score(probabilities(IdentityConfidence(), scores), labels),
    }
    by_level = [
        {
            "dataset": name,
            "level": item.level.value,
            "precision": item.precision,
            "count": item.count,
        }
        for item in precision_by_level(platt, labels, levels)
    ]
    return ExperimentOutput(
        tables={"e4_confidence": [summary], "e4_levels": by_level},
        summary={**summary, "levels": by_level},
    )
