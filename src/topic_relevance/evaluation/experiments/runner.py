"""Сценарій «експерименти»: E1–E5 на трьох наборах однією командою → results/."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from topic_relevance.core.config import DATASET_NAMES, AppConfig
from topic_relevance.evaluation.experiments import (
    e1_correctness,
    e2_quality,
    e3_preprocessing,
    e4_confidence,
    e5_scalability,
)
from topic_relevance.evaluation.experiments.context import (
    ExperimentOutput,
    build_context,
    environment,
)
from topic_relevance.evaluation.reference import ReferenceTfIdf
from topic_relevance.evaluation.results import ResultsWriter

logger = logging.getLogger(__name__)

PREPROCESSING_DATASET = "20news"  # E3 — лише на наборі M (рішення 2026-11-15)


def run_all(config: AppConfig, datasets: Sequence[str] = DATASET_NAMES) -> dict[str, Any]:
    tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    summary: dict[str, Any] = {"environment": environment(), "random_seed": config.random_seed}
    evaluation = config.evaluation
    for name in datasets:
        logger.info("%s: побудова індексу та виконання запитів", name)
        context = build_context(config, name)
        reference = ReferenceTfIdf(context.dataset.corpus, context.analyzer)
        outputs = {
            "e1_correctness": e1_correctness.check(context, reference),
            "e2_quality": e2_quality.evaluate(context, evaluation.precision_k),
            "e4_confidence": e4_confidence.evaluate(context, config),
            "e5_scalability": e5_scalability.measure(context, reference, evaluation.timing_repeats),
        }
        if name == PREPROCESSING_DATASET:
            outputs["e3_preprocessing"] = e3_preprocessing.ablation(context, config)
        _collect(name, outputs, tables, summary)
    writer = ResultsWriter(config.paths.results)
    for table_name, rows in sorted(tables.items()):
        writer.table(table_name, rows)
    writer.summary(summary)
    return summary


def _collect(
    name: str,
    outputs: dict[str, ExperimentOutput],
    tables: dict[str, list[dict[str, Any]]],
    summary: dict[str, Any],
) -> None:
    for experiment, output in outputs.items():
        for table_name, rows in output.tables.items():
            tables[table_name].extend(rows)
        summary.setdefault(experiment, {})[name] = output.summary
