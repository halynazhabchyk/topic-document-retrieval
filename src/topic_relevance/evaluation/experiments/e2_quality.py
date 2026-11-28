"""E2. Якість ранжування на test-запитах: P@10 і MAP."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import mean
from typing import Any

from topic_relevance.evaluation.experiments.context import DatasetContext, ExperimentOutput
from topic_relevance.evaluation.relevance import QueryRun, query_metrics

METRICS = ("p_at_k", "average_precision")


def per_query_rows(
    dataset: str, runs: Sequence[QueryRun], precision_k: int
) -> list[dict[str, Any]]:
    return [
        {
            "dataset": dataset,
            "query_id": run.query.query_id,
            "query": run.query.text,
            "topics": "|".join(run.query.topics),
            "split": run.query.split,
            **query_metrics(run, precision_k),
        }
        for run in runs
    ]


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {"queries": len(rows), **{m: mean(float(r[m]) for r in rows) for m in METRICS}}


def evaluate(context: DatasetContext, precision_k: int) -> ExperimentOutput:
    name = context.dataset.name
    rows = per_query_rows(name, context.test_runs, precision_k)
    summary = {"dataset": name, **summarize(rows)}
    return ExperimentOutput(tables={"e2_per_query": rows, "e2_summary": [summary]}, summary=summary)
