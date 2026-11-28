"""Відтворення всіх експериментів курсової роботи однією командою → results/.

Приклад:
    python scripts/run_experiments.py
"""

from __future__ import annotations

import argparse
import sys

from _common import dataset_argument, selected, setup_logging

from topic_relevance.core.config import load_config
from topic_relevance.core.errors import TopicRelevanceError
from topic_relevance.evaluation.experiments.runner import run_all


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    dataset_argument(parser)
    args = parser.parse_args()
    setup_logging()
    try:
        config = load_config()
        summary = run_all(config, selected(args))
    except TopicRelevanceError as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1
    for name, row in summary["e2_quality"].items():
        print(
            f"{name}: P@10 = {row['p_at_k']:.3f}, MAP = {row['average_precision']:.3f} "
            f"({row['queries']} test-запитів)"
        )
    print(f"Результати: {config.paths.results.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
