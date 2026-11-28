"""Побудова індексу і калібрування Платта: documents.jsonl → data/indexes/<набір>/.

Приклади:
    python scripts/build_index.py                 # усі три набори + загальне калібрування
    python scripts/build_index.py --dataset bbc   # лише набір для UI
"""

from __future__ import annotations

import argparse
import sys

from _common import dataset_argument, selected, setup_logging

from topic_relevance.application.indexing_service import (
    build_and_calibrate,
    build_general_calibration,
)
from topic_relevance.core.config import DATASET_NAMES, load_config
from topic_relevance.core.errors import TopicRelevanceError


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    dataset_argument(parser)
    args = parser.parse_args()
    setup_logging()
    try:
        config = load_config()
        for name in selected(args):
            summary = build_and_calibrate(config, name)
            print(
                f"{name}: документів {summary.documents}, термів {summary.vocabulary}, "
                f"ненульових ваг {summary.postings}; Платт a = {summary.calibration.a:.3f}, "
                f"b = {summary.calibration.b:.3f}"
            )
        if set(selected(args)) == set(DATASET_NAMES):
            general = build_general_calibration(config, DATASET_NAMES)
            print(
                f"загальне калібрування (колекція користувача): a = {general.a:.3f}, "
                f"b = {general.b:.3f}"
            )
    except TopicRelevanceError as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
