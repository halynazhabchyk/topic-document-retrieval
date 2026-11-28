"""Підготовка наборів даних: data/raw/<набір> → data/datasets/<набір>/documents.jsonl.

Приклади:
    python scripts/prepare_dataset.py                    # усі три набори
    python scripts/prepare_dataset.py --dataset ag_news
"""

from __future__ import annotations

import argparse
import sys

from _common import dataset_argument, selected, setup_logging

from topic_relevance.application.preparation_service import prepare_dataset
from topic_relevance.core.config import load_config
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
            report = prepare_dataset(config, name)
            print(
                f"{name}: прочитано {report.documents_read}, пропущено {len(report.skipped)}, "
                f"коротких {len(report.too_short)}, дублікатів {len(report.duplicates)}, "
                f"записано {report.documents_written}"
            )
    except TopicRelevanceError as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
