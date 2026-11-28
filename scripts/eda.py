"""Розвідувальний аналіз підготовлених наборів даних → results/eda/.

Приклади:
    python scripts/eda.py                    # усі три набори
    python scripts/eda.py --dataset bbc
"""

from __future__ import annotations

import argparse
import sys

from _common import dataset_argument, selected, setup_logging

from topic_relevance.core.config import load_config
from topic_relevance.core.errors import TopicRelevanceError
from topic_relevance.evaluation.eda import run_eda


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    dataset_argument(parser)
    args = parser.parse_args()
    setup_logging()
    try:
        config = load_config()
        summary = run_eda(config, selected(args))
    except TopicRelevanceError as exc:
        print(f"Помилка: {exc}", file=sys.stderr)
        return 1
    for row in summary["datasets"]:
        print(
            f"{row['dataset']}: {row['documents']} документів, {row['topics']} тематик, "
            f"медіана {row['median_words']} слів, словник {row['vocabulary']}, "
            f"щільність {row['density']:.3%}"
        )
    print(f"Результати: {(config.paths.results / 'eda').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
