"""Спільне для скриптів: налаштування логування і вибір наборів з командного рядка."""

from __future__ import annotations

import argparse
import logging

from topic_relevance.core.config import DATASET_NAMES


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def dataset_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        choices=DATASET_NAMES,
        action="append",
        help="набір даних (можна кілька разів; за замовчуванням — усі)",
    )


def selected(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(args.dataset) if args.dataset else DATASET_NAMES
