"""Запис результатів експериментів: таблиці CSV і зведений ``results.json``."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

TABLES_DIR = "tables"
RESULTS_FILE = "results.json"


class ResultsWriter:
    def __init__(self, root: Path) -> None:
        self._root = root
        (root / TABLES_DIR).mkdir(parents=True, exist_ok=True)

    def table(self, name: str, rows: Sequence[Mapping[str, Any]]) -> Path:
        path = self._root / TABLES_DIR / f"{name}.csv"
        pd.DataFrame(list(rows)).to_csv(path, index=False, encoding="utf-8")
        return path

    def summary(self, payload: Mapping[str, Any]) -> Path:
        path = self._root / RESULTS_FILE
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        return path
