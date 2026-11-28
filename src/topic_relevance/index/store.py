"""Збереження та завантаження інвертованого індексу (JSON + NPZ, без pickle)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from topic_relevance.core.errors import DataError
from topic_relevance.index.inverted_index import DocumentMeta, InvertedIndex

ARRAYS_FILE = "index_arrays.npz"
META_FILE = "index_meta.json"
_ARRAY_NAMES = ("offsets", "doc_positions", "weights", "idf", "doc_norms")


def save_index(index: InvertedIndex, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / ARRAYS_FILE, **index.arrays)  # type: ignore[arg-type]
    meta = {
        "terms": list(index.terms),
        "documents": [[m.doc_id, m.title, m.label] for m in index.documents],
    }
    (directory / META_FILE).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_index(directory: Path) -> InvertedIndex:
    arrays_path, meta_path = directory / ARRAYS_FILE, directory / META_FILE
    if not arrays_path.is_file() or not meta_path.is_file():
        raise DataError(f"Індекс не знайдено в {directory}. Запустіть scripts/build_index.py")
    try:
        with np.load(arrays_path, allow_pickle=False) as data:
            arrays = {name: np.asarray(data[name]) for name in _ARRAY_NAMES}
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        documents = [
            DocumentMeta(str(d), str(t), None if lb is None else str(lb))
            for d, t, lb in meta["documents"]
        ]
        return InvertedIndex(meta["terms"], documents=documents, **arrays)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise DataError(f"Пошкоджений індекс у {directory}: {exc}") from exc


def index_size_bytes(directory: Path) -> int:
    return sum((directory / name).stat().st_size for name in (ARRAYS_FILE, META_FILE))
