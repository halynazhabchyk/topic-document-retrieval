"""Безпечне читання файлів з диска."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Sequence
from pathlib import Path

from topic_relevance.core.errors import DataError, DecodingError, FileRejectedError, UnsafePathError

logger = logging.getLogger(__name__)

_BOM = "﻿"
_NUL = b"\x00"


class SafePathResolver:
    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            raise DataError(f"Тека не існує: {root}")
        self._root = root.resolve(strict=True)

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self, candidate: Path) -> Path:
        path = candidate if candidate.is_absolute() else self._root / candidate
        if path.is_symlink():
            raise UnsafePathError(f"Символьні посилання заборонені: {candidate}")
        resolved = path.resolve(strict=False)
        if not resolved.is_relative_to(self._root):
            raise UnsafePathError(f"Шлях виходить за межі дозволеної теки: {candidate}")
        return resolved

    def iter_files(self, suffixes: Sequence[str] = ()) -> Iterator[Path]:
        for dirpath, dirnames, filenames in os.walk(self._root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for name in sorted(filenames):
                path = Path(dirpath) / name
                if name.startswith(".") or path.is_symlink():
                    continue
                if not suffixes or path.suffix.lower() in suffixes:
                    yield path


class SafeTextReader:
    def __init__(self, encodings: Sequence[str]) -> None:
        if not encodings:
            raise ValueError("Потрібне хоча б одне кодування")
        self._encodings = tuple(encodings)

    def read(self, path: Path, max_bytes: int) -> str:
        size = path.stat().st_size
        if size > max_bytes:
            raise FileRejectedError(f"{path.name}: {size} bytes > limit of {max_bytes}")
        with path.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
        return self.decode(raw, path.name, max_bytes)

    def decode(self, raw: bytes, name: str, max_bytes: int) -> str:
        if len(raw) > max_bytes:
            raise FileRejectedError(f"{name}: {len(raw)} bytes > limit of {max_bytes}")
        if _NUL in raw:
            raise FileRejectedError(f"{name}: looks like a binary file")
        return self._decode(raw, name)

    def _decode(self, raw: bytes, name: str) -> str:
        for encoding in self._encodings:
            try:
                text = raw.decode(encoding, errors="strict")
            except UnicodeDecodeError:
                continue
            if encoding != self._encodings[0]:
                logger.debug("Файл %s декодовано резервним кодуванням %s", name, encoding)
            return text.lstrip(_BOM)
        raise DecodingError(f"{name}: could not decode ({', '.join(self._encodings)})")
