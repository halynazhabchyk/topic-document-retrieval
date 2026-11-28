"""Формати колекції користувача: окремі файли .txt, архів .zip, таблиця .csv."""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from topic_relevance.core.config import AppConfig
from topic_relevance.core.errors import DataError, FileRejectedError
from topic_relevance.data.files import SafeTextReader

TEXT_SUFFIX = ".txt"


@dataclass(frozen=True, slots=True)
class UploadedFile:
    name: str
    content: bytes


@dataclass(frozen=True, slots=True)
class UploadedText:
    name: str
    text: str
    title: str | None = None


@dataclass
class FormatResult:
    texts: list[UploadedText] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


def _reader(config: AppConfig) -> SafeTextReader:
    return SafeTextReader(config.preparation.encodings)


def read_txt(file: UploadedFile, config: AppConfig) -> FormatResult:
    text = _reader(config).decode(file.content, file.name, config.preparation.max_file_bytes)
    return FormatResult([UploadedText(file.name, text)])


def read_zip(file: UploadedFile, config: AppConfig) -> FormatResult:
    try:
        archive = zipfile.ZipFile(io.BytesIO(file.content))
    except zipfile.BadZipFile as exc:
        raise FileRejectedError(f"{file.name}: corrupted archive") from exc
    with archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        _check_archive(file.name, members, config)
        result = FormatResult()
        for member in members:
            label = f"{file.name}/{safe_member_path(member.filename)}"
            try:
                result.texts.append(
                    UploadedText(label, _read_member(archive, member, label, config))
                )
            except (DataError, RuntimeError, NotImplementedError, zipfile.BadZipFile) as exc:
                result.skipped.append((label, str(exc)))
    return result


def safe_member_path(filename: str) -> str:
    parts = [
        part
        for part in PurePosixPath(filename.replace("\\", "/")).parts
        if part not in ("..", ".", "/")
    ]
    return "/".join(parts)


def _check_archive(name: str, members: list[zipfile.ZipInfo], config: AppConfig) -> None:
    if len(members) > config.upload.max_files:
        raise DataError(f"{name}: too many files in the archive ({len(members)})")
    if sum(m.file_size for m in members) > config.upload.max_total_bytes:
        raise DataError(f"{name}: too large after unpacking")


def _read_member(
    archive: zipfile.ZipFile, member: zipfile.ZipInfo, label: str, config: AppConfig
) -> str:
    if PurePosixPath(member.filename).suffix.lower() != TEXT_SUFFIX:
        raise FileRejectedError(f"only {TEXT_SUFFIX} files are supported")
    if member.file_size > config.preparation.max_file_bytes:
        raise FileRejectedError(
            f"{member.file_size} bytes > limit of {config.preparation.max_file_bytes}"
        )
    with archive.open(member) as handle:
        raw = handle.read(config.preparation.max_file_bytes + 1)
    return _reader(config).decode(raw, label, config.preparation.max_file_bytes)


def read_csv(file: UploadedFile, config: AppConfig) -> FormatResult:
    text = _reader(config).decode(file.content, file.name, config.upload.max_total_bytes)
    try:
        rows = csv.DictReader(io.StringIO(text))
        columns = {name.strip().lower(): name for name in rows.fieldnames or []}
        if config.upload.csv_text_column not in columns:
            raise DataError(f'{file.name}: no "{config.upload.csv_text_column}" column')
        return _csv_rows(file.name, rows, columns, config)
    except csv.Error as exc:
        raise DataError(f"{file.name}: invalid CSV ({exc})") from exc


def _csv_rows(
    name: str, rows: csv.DictReader[str], columns: dict[str, str], config: AppConfig
) -> FormatResult:
    result = FormatResult()
    title_column = columns.get(config.upload.csv_title_column)
    for number, row in enumerate(rows, start=1):
        if number > config.upload.max_files:
            raise DataError(f"{name}: too many rows (maximum {config.upload.max_files})")
        label = f"{name}:{number}"
        body = (row.get(columns[config.upload.csv_text_column]) or "").strip()
        if not body:
            result.skipped.append((label, "empty text"))
            continue
        title = (row.get(title_column) or "").strip() if title_column else ""
        result.texts.append(
            UploadedText(label, f"{title}\n\n{body}" if title else body, title or None)
        )
    return result


FormatReader = Callable[[UploadedFile, AppConfig], FormatResult]

READERS: dict[str, FormatReader] = {".txt": read_txt, ".zip": read_zip, ".csv": read_csv}
