"""BBC News (Greene & Cunningham, 2006): ``bbc/<тематика>/<NNN>.txt``."""

from __future__ import annotations

from pathlib import Path

from topic_relevance.core.config import PreparationSettings
from topic_relevance.core.errors import DataError
from topic_relevance.core.models import Document
from topic_relevance.data.cleaning import first_line_title
from topic_relevance.data.files import SafePathResolver, SafeTextReader
from topic_relevance.data.sources.base import DatasetSource, SourceReadResult

_ARCHIVE = "bbc-fulltext.zip"
_CORPUS_DIR = "bbc"
_SUFFIX = ".txt"


def read(raw_dir: Path, reader: SafeTextReader, settings: PreparationSettings) -> SourceReadResult:
    resolver = SafePathResolver(raw_dir / _CORPUS_DIR)
    documents: list[Document] = []
    skipped: list[tuple[str, str]] = []
    for path in resolver.iter_files((_SUFFIX,)):
        relative = path.relative_to(resolver.root)
        try:
            text = reader.read(resolver.resolve(path), settings.max_file_bytes)
        except DataError as exc:
            skipped.append((relative.as_posix(), str(exc)))
            continue
        if len(relative.parts) == 2:
            documents.append(_document(relative, text))
    return SourceReadResult(tuple(documents), tuple(skipped))


def _document(relative: Path, text: str) -> Document:
    doc_id = relative.with_suffix("").as_posix()
    title = first_line_title(text, doc_id)
    return Document(doc_id=doc_id, title=title, text=text, label=relative.parts[0])


SOURCE = DatasetSource(
    description="BBC News (D. Greene, P. Cunningham, ICML 2006), 5 тематик, 2004–2005 рр.",
    raw_files=(_ARCHIVE,),
    read=read,
)
