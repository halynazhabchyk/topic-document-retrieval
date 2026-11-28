"""20 Newsgroups, версія «bydate» (J. Rennie): ``20news-bydate-{train,test}/<група>/<id>``."""

from __future__ import annotations

import re
from pathlib import Path

from topic_relevance.core.config import PreparationSettings
from topic_relevance.core.errors import DataError
from topic_relevance.core.models import Document
from topic_relevance.data.files import SafePathResolver, SafeTextReader
from topic_relevance.data.sources.base import DatasetSource, SourceReadResult

_ARCHIVE = "20news-bydate.tar.gz"
_SPLIT_DIRS = ("20news-bydate-train", "20news-bydate-test")
_SUBJECT = "subject:"
_REPLY_PREFIX = re.compile(r"^(re:\s*)+", re.IGNORECASE)
_QUOTE_LINE = re.compile(r"^\s*[>|:]")
_ATTRIBUTION = re.compile(r"^In article|(writes|wrote|says|said)\s*:\s*$", re.IGNORECASE)
_SIGNATURE = re.compile(r"^--\s*$")
_EMAIL = re.compile(r"\S+@\S+")
_URL = re.compile(r"(https?://|ftp://|www\.)\S+", re.IGNORECASE)


def read(raw_dir: Path, reader: SafeTextReader, settings: PreparationSettings) -> SourceReadResult:
    documents: list[Document] = []
    skipped: list[tuple[str, str]] = []
    for split_dir in _SPLIT_DIRS:
        resolver = SafePathResolver(raw_dir / split_dir)
        for path in resolver.iter_files():
            relative = path.relative_to(resolver.root)
            try:
                raw = reader.read(resolver.resolve(path), settings.max_file_bytes)
            except DataError as exc:
                skipped.append((f"{split_dir}/{relative.as_posix()}", str(exc)))
                continue
            documents.append(parse_post(relative.parts[0], relative.as_posix(), raw))
    return SourceReadResult(tuple(documents), tuple(skipped))


def parse_post(group: str, doc_id: str, raw: str) -> Document:
    header, _, body = raw.partition("\n\n")
    title = _subject(header) or doc_id
    text = f"{title}\n\n{clean_body(body)}"
    return Document(doc_id=doc_id, title=title, text=text, label=group)


def clean_body(body: str) -> str:
    kept: list[str] = []
    for line in body.splitlines():
        if _SIGNATURE.match(line):
            break
        if _QUOTE_LINE.match(line) or _ATTRIBUTION.search(line):
            continue
        kept.append(_URL.sub(" ", _EMAIL.sub(" ", line)))
    return "\n".join(kept)


def _subject(header: str) -> str:
    for line in header.splitlines():
        if line.lower().startswith(_SUBJECT):
            return _REPLY_PREFIX.sub("", line[len(_SUBJECT) :].strip()).strip()
    return ""


SOURCE = DatasetSource(
    description="20 Newsgroups, версія bydate (J. Rennie), 20 груп Usenet, 1993 р.; train + test",
    raw_files=(_ARCHIVE,),
    read=read,
)
