"""Інвертований індекс TF-IDF і його побудова за один прохід по колекції."""

from __future__ import annotations

import logging
from array import array
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from topic_relevance.core.errors import DataError, EmptyCorpusError
from topic_relevance.core.models import Document
from topic_relevance.index.weighting import log2_idf, max_normalized_tf
from topic_relevance.text.analyzer import Analyzer

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
ScalarT = TypeVar("ScalarT", bound=np.generic)


@dataclass(frozen=True, slots=True)
class DocumentMeta:
    doc_id: str
    title: str
    label: str | None


@dataclass(frozen=True, slots=True)
class Postings:
    doc_positions: IntArray
    weights: FloatArray


class InvertedIndex:
    def __init__(
        self,
        terms: Sequence[str],
        offsets: IntArray,
        doc_positions: IntArray,
        weights: FloatArray,
        idf: FloatArray,
        doc_norms: FloatArray,
        documents: Sequence[DocumentMeta],
    ) -> None:
        self._terms = tuple(terms)
        if len(offsets) != len(self._terms) + 1 or len(idf) != len(self._terms):
            raise DataError("Розмірність масивів індексу не відповідає словнику")
        if len(doc_positions) != len(weights) or len(doc_norms) != len(documents):
            raise DataError("Розмірність масивів індексу не узгоджена")
        self._term_ids = {term: i for i, term in enumerate(self._terms)}
        self._offsets = _frozen(offsets)
        self._doc_positions = _frozen(doc_positions)
        self._weights = _frozen(weights)
        self._idf = _frozen(idf)
        self._doc_norms = _frozen(doc_norms)
        self._documents = tuple(documents)
        self._positions = {meta.doc_id: i for i, meta in enumerate(self._documents)}

    # --- розміри -----------------------------------------------------------------------

    @property
    def n_documents(self) -> int:
        return len(self._documents)

    @property
    def vocabulary_size(self) -> int:
        return len(self._terms)

    @property
    def n_postings(self) -> int:
        return len(self._weights)

    # --- доступ ------------------------------------------------------------------------

    @property
    def terms(self) -> tuple[str, ...]:
        return self._terms

    @property
    def documents(self) -> tuple[DocumentMeta, ...]:
        return self._documents

    @property
    def doc_norms(self) -> FloatArray:
        return self._doc_norms

    @property
    def arrays(self) -> dict[str, npt.NDArray[np.generic]]:
        return {
            "offsets": self._offsets,
            "doc_positions": self._doc_positions,
            "weights": self._weights,
            "idf": self._idf,
            "doc_norms": self._doc_norms,
        }

    def term_id(self, term: str) -> int | None:
        return self._term_ids.get(term)

    def idf(self, term_id: int) -> float:
        return float(self._idf[term_id])

    def postings(self, term_id: int) -> Postings:
        start, end = self._offsets[term_id], self._offsets[term_id + 1]
        return Postings(self._doc_positions[start:end], self._weights[start:end])

    def document_frequency(self, term_id: int) -> int:
        return int(self._offsets[term_id + 1] - self._offsets[term_id])

    def position_of(self, doc_id: str) -> int:
        try:
            return self._positions[doc_id]
        except KeyError as exc:
            raise DataError(f"Документ {doc_id} відсутній в індексі") from exc

    def weight(self, term_id: int, position: int) -> float:
        postings = self.postings(term_id)
        found = int(np.searchsorted(postings.doc_positions, position))
        if found < len(postings.doc_positions) and postings.doc_positions[found] == position:
            return float(postings.weights[found])
        return 0.0

    def document_vectors(self) -> Iterator[tuple[int, IntArray, FloatArray]]:
        lengths = np.diff(self._offsets)
        term_ids = np.repeat(np.arange(len(self._terms), dtype=np.int64), lengths)
        order = np.argsort(self._doc_positions, kind="stable")
        positions = self._doc_positions[order]
        bounds = np.searchsorted(positions, np.arange(self.n_documents + 1))
        for position in range(self.n_documents):
            start, end = bounds[position], bounds[position + 1]
            if end > start:
                rows = order[start:end]
                yield position, term_ids[rows], self._weights[rows]


def _frozen(array: npt.NDArray[ScalarT]) -> npt.NDArray[ScalarT]:
    frozen: npt.NDArray[ScalarT] = np.array(array, copy=True)
    frozen.flags.writeable = False
    return frozen


logger = logging.getLogger(__name__)

_INT_CODE = "q"
_FLOAT_CODE = "d"


class _PostingsAccumulator:
    def __init__(self) -> None:
        self.positions: dict[str, array[int]] = {}
        self.tfs: dict[str, array[float]] = {}

    def add(self, position: int, term_tf: dict[str, float]) -> None:
        for term, tf in term_tf.items():
            if term not in self.positions:
                self.positions[term] = array(_INT_CODE)
                self.tfs[term] = array(_FLOAT_CODE)
            self.positions[term].append(position)
            self.tfs[term].append(tf)


def build_index(documents: Sequence[Document], analyzer: Analyzer) -> InvertedIndex:
    if not documents:
        raise EmptyCorpusError("Неможливо побудувати індекс для порожньої колекції")
    accumulator = _PostingsAccumulator()
    empty = 0
    for position, document in enumerate(documents):
        term_tf = max_normalized_tf(Counter(analyzer.analyze(document.text)))
        empty += not term_tf
        accumulator.add(position, term_tf)
    if empty:
        logger.warning("%d документів не містять жодного терма після обробки", empty)
    return _assemble(accumulator, documents)


def _assemble(accumulator: _PostingsAccumulator, documents: Sequence[Document]) -> InvertedIndex:
    terms = sorted(accumulator.positions)
    lengths = np.fromiter((len(accumulator.positions[t]) for t in terms), np.int64, len(terms))
    offsets: IntArray = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    doc_positions: IntArray = _concat_int(accumulator.positions[t] for t in terms)
    tfs: FloatArray = _concat_float(accumulator.tfs[t] for t in terms)
    idf = log2_idf(lengths, len(documents))
    weights: FloatArray = tfs * np.repeat(idf, lengths)
    norms_sq = np.zeros(len(documents), dtype=np.float64)
    np.add.at(norms_sq, doc_positions, weights**2)
    metas = [DocumentMeta(d.doc_id, d.title, d.label) for d in documents]
    return InvertedIndex(terms, offsets, doc_positions, weights, idf, np.sqrt(norms_sq), metas)


def _concat_int(chunks: Iterable[array[int]]) -> IntArray:
    parts = [np.frombuffer(chunk, dtype=np.int64) for chunk in chunks]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def _concat_float(chunks: Iterable[array[float]]) -> FloatArray:
    parts = [np.frombuffer(chunk, dtype=np.float64) for chunk in chunks]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
