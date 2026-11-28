"""Ієрархія винятків застосунку."""

from __future__ import annotations


class TopicRelevanceError(Exception): ...


class ConfigurationError(TopicRelevanceError): ...


class DataError(TopicRelevanceError): ...


class UnsafePathError(DataError): ...


class FileRejectedError(DataError): ...


class DecodingError(FileRejectedError): ...


class EmptyCorpusError(DataError): ...


class InvalidQueryError(TopicRelevanceError): ...


class EvaluationDataError(DataError): ...
