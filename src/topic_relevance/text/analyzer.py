"""Попередня обробка тексту: токенізація, стоп-слова, стемінг Портера (для документів і запитів)."""

from __future__ import annotations

import re
import unicodedata

from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Слово — послідовність літер (будь-якого алфавіту), можливо з внутрішніми апострофами.
# Цифри та розділові знаки до токенів не потрапляють.
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)

_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "‘": "'", "`": "'"})
_POSSESSIVE = "'s"
_MIN_STEMMABLE_LENGTH = 3


def tokenize(text: str, lowercase: bool, min_length: int) -> list[str]:
    text = unicodedata.normalize("NFKC", text).translate(_APOSTROPHES)
    if lowercase:
        text = text.casefold()
    tokens: list[str] = []
    for match in WORD_PATTERN.finditer(text):
        token = match.group(0).removesuffix(_POSSESSIVE).replace("'", "")
        if len(token) >= min_length:
            tokens.append(token)
    return tokens


class Analyzer:
    def __init__(
        self,
        lowercase: bool = True,
        min_token_length: int = 1,
        remove_stopwords: bool = False,
        stemming: bool = False,
    ) -> None:
        if min_token_length < 1:
            raise ValueError("min_token_length має бути >= 1")
        self._lowercase = lowercase
        self._min_length = min_token_length
        self._remove_stopwords = remove_stopwords
        self._stemmer = PorterStemmer(mode=PorterStemmer.ORIGINAL_ALGORITHM) if stemming else None
        self._stems: dict[str, str] = {}

    def analyze(self, text: str) -> list[str]:
        tokens = tokenize(text, self._lowercase, self._min_length)
        if self._remove_stopwords:
            tokens = [token for token in tokens if token not in STOP_WORDS]
        if self._stemmer is not None:
            tokens = [self.stem(token) for token in tokens]
        return tokens

    def stem(self, word: str) -> str:
        if word not in self._stems:
            self._stems[word] = self._stem_uncached(word)
        return self._stems[word]

    def _stem_uncached(self, word: str) -> str:
        # Абревіатури («os», «ms») і слова з неанглійськими літерами алгоритм Портера не обробляє.
        too_short = len(word) < _MIN_STEMMABLE_LENGTH
        if self._stemmer is None or too_short or not word.isascii() or not word.isalpha():
            return word
        return str(self._stemmer.stem(word, to_lowercase=False))
