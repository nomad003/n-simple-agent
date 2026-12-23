"""Deterministic lexical recall over already owner-scoped records."""
from __future__ import annotations

import heapq
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

_HAN = r"\u3400-\u9fff"
_WORDS = re.compile(rf"[{_HAN}]+|[^\W_{_HAN}]+")


@dataclass(frozen=True, slots=True)
class Memory:
    key: str
    value: str


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for word in _WORDS.findall(unicodedata.normalize("NFKC", text).casefold()):
        if len(word) > 1 and "\u3400" <= word[0] <= "\u9fff":
            # Chinese text has no mandatory word boundaries.
            terms.update(word[i:i + 2] for i in range(len(word) - 1))
        else:
            terms.add(word)
    return terms


def retrieve(records: Iterable[Memory], query: str, limit: int) -> tuple[Memory, ...]:
    """Prefer matching keys, then matching values. No unrelated fallback records."""
    terms = _terms(query)
    if not terms:
        return ()

    def matches() -> Iterator[tuple[int, int, str, Memory]]:
        for record in records:
            keys = len(terms & _terms(record.key))
            values = len(terms & _terms(record.value))
            if keys or values:
                yield -keys, -values, record.key, record

    return tuple(row[-1] for row in heapq.nsmallest(limit, matches()))
