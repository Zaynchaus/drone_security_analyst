"""Minute-of-day helpers and natural-language time-range parsing ("after midnight", "between 9 and 11")."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple


def fmt_min(m: int) -> str:
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def to_minute(ts: datetime) -> int:
    return ts.hour * 60 + ts.minute


@dataclass(frozen=True)
class TimeRange:
    start: int  # minute of day
    end: int  # may be < start (wraps past midnight)

    def contains(self, minute: int) -> bool:
        if self.start <= self.end:
            return self.start <= minute <= self.end
        return minute >= self.start or minute <= self.end

    def sql(self, col: str = "minute") -> Tuple[str, List[int]]:
        if self.start <= self.end:
            return f"{col} BETWEEN ? AND ?", [self.start, self.end]
        return f"({col} >= ? OR {col} <= ?)", [self.start, self.end]

    def __str__(self) -> str:
        return f"{fmt_min(self.start)}–{fmt_min(self.end)}"


_STRICT = r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2})"
_LOOSE = r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)"

_WORDS = [
    (r"\bafter midnight\b", (0, 5 * 60)),
    (r"\bmidnight\b", (23 * 60 + 30, 30)),
    (r"\b(at night|overnight|night[- ]?time|during the night)\b", (22 * 60, 5 * 60)),
    (r"\bnoon\b", (11 * 60 + 30, 12 * 60 + 30)),
    (r"\b(morning)\b", (5 * 60, 12 * 60)),
    (r"\b(afternoon)\b", (12 * 60, 17 * 60)),
    (r"\b(evening)\b", (17 * 60, 22 * 60)),
]


def tok_to_min(tok: str) -> Optional[int]:
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", tok.strip().lower())
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if h > 24 or mi > 59:
        return None
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return (h % 24) * 60 + mi


def parse_time_range(text: str) -> Optional[TimeRange]:
    t = text.lower()
    m = re.search(rf"\b(?:between|from)\s+{_LOOSE}\s*(?:and|to|till|until|-)\s*{_LOOSE}(?![\d:])", t)
    if m:
        a, b = tok_to_min(m.group(1)), tok_to_min(m.group(2))
        if a is not None and b is not None:
            return TimeRange(a, b)
    m = re.search(rf"\bafter\s+{_STRICT}", t)
    if m and tok_to_min(m.group(1)) is not None:
        return TimeRange(tok_to_min(m.group(1)), 23 * 60 + 59)
    m = re.search(rf"\bbefore\s+{_STRICT}", t)
    if m and tok_to_min(m.group(1)) is not None:
        return TimeRange(0, tok_to_min(m.group(1)))
    for pat, (a, b) in _WORDS:
        if re.search(pat, t):
            return TimeRange(a, b)
    m = re.search(rf"\b(?:at|around|about|@)\s*{_STRICT}", t) or re.search(r"\b(\d{1,2}:\d{2})\b", t)
    if m and tok_to_min(m.group(1)) is not None:
        c = tok_to_min(m.group(1))
        return TimeRange((c - 5) % 1440, (c + 5) % 1440)
    return None
