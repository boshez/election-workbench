"""Text cleaning shared by every results source."""

from __future__ import annotations

import html
import math
import re
import unicodedata

import pandas as pd

_NAMED_ENTITY = re.compile(r"&([A-Za-z]+);")
_SPACES = re.compile(r"\s+")
_SUFFIX = re.compile(r"\b(JR|SR|II|III|IV)\.?$")


def unescape_repeated(text: str, max_passes: int = 3) -> str:
    """Undo HTML escaping applied more than once, including uppercased entities.

    Some sources escape names twice and then uppercase them, so "PEOPLE'S"
    arrives as "PEOPLE&AMP;APOS;S". Entity names are case-sensitive, so each
    pass lowercases them before unescaping.
    """
    for _ in range(max_passes):
        lowered = _NAMED_ENTITY.sub(lambda m: f"&{m.group(1).lower()};", text)
        unescaped = html.unescape(lowered)
        if unescaped == text:
            break
        text = unescaped
    return text


def clean_text(value) -> str | None:
    """Unescape, normalise Unicode, collapse spaces and uppercase. Blank becomes None."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
        return None
    text = unicodedata.normalize("NFC", unescape_repeated(str(value)))
    text = _SPACES.sub(" ", text).strip().upper()
    return text or None


def clean_series(series: pd.Series) -> pd.Series:
    """clean_text over a column, computed once per distinct value (fast on big files)."""
    lookup = {value: clean_text(value) for value in series.dropna().unique()}
    return series.map(lookup).astype("string")


def name_key(text: str | None) -> str:
    """A loose key for matching names across sources: no accents, punctuation or suffixes."""
    if not text:
        return ""
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch)).upper()
    folded = re.sub(r"[^A-Z ]", " ", folded)
    folded = _SPACES.sub(" ", folded).strip()
    return _SUFFIX.sub("", folded).strip()


def last_name_of(candidate: str | None) -> str | None:
    """Candidates are written "LAST, FIRST MIDDLE"; return the part before the comma."""
    if not candidate:
        return None
    return candidate.split(",", 1)[0].strip() or None
