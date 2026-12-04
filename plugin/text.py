"""Tokenizing, stopwords and light stemming."""
from __future__ import annotations

import unicodedata

STOPWORDS = frozenset("""
i me my mine we our you your he she they them it its
is am are was were be been do did does have has had will would can could should
what how who where when why which
a an the of to in on at for with about from by and or but so if as up out
just really very ok okay hey hi hello thanks please today yesterday tomorrow now going get got
s t d ll re ve m
doing being having getting
""".split())


def tokenize(s: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    for ch in unicodedata.normalize("NFKD", str(s)):
        cat = unicodedata.category(ch)
        if cat == "Mn" and unicodedata.name(ch, "").startswith("COMBINING"):
            continue  # Latin-style accent: drop it, keep the base letter
        if ch.isalnum() or cat.startswith("M"):
            cur.append(ch.casefold())
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def tokenize_spans(s: str) -> list[tuple[str, int, int]]:
    """Like tokenize() (NFKD, drop COMBINING marks, casefold, alnum+marks), but returns (token, start, end)
    as char offsets into the ORIGINAL string s. No stopwords, no stemming.

    Each original character is NFKD-normalized on its own so offsets map back to `s`. Apostrophes, hyphens and
    other punctuation split tokens ("Sam's" -> "sam", "s"). Indic vowel signs are kept (not "COMBINING ...").
    """
    s = str(s)
    out: list[tuple[str, int, int]] = []
    cur: list[str] = []
    start = end = 0
    for i, orig in enumerate(s):
        for ch in unicodedata.normalize("NFKD", orig):
            cat = unicodedata.category(ch)
            if cat == "Mn" and unicodedata.name(ch, "").startswith("COMBINING"):
                continue
            if ch.isalnum() or cat.startswith("M"):
                if not cur:
                    start = i
                cur.append(ch.casefold())
                end = i + 1
            elif cur:
                out.append(("".join(cur), start, end))
                cur = []
    if cur:
        out.append(("".join(cur), start, end))
    return out


def _undouble(t: str) -> str:
    if len(t) >= 4 and t[-1] == t[-2] and t[-1] not in "aeioulszf":
        return t[:-1]
    return t


def stem(t: str) -> str:
    if t.isdigit():
        return t
    if t.endswith("ies") and len(t) > 3:
        return t[:-1] if len(t) - 3 <= 3 else t[:-3] + "y"
    if t.endswith("ing") and len(t) - 3 >= 3:
        return _undouble(t[:-3])
    if t.endswith("ed") and len(t) - 2 >= 3:
        return _undouble(t[:-2])
    if t.endswith("sses"):
        return t[:-2]
    if t.endswith("es") and len(t) > 3 and t[:-2].endswith(("s", "x", "z", "ch", "sh")):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def _skip(t: str) -> bool:
    return t in STOPWORDS or (len(t) == 1 and t.isalpha())


def terms(s: str) -> list[str]:
    out = []
    for t in tokenize(s):
        if _skip(t):
            continue
        st = stem(t)
        if not _skip(st):
            out.append(st)
    return out
