"""Code-mixed Banglish / Hindi helpers (v2.1, stdlib only, deterministic, no model).

- `skeleton(token)`: a spelling skeleton that folds common romanization variants and transliterates Bengali and
  Devanagari script, so "Sourav", "Saurabh" and "সৌরভ" share one skeleton. Used by the literal matcher when
  `banglish_skeleton` is on.
- `split_glued_suffixes(text, is_name)`: when a Bengali case suffix (er, r, ke, ...) is glued to a known name by
  an apostrophe-like character that the tokenizer treats as a letter (for example U+02BC), replace that one
  character with a space. Offsets are unchanged. ASCII and typographic apostrophes and hyphens already split
  tokens, so those forms need nothing.
- Gloss lexicon: an owner-editable file mapping Banglish words to English glosses. The glosses of words found in
  a message are appended to the text embedded for the semantic layer. The lexicon's contents are never logged.
"""
from __future__ import annotations

import os
import threading
import unicodedata
from pathlib import Path
from typing import Callable, Optional

from .text import tokenize

SKELETON_MIN_LEN = 5  # name tokens and message tokens shorter than this never match by skeleton

# --------------------------------------------------------------------------- transliteration
_BN_CONS = {
    "ক": "k", "খ": "kh", "গ": "g", "ঘ": "gh", "ঙ": "ng", "চ": "ch", "ছ": "chh", "জ": "j", "ঝ": "jh", "ঞ": "n",
    "ট": "t", "ঠ": "th", "ড": "d", "ঢ": "dh", "ণ": "n", "ত": "t", "থ": "th", "দ": "d", "ধ": "dh", "ন": "n",
    "প": "p", "ফ": "ph", "ব": "b", "ভ": "bh", "ম": "m", "য": "j", "র": "r", "ল": "l", "শ": "sh", "ষ": "sh",
    "স": "s", "হ": "h", "ড়": "r", "ঢ়": "rh", "য়": "y", "ৎ": "t",
}
_BN_VOW = {"অ": "a", "আ": "a", "ই": "i", "ঈ": "i", "উ": "u", "ঊ": "u", "ঋ": "ri", "এ": "e", "ঐ": "oi",
           "ও": "o", "ঔ": "ou"}
_BN_SIGN = {"া": "a", "ি": "i", "ী": "i", "ু": "u", "ূ": "u", "ৃ": "ri", "ে": "e", "ৈ": "oi", "ো": "o",
            "ৌ": "ou", "ং": "ng", "ঃ": "h", "ঁ": ""}
_HI_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
}
_HI_VOW = {"अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai",
           "ओ": "o", "औ": "au"}
_HI_SIGN = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o",
            "ौ": "au", "ं": "n", "ः": "h", "ँ": "n"}
_CONS = {**_BN_CONS, **_HI_CONS}
_VOW = {**_BN_VOW, **_HI_VOW}
_SIGN = {**_BN_SIGN, **_HI_SIGN}
_VIRAMA = {"্", "्"}
_NUKTA = {"়", "़"}
_MODS = {"ং", "ঃ", "ঁ", "ं", "ः", "ँ"}


def transliterate(s: str) -> str:
    """Bengali / Devanagari to a rough Latin form (inherent 'a' after a consonant, dropped at the word end).
    Other characters pass through unchanged."""
    s = unicodedata.normalize("NFC", s)
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        nxt = s[i + 1] if i + 1 < n else ""
        if nxt in _NUKTA:  # NFC keeps some nukta letters decomposed
            comp = unicodedata.normalize("NFC", ch + nxt)
            if comp in _CONS:
                ch, i = comp, i + 1
                nxt = s[i + 1] if i + 1 < n else ""
        if ch in _CONS:
            out.append(_CONS[ch])
            if nxt in _VIRAMA:
                i += 2
                continue
            if nxt in _MODS or nxt in _CONS or nxt in _VOW:
                out.append("a")  # inherent vowel before another letter or a nasal/visarga mark
            i += 1
            continue
        elif ch in _VOW:
            out.append(_VOW[ch])
        elif ch in _SIGN:
            out.append(_SIGN[ch])
        elif ch in _VIRAMA or ch in _NUKTA:
            pass
        else:
            out.append(ch)
        i += 1
    return "".join(out)


_FOLDS = (("chh", "c"), ("ch", "c"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"), ("bh", "b"),
          ("jh", "j"), ("ph", "f"), ("sh", "s"), ("ck", "k"), ("q", "k"), ("x", "ks"), ("z", "j"), ("w", "b"),
          ("v", "b"), ("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("au", "o"), ("ou", "o"))


def skeleton(token: str) -> str:
    """Spelling skeleton of one token (already folded by text.tokenize or not)."""
    t = transliterate(str(token)).casefold()
    t = "".join(ch for ch in unicodedata.normalize("NFKD", t) if ch.isalpha() and ch.isascii())
    for a, b in _FOLDS:
        t = t.replace(a, b)
    out: list[str] = []
    for ch in t:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


# --------------------------------------------------------------------------- glued case suffixes
# Apostrophe-like characters that str.isalnum() accepts, so the tokenizer would glue "Priyaʼr" into one token.
GLUE = "".join(c for c in "ʼʻʹʽˈꞌꞋ" if c.isalnum())
SUFFIXES = frozenset("""
er r ke re der ra e te ete o ei ta ti tar ter kei rao erao derke gulo ra
এর র কে রে দের রা তে ও ই টা টি
""".split())


def split_glued_suffixes(text: str, is_name: Callable[[str], bool]) -> str:
    """Replace a GLUE character with a space when the word before it ends in a known name token (`is_name` gets
    the folded token) and the word after it is a Bengali case suffix. Same length as the input."""
    if not GLUE or not any(g in text for g in GLUE):
        return text
    chars = list(text)
    n = len(chars)
    for i, ch in enumerate(chars):
        if ch not in GLUE:
            continue
        a = i
        while a > 0 and chars[a - 1].isalnum() and chars[a - 1] not in GLUE:
            a -= 1
        b = i + 1
        while b < n and chars[b].isalnum() and chars[b] not in GLUE:
            b += 1
        left, right = tokenize("".join(chars[a:i])), tokenize("".join(chars[i + 1:b]))
        if left and len(right) == 1 and right[0] in SUFFIXES and is_name(left[-1]):
            chars[i] = " "
    return "".join(chars)


# --------------------------------------------------------------------------- gloss lexicon
GLOSS_MAX_BYTES = 256 * 1024
GLOSS_MAX_ENTRIES = 5000
GLOSS_MAX_CHARS = 120
STARTER_GLOSS = Path(__file__).resolve().parent / "gloss_starter.txt"

_GLOSS_CACHE: dict[str, tuple[Optional[tuple[int, int]], dict[str, str], bool]] = {}
_GLOSS_LOCK = threading.Lock()


def parse_gloss(text: str) -> dict[str, str]:
    """Lines `word<TAB>gloss` or `word = gloss`; '#' starts a comment. Keys are single tokens, folded like
    message tokens. Later lines win."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        ln = raw.split("#", 1)[0].strip()
        if not ln:
            continue
        if "\t" in ln:
            k, _, v = ln.partition("\t")
        elif "=" in ln:
            k, _, v = ln.partition("=")
        else:
            continue
        toks, v = tokenize(k), " ".join(v.split())[:GLOSS_MAX_CHARS]
        if len(toks) == 1 and v:
            out[toks[0]] = v
            if len(out) >= GLOSS_MAX_ENTRIES:
                break
    return out


def load_gloss(path: str) -> tuple[dict[str, str], bool]:
    """(lexicon, ok). Re-read when (mtime_ns, size) changes. Missing, oversized or unreadable: ({}, False)."""
    key = str(path)
    try:
        st = os.stat(key)
        stamp: Optional[tuple[int, int]] = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = None
    with _GLOSS_LOCK:
        hit = _GLOSS_CACHE.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1], hit[2]
    lex: dict[str, str] = {}
    ok = False
    if stamp is not None and stamp[1] <= GLOSS_MAX_BYTES:
        try:
            with open(key, encoding="utf-8") as f:
                lex = parse_gloss(f.read())
            ok = True
        except (OSError, UnicodeDecodeError):
            lex, ok = {}, False
    with _GLOSS_LOCK:
        _GLOSS_CACHE[key] = (stamp, lex, ok)
    return lex, ok


def gloss_query(text: str, lex: dict[str, str], max_chars: int = 1000) -> str:
    """`text` plus the glosses of its words (first occurrence order, each gloss once), capped at max_chars."""
    if not lex:
        return text
    seen: list[str] = []
    for t in tokenize(text):
        g = lex.get(t)
        if g and g not in seen:
            seen.append(g)
    if not seen:
        return text
    return (text + " " + " ".join(seen))[:max_chars]
