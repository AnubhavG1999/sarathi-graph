"""L1 literal recall: a node fires when its name or an alias appears in the message as a whole-word phrase.

Matching is token-based (text.tokenize_spans: NFKD, accents dropped, casefold, punctuation splits), so
"Sam's" / "Sam’s" -> Sam, "Sarathi-setup" == "Sarathi setup", and "Samsung" never matches "Sam".
Short or common-word phrases are strict-case (exact original spelling); strict phrases without any uppercase
letter are dropped as too ambiguous (except explicit aliases in caseless scripts such as Bengali, which match by
exact spelling). The owner node consumes its spans but never produces a hit.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

from .banglish import SKELETON_MIN_LEN, skeleton as _skeleton, split_glued_suffixes
from .text import STOPWORDS, tokenize_spans

COMMON = frozenset("home work app it menu bar out try set go run build test plan chat mom dad".split())


@dataclass(frozen=True)
class LiteralHit:
    node: str     # node name
    surface: str  # alias/name that matched (never logged; log node only)
    start: int    # char offset in message (ordering only)
    via: str = "exact"  # "exact" or "skeleton" (v2.1 banglish_skeleton)


@dataclass(frozen=True)
class _Phrase:
    toks: tuple[str, ...]
    node: str
    surface: str
    explicit: bool
    strict: bool
    forms: frozenset  # strict only: accepted tuples of NFC original-case token strings
    owner: bool
    chars: int


def _has_case(s: str) -> bool:
    """True if s contains any letter that has upper/lower forms (Latin, Greek, Cyrillic...); False for Bengali,
    Devanagari, CJK, digits."""
    return any(ch.lower() != ch.upper() for ch in s)


def _forms(s: str) -> tuple[str, ...]:
    """Original-case spelling of each token of s (NFC), separators ignored."""
    return tuple(unicodedata.normalize("NFC", s[a:b]) for _, a, b in tokenize_spans(s))


class LiteralMatcher:
    def __init__(self, nodes: Mapping[str, object], *, owner_node: str = "",
                 min_len: int = 3, first_names: bool = True,
                 extra_stop: Iterable[str] = (), skeleton: bool = False) -> None:
        self.min_len = int(min_len)
        self.skeleton = bool(skeleton)
        self.skel_ambiguous = 0
        # folded exactly like message tokens (NFKD, accents dropped, casefold), so "José" stops the token "jose"
        stop = STOPWORDS | COMMON | frozenset(t for x in extra_stop for t, _, _ in tokenize_spans(str(x)))
        self._owner = self._resolve_owner(nodes, owner_node)
        self.ambiguous = 0

        cands: list[_Phrase] = []
        for name, n in nodes.items():
            for surface in dict.fromkeys((name, *getattr(n, "aliases", ()))):
                p = self._phrase(surface, name, True, stop)
                if p:
                    cands.append(p)
        if first_names:
            firsts: dict[tuple[str, ...], list[tuple[str, str]]] = {}
            for name, n in nodes.items():
                if getattr(n, "type", "") != "person":
                    continue
                sp = tokenize_spans(name)
                if not sp:
                    continue
                tok, a, b = sp[0]
                if len(sp) > 1 and len(tok) >= self.min_len:
                    firsts.setdefault((tok,), []).append((name, name[a:b]))
            for key, owners in firsts.items():
                if len(owners) == 1:  # unique among person nodes
                    name, surface = owners[0]
                    p = self._phrase(surface, name, False, stop)
                    if p:
                        cands.append(p)
                else:
                    self.ambiguous += 1  # shared first name: derived alias dropped
        self._phrases = self._resolve(cands)
        by_first: dict[str, list[_Phrase]] = {}
        for p in self._phrases:
            by_first.setdefault(p.toks[0], []).append(p)
        for lst in by_first.values():
            lst.sort(key=lambda p: (-len(p.toks), -p.chars))
        self._by_first = by_first
        self._skel_first: dict[str, list[tuple[tuple[str, ...], str, bool, str]]] = {}
        self._name_toks: frozenset[str] = frozenset()
        self._skel_toks: frozenset[str] = frozenset()
        if self.skeleton:
            self._build_skeletons()

    def _build_skeletons(self) -> None:
        """Skeleton phrases come from the resolved case-insensitive phrases whose every token has at least
        SKELETON_MIN_LEN characters. Ambiguity rule: a skeleton shared by two nodes is dropped for both."""
        groups: dict[tuple[str, ...], dict[str, _Phrase]] = {}
        for p in self._phrases:
            if p.strict or any(len(t) < SKELETON_MIN_LEN for t in p.toks):
                continue
            sk = tuple(_skeleton(t) for t in p.toks)
            if any(not s for s in sk):
                continue
            groups.setdefault(sk, {}).setdefault(p.node, p)
        skel_first: dict[str, list[tuple[tuple[str, ...], str, bool, str]]] = {}
        for sk, per in groups.items():
            if len(per) > 1:
                self.skel_ambiguous += 1
                continue
            p = next(iter(per.values()))
            skel_first.setdefault(sk[0], []).append((sk, p.node, p.owner, p.surface))
        for lst in skel_first.values():
            lst.sort(key=lambda x: -len(x[0]))
        self._skel_first = skel_first
        self._name_toks = frozenset(t for p in self._phrases for t in p.toks)
        self._skel_toks = frozenset(s for sk in groups for s in sk)

    def _is_name_token(self, tok: str) -> bool:
        return tok in self._name_toks or (len(tok) >= SKELETON_MIN_LEN and _skeleton(tok) in self._skel_toks)

    # ------------------------------------------------------------------ build
    @staticmethod
    def _resolve_owner(nodes: Mapping[str, object], owner_node: str) -> frozenset[str]:
        on = str(owner_node or "").strip().casefold()
        if not on:
            return frozenset()
        on_toks = tuple(t for t, _, _ in tokenize_spans(on))
        out = set()
        for name, n in nodes.items():
            surfaces = (name, *getattr(n, "aliases", ()))
            if on in {x.casefold() for x in surfaces} or (
                    on_toks and on_toks in {tuple(t for t, _, _ in tokenize_spans(x)) for x in surfaces}):
                out.add(name)
        return frozenset(out)

    def _phrase(self, surface: str, node: str, explicit: bool, stop: frozenset) -> Optional[_Phrase]:
        toks = tuple(t for t, _, _ in tokenize_spans(surface))
        if not toks or all(t.isdigit() for t in toks):
            return None
        joined = "".join(toks)
        strict = len(joined) < self.min_len or all(t in stop for t in toks)
        if strict and not any(ch.isupper() for ch in surface) and not (explicit and not _has_case(surface)):
            # too ambiguous: lowercase short/common alias. Exception: an EXPLICIT alias written in a script with no
            # letter case (e.g. a 2-letter Bengali name) can never have a capital; it stays, matched by exact spelling.
            return None
        forms = frozenset({_forms(surface)}) if strict else frozenset()
        return _Phrase(toks, node, surface, explicit, strict, forms, node in self._owner, len(joined))

    def _resolve(self, cands: list[_Phrase]) -> list[_Phrase]:
        by_key: dict[tuple[str, ...], list[_Phrase]] = {}
        for p in cands:
            by_key.setdefault(p.toks, []).append(p)
        out: list[_Phrase] = []
        for key, ps in by_key.items():
            # merge per node: explicit if any explicit; non-strict if any non-strict (then case is irrelevant)
            per: dict[str, _Phrase] = {}
            for p in ps:
                q = per.get(p.node)
                if q is None:
                    per[p.node] = p
                    continue
                explicit = q.explicit or p.explicit
                strict = q.strict and p.strict
                forms = (q.forms | p.forms) if strict else frozenset()
                base = q if (q.explicit, not q.strict) >= (p.explicit, not p.strict) else p
                per[p.node] = _Phrase(key, p.node, base.surface, explicit, strict, forms, base.owner,
                                      max(p.chars, q.chars))
            group = list(per.values())
            if len(group) > 1 and any(p.explicit for p in group):
                group = [p for p in group if p.explicit]  # explicit beats derived
            if len(group) > 1:
                all_forms = [f for p in group for f in p.forms]
                if all(p.strict for p in group) and len(all_forms) == len(set(all_forms)):
                    out.extend(group)  # strict-case surfaces tell the nodes apart
                else:
                    self.ambiguous += 1
                continue
            out.extend(group)
        return out

    # ------------------------------------------------------------------ query
    def owner_names(self) -> frozenset[str]:
        return self._owner

    def match(self, text: str) -> list[LiteralHit]:
        if self.skeleton:
            text = split_glued_suffixes(text, self._is_name_token)
        spans = tokenize_spans(text)
        if not spans or not self._by_first:
            return []
        toks = [t for t, _, _ in spans]
        consumed = [False] * len(spans)
        hits: dict[str, LiteralHit] = {}
        forms_cache: dict[tuple[int, int], tuple[str, ...]] = {}
        for i, tok in enumerate(toks):
            if consumed[i]:
                continue
            for p in self._by_first.get(tok, ()):
                n = len(p.toks)
                if tuple(toks[i:i + n]) != p.toks or any(consumed[i:i + n]):
                    continue
                if p.strict:
                    k = (i, n)
                    if k not in forms_cache:
                        forms_cache[k] = tuple(unicodedata.normalize("NFC", text[a:b]) for _, a, b in spans[i:i + n])
                    if forms_cache[k] not in p.forms:
                        continue
                for j in range(i, i + n):
                    consumed[j] = True
                if not p.owner and p.node not in hits:
                    hits[p.node] = LiteralHit(p.node, p.surface, spans[i][1])
                break
        if self._skel_first:
            self._match_skeletons(toks, spans, consumed, hits)
        return sorted(hits.values(), key=lambda h: h.start)

    def _match_skeletons(self, toks: list[str], spans: list, consumed: list[bool],
                         hits: dict[str, LiteralHit]) -> None:
        """Second pass over tokens the exact pass left unconsumed. Message tokens shorter than
        SKELETON_MIN_LEN never match."""
        sk: list[Optional[str]] = [(_skeleton(t) if len(t) >= SKELETON_MIN_LEN else None) for t in toks]
        for i in range(len(toks)):
            if consumed[i] or sk[i] is None:
                continue
            for phrase, node, owner, surface in self._skel_first.get(sk[i], ()):  # type: ignore[arg-type]
                n = len(phrase)
                if tuple(sk[i:i + n]) != phrase or any(consumed[i:i + n]):
                    continue
                for j in range(i, i + n):
                    consumed[j] = True
                if not owner and node not in hits:
                    hits[node] = LiteralHit(node, surface, spans[i][1], "skeleton")
                break
