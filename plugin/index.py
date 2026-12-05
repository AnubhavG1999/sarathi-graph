"""Graph loading (parse only; recall v2 has no FTS index).

Notes may be legacy strings ("YYYY-MM-DD: fact", always current) or temporal objects
{"id", "text", "recorded", "valid_from"?, "valid_to"?, "superseded_by"?, "source"?}. Only current notes are
turned into NodeDoc.notes, so every later stage (literal, semantic chunks, packing) sees current facts only.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .text import terms

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class NodeDoc:
    name: str
    type: str
    aliases: tuple[str, ...]
    notes: tuple[str, ...]
    edges: tuple[str, ...]
    sig: str
    phrases: tuple[tuple[str, ...], ...]
    terms: frozenset = frozenset()
    edges_text: tuple[str, ...] = ()  # same strings as `edges` ("A rel B"), used for the semantic card
    nbrs: frozenset = frozenset()  # 1-hop neighbour node names (edges whose other end is a node); v2.1 only


def _strs(v: object) -> tuple[str, ...]:
    return tuple(x for x in v if isinstance(x, str)) if isinstance(v, list) else ()


_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _date(v: object) -> str:
    """An ISO date string, or "" for anything else (missing or malformed dates are ignored)."""
    return v if isinstance(v, str) and _ISO.match(v) else ""


def note_is_current(note: object, today: str) -> bool:
    """Strings are always current. An object is current when it has text, no superseded_by, and valid_to is
    empty or after `today` (a fact that ended today is no longer current)."""
    if isinstance(note, str):
        return True
    if not isinstance(note, dict) or not isinstance(note.get("text"), str) or not note["text"].strip():
        return False
    if note.get("superseded_by"):
        return False
    end = _date(note.get("valid_to"))
    return not end or end > today


def note_display(note: object) -> str:
    """The string recall sees for one note. Strings are returned unchanged. Objects render like a legacy note,
    "RECORDED: text", plus "(since D)" when valid_from differs from the recorded date and "(until D)" when a
    future end date is set. An object without a recorded date renders as its text alone."""
    if isinstance(note, str):
        return note
    text = str(note.get("text", ""))
    rec, since, until = _date(note.get("recorded")), _date(note.get("valid_from")), _date(note.get("valid_to"))
    out = f"{rec}: {text}" if rec else text
    if since and since != rec:
        out += f" (since {since})"
    if until:
        out += f" (until {until})"
    return out


def current_notes(v: object, today: str) -> tuple[tuple[str, ...], str]:
    """(display strings of the current notes, earliest future valid_to or ""). A graph of string notes yields
    exactly _strs(v): non-string, non-object entries are dropped as before."""
    if not isinstance(v, list):
        return (), ""
    out: list[str] = []
    expiry = ""
    for x in v:
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict) and note_is_current(x, today):
            out.append(note_display(x))
            end = _date(x.get("valid_to"))
            if end and (not expiry or end < expiry):
                expiry = end
    return tuple(out), expiry


def _today() -> str:
    return datetime.date.today().isoformat()


def _parse(data: dict, today: Optional[str] = None) -> dict[str, NodeDoc]:
    return _parse_full(data, today or _today())[0]


def _parse_full(data: dict, today: str) -> tuple[dict[str, NodeDoc], str]:
    """(nodes, earliest future valid_to over the graph or ""). Only current notes ever reach a NodeDoc, so
    superseded or ended notes are never injected, embedded, or counted for rare terms."""
    raw = data["nodes"]
    if not isinstance(raw, dict):
        raise ValueError("nodes must be an object")
    edges_in = [e for e in data.get("edges", []) if isinstance(e, dict)]
    out: dict[str, NodeDoc] = {}
    expiry = ""
    for name, n in raw.items():
        if not isinstance(n, dict):
            continue
        aliases = _strs(n.get("aliases"))
        notes, exp = current_notes(n.get("notes"), today)
        if exp and (not expiry or exp < expiry):
            expiry = exp
        mine = [e for e in edges_in if name in (e.get("a"), e.get("b"))]
        edges = tuple(f"{e.get('a')} {e.get('rel')} {e.get('b')}" for e in mine)
        sig = hashlib.sha1(json.dumps([name, aliases, notes, edges]).encode()).hexdigest()
        phrases = tuple(p for p in (tuple(terms(x)) for x in (name, *aliases)) if p)
        typ = str(n.get("type", ""))
        tset = frozenset(t for x in (name, typ, *aliases, *notes, *edges) for t in terms(x))
        nbrs = frozenset(o for e in mine for o in (e.get("a"), e.get("b"))
                         if isinstance(o, str) and o != name and isinstance(raw.get(o), dict))
        out[name] = NodeDoc(name, typ, aliases, notes, edges, sig, phrases, tset, edges, nbrs)
    return out, expiry


def content_key(nodes: dict[str, NodeDoc]) -> str:
    """Digest of the parsed graph content (name, type, aliases, notes, edges of every node). Two GraphIndex objects
    over the same file content always agree on it, whatever their reload history (used to key the shared
    semantic index; a per-object counter would make sessions fight over it)."""
    h = hashlib.sha1()
    for name in sorted(nodes):
        n = nodes[name]
        h.update(json.dumps([name, n.type, n.sig]).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class GraphIndex:
    """Holds the parsed graph. `refresh()` reloads when (mtime_ns, size) changes; a failed load keeps the old
    snapshot. `version` increments on every successful reload of THIS object (drives the per-session matcher);
    `content_key` is a digest of the content (drives the shared embedding index)."""

    def __init__(self, path: Path, today: Optional[Callable[[], str]] = None) -> None:
        self.path = path
        self.mtime_key: Optional[tuple[int, int]] = None
        self.nodes: dict[str, NodeDoc] = {}
        self.version = 0
        self.content_key = content_key({})
        self._lock = threading.Lock()
        self._today = today or _today
        self._expiry = ""  # earliest future valid_to in the loaded graph; reached -> reparse an unchanged file

    def refresh(self) -> bool:
        with self._lock:
            try:
                today = self._today()
                st = os.stat(self.path)
                key = (st.st_mtime_ns, st.st_size)
                if key == self.mtime_key and not (self._expiry and today >= self._expiry):
                    return False
                with open(self.path, encoding="utf-8") as f:
                    nodes, expiry = _parse_full(json.load(f), today)
                ckey = content_key(nodes)
            except Exception as e:
                log.warning("sarathi-graph: cannot load graph: %s", e)
                return False
            self._expiry = expiry
            if key == self.mtime_key and ckey == self.content_key:
                return False  # date-driven reparse that changed nothing
            self.nodes, self.mtime_key, self.content_key = nodes, key, ckey
            self.version += 1
            return True

    def snapshot(self) -> dict[str, NodeDoc]:
        with self._lock:
            return self.nodes

    def snapshot_keyed(self) -> tuple[dict[str, NodeDoc], str]:
        """(nodes, content_key) read together, so the key always describes exactly these nodes."""
        with self._lock:
            return self.nodes, self.content_key

    def close(self) -> None:
        return None  # nothing to release (kept for provider.shutdown compatibility)
