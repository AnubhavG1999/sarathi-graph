"""Graph loading (parse only; recall v2 has no FTS index)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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


def _parse(data: dict) -> dict[str, NodeDoc]:
    raw = data["nodes"]
    if not isinstance(raw, dict):
        raise ValueError("nodes must be an object")
    edges_in = [e for e in data.get("edges", []) if isinstance(e, dict)]
    out: dict[str, NodeDoc] = {}
    for name, n in raw.items():
        if not isinstance(n, dict):
            continue
        aliases, notes = _strs(n.get("aliases")), _strs(n.get("notes"))
        mine = [e for e in edges_in if name in (e.get("a"), e.get("b"))]
        edges = tuple(f"{e.get('a')} {e.get('rel')} {e.get('b')}" for e in mine)
        sig = hashlib.sha1(json.dumps([name, aliases, notes, edges]).encode()).hexdigest()
        phrases = tuple(p for p in (tuple(terms(x)) for x in (name, *aliases)) if p)
        typ = str(n.get("type", ""))
        tset = frozenset(t for x in (name, typ, *aliases, *notes, *edges) for t in terms(x))
        nbrs = frozenset(o for e in mine for o in (e.get("a"), e.get("b"))
                         if isinstance(o, str) and o != name and isinstance(raw.get(o), dict))
        out[name] = NodeDoc(name, typ, aliases, notes, edges, sig, phrases, tset, edges, nbrs)
    return out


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

    def __init__(self, path: Path) -> None:
        self.path = path
        self.mtime_key: Optional[tuple[int, int]] = None
        self.nodes: dict[str, NodeDoc] = {}
        self.version = 0
        self.content_key = content_key({})
        self._lock = threading.Lock()

    def refresh(self) -> bool:
        with self._lock:
            try:
                st = os.stat(self.path)
                key = (st.st_mtime_ns, st.st_size)
                if key == self.mtime_key:
                    return False
                with open(self.path, encoding="utf-8") as f:
                    nodes = _parse(json.load(f))
                ckey = content_key(nodes)
            except Exception as e:
                log.warning("sarathi-graph: cannot load graph: %s", e)
                return False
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
