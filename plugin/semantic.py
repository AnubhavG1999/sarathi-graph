"""L2 semantic recall (stdlib only): node chunks, persistent vector cache, background build, ranking, selection.

Vectors come from an Embedder (the sidecar client, or a stub in tests). The plugin never imports numpy.
"""
from __future__ import annotations

import hashlib
import json
import logging
import operator
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Hashable, Iterable, Mapping, Optional

from .embed_client import Breaker, EmbedError, Embedder

log = logging.getLogger(__name__)

CARD_MAX = 600
NOTE_MAX = 500
BATCH = 32  # not 64; measured: a 64-batch blocks a concurrent query ~165 ms (sidecar serializes inference)
BATCH_TIMEOUT_S = 15.0
RETRY_AFTER_S = 60.0
CARD = -1  # chunk index of the card chunk (notes use their index in NodeDoc.notes)
_DATE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}\s*:\s*")


@dataclass(frozen=True)
class SemHit:
    node: str
    sim: float
    # v2.1: (chunk index, cosine) for every chunk of the node, best first. CARD (-1) is the card; any other value
    # is an index into NodeDoc.notes. Not part of equality, so 2.0 comparisons are unchanged.
    chunks: tuple = field(default=(), compare=False)


def model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_id)).strip("_") or "model"


def node_chunks_indexed(n, max_notes: int = 12) -> list[tuple[str, int]]:
    """[(chunk text, chunk index)]: the card (CARD) and one chunk per note. `max_notes` > 0 keeps only the most
    recent notes (2.0); `max_notes` <= 0 embeds every note (v2.1 note_level)."""
    aliases = ", ".join(n.aliases)
    edges = "; ".join(getattr(n, "edges_text", ()) or n.edges)
    card = f"{n.name} ({n.type})."
    if aliases:
        card += f" Also called: {aliases}."
    if edges:
        card += f" Related: {edges}"
    out = [(card[:CARD_MAX], CARD)]
    notes = list(n.notes)
    first = max(0, len(notes) - max_notes) if max_notes > 0 else 0
    for i in range(first, len(notes)):
        body = _DATE.sub("", notes[i]).strip()
        if body:
            out.append((f"{n.name}: {body}"[:NOTE_MAX], i))
    return out


def node_chunks(n, max_notes: int = 12) -> list[str]:
    """Card + one chunk per recent note. Circles, tags and phone are never part of NodeDoc."""
    return [t for t, _ in node_chunks_indexed(n, max_notes)]


def chunk_key(model_id: str, text: str) -> str:
    return hashlib.sha1((model_id + "\0" + text).encode("utf-8")).hexdigest()


def _dot(a: list[float], b: list[float]) -> float:
    # Same products summed in the same order as sum(x * y for ...), so results are bit-identical; about 2x faster.
    return sum(map(operator.mul, a, b))


class SemanticIndex:
    def __init__(self, embedder: Embedder, cache_path: Path, *, max_notes: int = 12,
                 breaker: Optional[Breaker] = None) -> None:
        self.embedder = embedder
        self.model_id = str(getattr(embedder, "model_id", "") or "")
        self.cache_path = Path(cache_path)
        self.max_notes = int(max_notes)
        self.breaker = breaker or Breaker()
        self.last_state: Optional[str] = None  # last semantic_state logged (shared by all sessions)
        self.last_error: Optional[str] = None
        self._lock = threading.Lock()
        self._vecs: dict[str, list[float]] = {}
        self._dim: Optional[int] = None
        self._node_keys: dict[str, tuple[str, ...]] = {}
        self._node_idx: dict[str, tuple[int, ...]] = {}  # chunk index per key in _node_keys (same order)
        self._texts: dict[str, str] = {}
        self._version: Optional[Hashable] = None  # graph CONTENT key (GraphIndex.content_key), not a per-index counter
        self._loaded = False
        self._dirty = False
        self._thread: Optional[threading.Thread] = None
        self._pending = False
        self._failed_at: Optional[float] = None
        self.passage_calls = 0  # number of embed() calls made for passages (tests/diagnostics)

    # ------------------------------------------------------------------ build
    def sync(self, nodes: Mapping[str, object], version: Hashable) -> None:
        """Non-blocking. `version` must be a key of the graph CONTENT (GraphIndex.content_key), so every session
        reading the same graph passes the same value and a shared index never flip-flops between them.
        On a new key: recompute the chunk list, reuse cached vectors (sha1 of model+text), and embed the missing
        ones in ONE background thread (batch 32, 15 s per batch, kind='passage'); then rewrite the cache
        atomically, pruned to the current chunk set. A newer key supersedes."""
        with self._lock:
            if version != self._version:
                node_keys: dict[str, tuple[str, ...]] = {}
                node_idx: dict[str, tuple[int, ...]] = {}
                texts: dict[str, str] = {}
                for name, n in nodes.items():
                    ks: dict[str, int] = {}
                    for t, ci in node_chunks_indexed(n, self.max_notes):
                        k = chunk_key(self.model_id, t)
                        texts[k] = t
                        ks.setdefault(k, ci)  # a duplicate note keeps its first index
                    node_keys[name] = tuple(ks)
                    node_idx[name] = tuple(ks.values())
                self._node_keys, self._node_idx, self._texts = node_keys, node_idx, texts
                self._version = version
                self._pending = True
                self._failed_at = None
            elif not self._pending and self._failed_at is not None and \
                    time.monotonic() - self._failed_at >= RETRY_AFTER_S and self._missing_locked():
                self._pending = True  # retry after a failed build
                self._failed_at = None
            if self._pending and (self._thread is None or not self._thread.is_alive()):
                self._thread = threading.Thread(target=self._worker, name="sarathi-graph-embed", daemon=True)
                self._thread.start()

    def _missing_locked(self) -> list[str]:
        return [k for k in self._texts if k not in self._vecs]

    def _load_cache(self) -> None:
        try:
            with open(self.cache_path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or data.get("model") != self.model_id:
                return  # other model: ignore the file
            dim, items = data.get("dim"), data.get("items")
            if not isinstance(dim, int) or not isinstance(items, dict):
                return
            vecs = {k: [float(x) for x in v] for k, v in items.items()
                    if isinstance(k, str) and isinstance(v, list) and len(v) == dim}
            with self._lock:
                for k, v in vecs.items():
                    self._vecs.setdefault(k, v)
                self._dim = self._dim or dim
        except FileNotFoundError:
            return
        except Exception as e:  # corrupt: ignore and rebuild
            log.warning("sarathi-graph: embedding cache unreadable, rebuilding: %s", type(e).__name__)
            self._dirty = True

    def _write_cache(self) -> None:
        with self._lock:  # references only: rounding/serializing ~1000x384 floats happens outside the lock
            refs = {k: v for k, v in self._vecs.items() if k in self._texts}
            dim = self._dim
        items = {k: [round(x, 6) for x in v] for k, v in refs.items()}  # vectors are never mutated in place
        dim = dim or (len(next(iter(items.values()))) if items else 0)
        d = self.cache_path.parent
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=str(d), prefix=".emb-", suffix=".tmp")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"model": self.model_id, "dim": dim, "items": items}, f, separators=(",", ":"))
            os.replace(tmp, self.cache_path)
            os.chmod(self.cache_path, 0o600)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _worker(self) -> None:
        try:
            if not self._loaded:
                self._loaded = True
                self._load_cache()
            while True:
                with self._lock:
                    if not self._pending:
                        self._thread = None
                        return
                    self._pending = False
                    missing = self._missing_locked()
                    texts = dict(self._texts)
                    pruned = len(self._vecs) != len(set(self._vecs) & set(texts))
                ok = True
                for i in range(0, len(missing), BATCH):
                    with self._lock:
                        if self._pending:  # superseded by a newer version
                            break
                    batch = [k for k in missing[i:i + BATCH] if k in texts]
                    try:
                        self.passage_calls += 1
                        vecs = self.embedder.embed([texts[k] for k in batch], "passage", BATCH_TIMEOUT_S)
                    except EmbedError as e:
                        self.last_error = e.code
                        ok = False
                        break
                    except Exception:
                        self.last_error = "error"
                        ok = False
                        break
                    with self._lock:
                        for k, v in zip(batch, vecs):
                            self._vecs[k] = v
                        self._dim = self._dim or (len(vecs[0]) if vecs else None)
                    self._dirty = True
                with self._lock:
                    if not ok:
                        self._failed_at = time.monotonic()
                    elif not self._pending:  # finished pass on the current chunk set: drop stale vectors in memory
                        if len(self._vecs) != sum(1 for k in self._vecs if k in self._texts):
                            self._vecs = {k: v for k, v in self._vecs.items() if k in self._texts}
                if (self._dirty or pruned) and self._vecs:
                    try:
                        self._write_cache()
                        self._dirty = False
                    except Exception as e:
                        log.warning("sarathi-graph: cannot write embedding cache: %s", type(e).__name__)
        except Exception as e:  # never propagate from the build thread
            log.warning("sarathi-graph: embedding build failed: %s", type(e).__name__)
            with self._lock:
                self._thread = None
                self._failed_at = time.monotonic()

    def wait(self, timeout: float = 30.0) -> bool:
        """Block until the build thread is idle (tests / eval only). True if idle."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                t = self._thread
            if t is None or not t.is_alive():
                return True
            t.join(max(0.0, min(0.05, end - time.monotonic())))
        return False

    # ------------------------------------------------------------------ query
    def building(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def counts(self) -> tuple[int, int]:
        """(nodes with >=1 vector, chunks with a vector) for the current version."""
        with self._lock:
            nodes = sum(1 for ks in self._node_keys.values() if any(k in self._vecs for k in ks))
            chunks = sum(1 for k in self._texts if k in self._vecs)
            return nodes, chunks

    def ready_nodes(self) -> int:
        return self.counts()[0]

    def rank(self, qvec: list[float]) -> list[SemHit]:
        """All nodes that have >=1 vector, sorted desc by max cosine over their chunks. Each hit also carries
        every chunk's (index, cosine), best first (v2.1 note-level selection)."""
        with self._lock:
            table = [(name, [(ci, self._vecs[k]) for k, ci in zip(ks, self._node_idx.get(name, ()))
                             if k in self._vecs])
                     for name, ks in self._node_keys.items()]
        out = []
        for name, vs in table:
            if vs:
                sims = sorted(((ci, _dot(qvec, v)) for ci, v in vs), key=lambda x: (-x[1], x[0]))
                out.append(SemHit(name, sims[0][1], tuple(sims)))
        out.sort(key=lambda h: (-h.sim, h.node))
        return out


def select_semantic(ranked: list[SemHit], *, exclude: set[str], cutoff: float, margin: float,
                    top_k: int, confirm_cutoff: float = 0.0, rare: Optional[Callable[[str], bool]] = None,
                    nbrs: Optional[Callable[[str], Iterable[str]]] = None,
                    graph_aware: bool = False) -> tuple[list[SemHit], dict]:
    """`ranked` excludes only the owner node. Margin is computed over ALL of them (incl. already-injected or
    literal-hit nodes). Accept ranked[i] while sim >= cutoff and sim - next >= margin; stop at the first
    rejection. Accepted hits in `exclude` are dropped silently but still count toward the stop rule.

    v2.1 (all off by default, and then the rule above is unchanged):
    - Two bands. `confirm_cutoff` in (0, cutoff): a node scoring in [confirm_cutoff, cutoff) is accepted only
      if `rare(node)` is true (the message shares a rare graph term with it). Below confirm_cutoff nothing is
      accepted, whatever the word overlap: lexical overlap alone never admits.
    - `graph_aware`: "next" is the best lower-ranked node outside the cluster, where the cluster is every node
      examined so far plus their 1-hop neighbours (`nbrs`). Two neighbours at the top no longer cancel each
      other; both are accepted when top_k allows.
    With either on, diag gains "admit" ([node, band] per accepted rank) and "stop" (why the walk ended)."""
    diag: dict = {"top": [[h.node, round(h.sim, 3)] for h in ranked[:3]],
                  "margin": round(ranked[0].sim - (ranked[1].sim if len(ranked) > 1 else 0.0), 3)
                  if ranked else None}
    confirm = float(confirm_cutoff) if 0.0 < float(confirm_cutoff) < float(cutoff) else 0.0
    v21 = bool(confirm) or bool(graph_aware)
    out: list[SemHit] = []
    admit: list = []
    stop = "top_k"
    cluster: set[str] = set()
    for i in range(min(max(0, int(top_k)), len(ranked))):
        s_i = ranked[i].sim
        if graph_aware:
            cluster.add(ranked[i].node)
            cluster.update(nbrs(ranked[i].node) if nbrs else ())
            s_next = next((h.sim for h in ranked[i + 1:] if h.node not in cluster), 0.0)
        else:
            s_next = ranked[i + 1].sim if i + 1 < len(ranked) else 0.0
        if not v21:
            if s_i < cutoff or s_i - s_next < margin:
                break
        else:
            if s_i - s_next < margin:
                stop = "margin"
                break
            if s_i >= cutoff:
                band = "strong"
            elif confirm and s_i >= confirm:
                if rare is None or not rare(ranked[i].node):
                    stop = "no_rare_term"
                    break
                band = "confirm"
            else:
                stop = "below_cutoff"
                break
            admit.append([ranked[i].node, band])
        if ranked[i].node not in exclude:
            out.append(ranked[i])
    if v21:
        diag["admit"] = admit
        diag["stop"] = stop if len(admit) < len(ranked) else "end"
    return out, diag


# ---------------------------------------------------------------------- shared registry
_REGISTRY: dict[tuple[str, str, str, int], SemanticIndex] = {}
_REG_LOCK = threading.Lock()


def get_index(graph_path: str, socket_path: str, model_id: str, *, factory, cache_dir: Path,
              max_notes: int = 12) -> SemanticIndex:
    """One SemanticIndex (and one build thread) per (graph, socket, model, max_notes), shared by all sessions."""
    key = (str(graph_path), str(socket_path), str(model_id), int(max_notes))
    with _REG_LOCK:
        sem = _REGISTRY.get(key)
        if sem is None:
            for old in [k for k in _REGISTRY if k[:3] == key[:3]]:  # semantic_max_notes changed: drop the stale one
                del _REGISTRY[old]
            sem = SemanticIndex(factory(socket_path, model_id),
                                Path(cache_dir) / f"emb-{model_slug(model_id)}.json", max_notes=max_notes)
            _REGISTRY[key] = sem
        return sem


def reset_registry() -> None:
    with _REG_LOCK:
        _REGISTRY.clear()
