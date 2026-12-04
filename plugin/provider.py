"""SarathiGraphProvider: owner-only, read-only recall over a JSON knowledge graph.

Recall v2: L1 literal (names/aliases, always on) + L2 semantic (local embeddings via the sarathi-embed sidecar).
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from ._compat import MemoryProvider, RecallStatus, is_trivial_prompt
from .decisions import log_event
from .embed_client import EmbedError, SocketEmbedder
from .gate import explain, ids_match, is_owner, owner_allowed
from .index import GraphIndex, NodeDoc
from .literal import LiteralMatcher
from . import semantic as _semantic
from .semantic import select_semantic
from .text import tokenize

log = logging.getLogger(__name__)

HEADER = "[sarathi-graph] Owner's notes possibly relevant to this message:"
CONFIG_FILE = "sarathi-graph.json"
DEFAULT_SKIP_PATTERNS = [r"^\s*\[(system|cron|notification|reminder)\b", r"^\s*(System|Notification)\s*:",
                         r"^\s*<(system|notification)"]
DEFAULTS: dict[str, Any] = {
    "top_k": 3, "max_chars": 1200, "enabled": True,
    "platforms": ["whatsapp"], "owner_chat_ids": [], "owner_node": "",
    "layers": "literal,semantic",
    "literal_min_len": 3, "literal_first_names": True, "literal_stoplist": "",
    "semantic_socket": "~/.hermes/run/sarathi-embed.sock",
    "semantic_model": "BAAI/bge-small-en-v1.5",
    # Measured on 130 real messages (bge-small, no query prefix) with eval/run_eval.py --sweep.
    "semantic_cutoff": 0.70, "semantic_margin": 0.04,
    # 'none_found': skip L2 when L1 matched any node in the message (even one already injected this session).
    "semantic_when_literal": "none_found",
    "semantic_top_k": 1, "semantic_min_words": 4, "semantic_timeout_ms": 250, "semantic_max_notes": 12,
    "skip_patterns": list(DEFAULT_SKIP_PATTERNS),
    "reinject_on_change": False, "max_chars_per_node": 600,
}

SCHEMA: list[dict[str, Any]] = [
    {"key": "graph_path", "description": "Path to the knowledge graph JSON file", "required": True, "type": "text"},
    {"key": "owner_ids", "description": "Owner user ids (phone and <lid>@lid forms), comma-separated",
     "required": True, "type": "text"},
    {"key": "owner_chat_ids", "description": "Owner chat ids (e.g. <lid>@lid), comma-separated; empty = no chat pin",
     "type": "text", "default": ""},
    {"key": "owner_node", "description": "Graph node (name or alias) for the owner; never recalled",
     "type": "text", "default": ""},
    {"key": "top_k", "description": "Max nodes per recall (both layers)", "type": "integer", "default": 3,
     "minimum": 1, "maximum": 10},
    {"key": "max_chars", "description": "Hard character budget", "type": "integer", "default": 1200,
     "minimum": 200, "maximum": 4000},
    {"key": "max_chars_per_node", "description": "Per-node line cap", "type": "integer", "default": 600,
     "minimum": 150, "maximum": 2000},
    {"key": "layers", "description": "Recall layers: 'literal,semantic' or 'literal' (semantic kill switch)",
     "type": "text", "default": "literal,semantic"},
    {"key": "literal_min_len", "description": "Names/aliases shorter than this need exact case",
     "type": "integer", "default": 3, "minimum": 2, "maximum": 6},
    {"key": "literal_first_names", "description": "Unique person first names count as aliases",
     "type": "boolean", "default": True},
    {"key": "literal_stoplist", "description": "Extra words that force exact case, comma-separated",
     "type": "text", "default": ""},
    {"key": "semantic_socket", "description": "Unix socket of the sarathi-embed sidecar", "type": "text",
     "default": "~/.hermes/run/sarathi-embed.sock"},
    {"key": "semantic_model", "description": "Embedding model id; must equal the sidecar's", "type": "text",
     "default": "BAAI/bge-small-en-v1.5"},
    {"key": "semantic_cutoff", "description": "Minimum cosine similarity (calibrate)", "type": "number",
     "default": 0.70, "minimum": 0.5, "maximum": 0.99},
    {"key": "semantic_margin", "description": "Minimum lead over the next node (calibrate)", "type": "number",
     "default": 0.04, "minimum": 0, "maximum": 0.3},
    {"key": "semantic_when_literal",
     "description": "Run semantic recall when the literal layer matched: 'always' or 'none_found' (skip L2)",
     "type": "text", "default": "none_found", "enum": ["always", "none_found"]},
    {"key": "semantic_top_k", "description": "Max semantic nodes per message", "type": "integer", "default": 1,
     "minimum": 0, "maximum": 3},
    {"key": "semantic_min_words", "description": "Skip semantic recall for shorter messages", "type": "integer",
     "default": 4, "minimum": 1, "maximum": 20},
    {"key": "semantic_timeout_ms", "description": "Sidecar query timeout", "type": "integer", "default": 250,
     "minimum": 50, "maximum": 1000},
    {"key": "semantic_max_notes", "description": "Most recent notes embedded per node", "type": "integer",
     "default": 12, "minimum": 1, "maximum": 50},
    {"key": "reinject_on_change", "description": "Re-inject a node in the same session when it changes",
     "type": "boolean", "default": False},
    {"key": "platforms", "description": "Platforms allowed, comma-separated", "type": "text", "default": "whatsapp"},
    {"key": "enabled", "description": "Enable recall", "type": "boolean", "default": True},
]

_INT_KEYS = {"literal_min_len": (2, 6), "semantic_top_k": (0, 3), "semantic_min_words": (1, 20),
             "semantic_timeout_ms": (50, 1000), "semantic_max_notes": (1, 50), "max_chars_per_node": (150, 2000)}
_FLOAT_KEYS = {"semantic_cutoff": (0.5, 0.99), "semantic_margin": (0.0, 0.3)}
_BOOL_KEYS = ("literal_first_names", "reinject_on_change")
_ENUM_KEYS = {"semantic_when_literal": ("always", "none_found")}
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_FENCE = re.compile(r"```.*?(?:```|$)", re.S)


def _as_list(v: Any) -> list[str]:
    if isinstance(v, str):
        v = v.split(",")
    return [str(x).strip() for x in (v or []) if str(x).strip()]


def _as_bool(v: Any) -> bool:
    return (v.strip().lower() in ("1", "true", "yes", "on")) if isinstance(v, str) else bool(v)


def _coerce(values: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if values.get("graph_path"):
        out["graph_path"] = str(values["graph_path"])
    if "owner_ids" in values:
        out["owner_ids"] = _as_list(values["owner_ids"])
    if "owner_chat_ids" in values:
        out["owner_chat_ids"] = _as_list(values["owner_chat_ids"])
    if "owner_node" in values:
        out["owner_node"] = str(values["owner_node"] or "").strip()
    if "top_k" in values:
        out["top_k"] = min(10, max(1, int(values["top_k"])))
    if "max_chars" in values:
        out["max_chars"] = min(4000, max(200, int(values["max_chars"])))
    if "show_indicator" in values:
        out["show_indicator"] = values["show_indicator"] is True
    if "platforms" in values:
        out["platforms"] = [x.lower() for x in _as_list(values["platforms"])]
    if "enabled" in values:
        out["enabled"] = _as_bool(values["enabled"])
    # v1 ranking keys (min_score, exact_boost, min_terms, relative_cutoff) are accepted and ignored.
    # v2 keys: an invalid value falls back to the default for that key only.
    if "layers" in values and isinstance(values["layers"], (str, list, tuple)):  # e.g. `true`: keep the default
        ls = [x.lower() for x in _as_list(values["layers"]) if x.lower() in ("literal", "semantic")]
        out["layers"] = ",".join(dict.fromkeys(["literal", *ls]))  # literal is always on
    for k, (lo, hi) in _INT_KEYS.items():
        if k in values:
            try:
                out[k] = min(hi, max(lo, int(values[k])))
            except (TypeError, ValueError):
                pass
    for k, (lo, hi) in _FLOAT_KEYS.items():
        if k in values:
            try:
                f = float(values[k])
                if f == f:  # not NaN
                    out[k] = min(hi, max(lo, f))
            except (TypeError, ValueError):
                pass
    for k in _BOOL_KEYS:
        if k in values:
            out[k] = _as_bool(values[k])
    for k, allowed in _ENUM_KEYS.items():  # an unknown value keeps the default for that key
        if k in values and isinstance(values[k], str) and values[k].strip().lower() in allowed:
            out[k] = values[k].strip().lower()
    if "literal_stoplist" in values and isinstance(values["literal_stoplist"], (str, list, tuple)):
        out["literal_stoplist"] = ",".join(_as_list(values["literal_stoplist"]))
    for k in ("semantic_socket", "semantic_model"):
        if k in values and isinstance(values[k], str) and values[k].strip():
            out[k] = values[k].strip()
    if "skip_patterns" in values:
        v = values["skip_patterns"]
        if isinstance(v, str):
            v = [v]
        if isinstance(v, list):
            out["skip_patterns"] = [x for x in v if isinstance(x, str) and x]
    return out


def load_config(hermes_home: str) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    try:
        with open(Path(hermes_home) / CONFIG_FILE, encoding="utf-8") as f:
            cfg.update(_coerce(json.load(f)))
    except Exception:
        pass
    return cfg


def _cfg_key(home: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(Path(home) / CONFIG_FILE)
        return (st.st_mtime_ns, st.st_size)
    except Exception:
        return None


_PAT_CACHE: dict[tuple[str, ...], tuple[list[re.Pattern], int]] = {}


def compile_patterns(pats: Any) -> tuple[list[re.Pattern], int]:
    """Compile skip_patterns; invalid regexes are dropped one at a time. Returns (compiled, n_invalid)."""
    key = tuple(p for p in (pats or []) if isinstance(p, str))
    hit = _PAT_CACHE.get(key)
    if hit is None:
        good, bad = [], 0
        for p in key:
            try:
                good.append(re.compile(p))
            except re.error:
                bad += 1
        hit = _PAT_CACHE[key] = (good, bad)
    return hit


def semantic_query(text: str) -> str:
    """Query text sent to the sidecar: no URLs, no fenced code, at most 1000 chars."""
    t = _FENCE.sub(" ", str(text or ""))
    t = _URL.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()[:1000]


def word_count(text: str) -> int:
    return len(_URL.sub(" ", str(text or "")).split())


def _sorted_notes(notes: tuple[str, ...]) -> list[str]:
    """Newest first: reverse append order; if every note has a YYYY-MM-DD prefix, sort by it (stable)."""
    rev = list(reversed(notes))
    dated = [re.match(r"^\s*(\d{4}-\d{2}-\d{2})", n) for n in rev]
    if rev and all(dated):
        order = sorted(range(len(rev)), key=lambda i: dated[i].group(1), reverse=True)  # type: ignore[union-attr]
        return [rev[i] for i in order]
    return rev


def _line(n: NodeDoc, cap: int = 600) -> str:
    head = n.type + (f"; aka {', '.join(n.aliases)}" if n.aliases else "")
    line = f"- {n.name} ({head}): {'; '.join(_sorted_notes(n.notes))}"
    line += f" | {'; '.join(n.edges)}" if n.edges else ""
    if len(line) > cap:
        line = line[:max(1, cap - 1)] + "…"
    return line


def _fit(lines: list[str], max_chars: int) -> tuple[list[str], int]:
    """Return (lines that fit, how many of them are complete/untruncated)."""
    out: list[str] = []
    full = 0
    total = len(HEADER)
    for ln in lines:
        if total + 1 + len(ln) <= max_chars:
            out.append(ln)
            full += 1
            total += 1 + len(ln)
            continue
        room = max_chars - total - 1
        if room >= 80:
            out.append(ln[:room - 1] + "…")
        break
    return out, full


@dataclasses.dataclass
class _Sess:
    """All state for one session id; sessions never share gate, dedupe or init data."""
    allowed: bool = False
    cfg: dict = dataclasses.field(default_factory=lambda: dict(DEFAULTS))
    home: str = ""
    stamp: Optional[tuple[int, int]] = None
    kw: dict = dataclasses.field(default_factory=dict)
    ids: list = dataclasses.field(default_factory=list)
    index: Optional[GraphIndex] = None
    injected: dict = dataclasses.field(default_factory=dict)
    denied_logged: bool = False
    matcher: Optional[LiteralMatcher] = None
    matcher_ver: int = -1
    matcher_cfg: Optional[tuple] = None
    warned_patterns: bool = False


def _default_factory(socket_path: str, model_id: str) -> SocketEmbedder:
    return SocketEmbedder(socket_path, model_id)


class SarathiGraphProvider(MemoryProvider):
    def __init__(self, config: Optional[Mapping[str, Any]] = None, *,
                 embedder_factory: Optional[Callable[[str, str], Any]] = None) -> None:
        self._overrides = dict(config or {})
        self._sessions: dict[str, _Sess] = {}
        self._session_id = ""  # id given at the latest initialize/switch; fallback only
        self._last_count = 0
        self._embedder_factory = embedder_factory or _default_factory

    @property
    def _index(self) -> Optional[GraphIndex]:
        s = self._sessions.get(self._session_id)
        return s.index if s else None

    @property
    def _cfg(self) -> dict[str, Any]:
        s = self._sessions.get(self._session_id)
        return s.cfg if s else dict(DEFAULTS)

    @property
    def name(self) -> str:
        return "sarathi-graph"

    def is_available(self) -> bool:
        return True

    def unavailable_reason(self) -> str:
        return ""

    def _close_gate(self, sid: str, why: str) -> None:
        s = self._sessions.get(sid)
        if s and s.allowed:
            log.info("sarathi-graph: gate closed (%s)", why)
            s.allowed = False
            self._log(s, sid, {"event": "gate_closed", "reason": why.replace(" ", "_")})

    @staticmethod
    def _log(st: Optional[_Sess], sid: str, event: dict) -> None:
        try:
            if st is not None and st.home:
                log_event(st.home, {**event, "session_id": sid})
        except Exception:
            pass

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        self._session_id = session_id
        st = _Sess(kw=dict(kwargs), ids=[kwargs.get("user_id"), kwargs.get("user_id_alt")],
                   home=str(kwargs.get("hermes_home") or ""))
        old = self._sessions.get(session_id)
        self._sessions[session_id] = st  # only this session's slot is touched
        if old is not None and old.index is not None and not any(
                s.index is old.index for s in self._sessions.values()):
            old.index.close()
        try:
            if not st.home:
                raise ValueError("no hermes_home; refusing to read config from cwd")
            cfg = load_config(st.home)
            cfg.update(_coerce(self._overrides))
            st.cfg = cfg
            st.stamp = _cfg_key(st.home)
            st.allowed = owner_allowed(cfg, kwargs)
            try:
                reason = explain(cfg, kwargs)
            except Exception:
                reason = "error"
            ev = {"event": "init", "allowed": st.allowed, "reason": reason}
            if not st.allowed:  # diagnostic: SHAPES only (digits masked), never real ids
                mask = lambda v: re.sub(r"\d", "N", str(v))[:60] if v not in (None, "") else None
                ev["shape"] = {"keys": sorted(k for k in kwargs if k in ("user_id", "user_id_alt", "chat_id", "chat_type", "gateway_session_key", "platform", "agent_context", "parent_session_id")),
                               "platform": kwargs.get("platform"), "ctx": kwargs.get("agent_context"), "chat_id": mask(kwargs.get("chat_id")),
                               "key": mask(kwargs.get("gateway_session_key")), "user_id": mask(kwargs.get("user_id")), "chat_type": kwargs.get("chat_type")}
            self._log(st, session_id, ev)
            if st.allowed and cfg.get("graph_path"):
                st.index = GraphIndex(Path(str(cfg["graph_path"])).expanduser())
                st.index.refresh()
        except Exception as e:
            log.error("sarathi-graph init failed: %s", e)
            st.allowed, st.index = False, None
            self._log(st, session_id, {"event": "init", "allowed": False, "reason": "init_error"})

    def _recheck_config(self, st: _Sess, sid: str = "") -> None:
        """Config reload may only close the gate, never open it."""
        key = _cfg_key(st.home)
        if key == st.stamp:
            return
        st.stamp = key
        cfg = load_config(st.home)
        cfg.update(_coerce(self._overrides))
        if owner_allowed(cfg, st.kw):
            st.cfg = cfg
        else:
            st.allowed = False
            log.info("sarathi-graph: gate closed (config reload)")
            try:
                why = explain(cfg, st.kw)
            except Exception:
                why = "error"
            self._log(st, sid, {"event": "gate_closed", "reason": "config_reload:" + why})

    def on_turn_start(self, turn_number: int, message: str, **kwargs: Any) -> None:
        sid = kwargs.get("session_id") or self._session_id
        try:
            author = kwargs.get("author_id")
            st = self._sessions.get(sid)
            if author is None or st is None:
                return
            owners = _as_list(st.cfg.get("owner_ids"))
            if not (is_owner(owners, author) or any(ids_match(i, author) for i in st.ids)):
                self._close_gate(sid, "non-owner author")
        except Exception:
            self._close_gate(sid, "on_turn_start error")

    def system_prompt_block(self) -> str:
        return ""

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        return json.dumps({"error": "sarathi-graph exposes no tools"})

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        return None  # never builds or caches graph text

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self._last_count = 0
        try:
            return self._prefetch(query, session_id or self._session_id)
        except Exception as e:
            log.warning("sarathi-graph prefetch failed: %s", e)
            self._last_count = 0
            return ""

    def _log_denied(self, st: Optional[_Sess], sid: str) -> None:
        if st is not None and not st.denied_logged:
            st.denied_logged = True
            self._log(st, sid, {"event": "recall_denied"})

    # ------------------------------------------------------------------ recall
    def _matcher(self, st: _Sess, idx: GraphIndex, nodes: Mapping[str, NodeDoc]) -> LiteralMatcher:
        c = st.cfg
        ckey = (str(c.get("owner_node") or ""), int(c["literal_min_len"]), bool(c["literal_first_names"]),
                str(c.get("literal_stoplist") or ""))
        if st.matcher is None or st.matcher_ver != idx.version or st.matcher_cfg != ckey:
            st.matcher = LiteralMatcher(nodes, owner_node=ckey[0], min_len=ckey[1], first_names=ckey[2],
                                        extra_stop=_as_list(ckey[3]))
            st.matcher_ver, st.matcher_cfg = idx.version, ckey
        return st.matcher

    def _sem_index(self, st: _Sess) -> "_semantic.SemanticIndex":
        c = st.cfg
        return _semantic.get_index(
            str(Path(str(c["graph_path"])).expanduser()), str(c["semantic_socket"]), str(c["semantic_model"]),
            factory=self._embedder_factory, cache_dir=Path(st.home) / "cache" / "sarathi-graph",
            max_notes=int(c["semantic_max_notes"]))

    def _sem_state(self, st: _Sess, sid: str, sem: Any, state: str) -> None:
        if sem is None or sem.last_state == state:
            return
        sem.last_state = state
        n, m = sem.counts()
        self._log(st, sid, {"event": "semantic_state", "state": state, "nodes": n, "chunks": m})

    def _prefetch(self, query: str, sid: str) -> str:
        st = self._sessions.get(sid)  # served only if ITS OWN initialize passed the gate
        if st is None or not st.allowed or st.index is None:
            self._log_denied(st, sid)
            return ""
        idx = st.index
        t0 = time.perf_counter()
        self._recheck_config(st, sid)
        if not st.allowed:
            self._log_denied(st, sid)
            return ""
        if is_trivial_prompt(query):
            return ""
        idx.refresh()
        nodes, gkey = idx.snapshot_keyed()
        if not nodes:
            return ""
        c = st.cfg
        top_k = int(c["top_k"])
        qtokens = len(tokenize(query))
        qinfo = {"query_chars": len(query), "query_tokens": qtokens}

        pats, bad = compile_patterns(c.get("skip_patterns"))
        if bad and not st.warned_patterns:
            st.warned_patterns = True
            self._log(st, sid, {"event": "config_warning", "key": "skip_patterns", "invalid": bad})
        if any(p.search(query) for p in pats):
            self._log(st, sid, {"event": "recall_empty", "skip": "notification",
                                "semantic": {"status": "notification"}, "literal": {"n": 0, "ambiguous": 0},
                                **qinfo, "ms": round((time.perf_counter() - t0) * 1000, 1)})
            return ""

        matcher = self._matcher(st, idx, nodes)
        owners = matcher.owner_names()
        semantic_on = "semantic" in _as_list(c.get("layers", "literal,semantic"))
        sem = None
        if semantic_on:
            try:
                sem = self._sem_index(st)
                sem.sync(nodes, gkey)  # non-blocking; content key, shared by every session on this graph
            except Exception as e:
                log.warning("sarathi-graph: semantic sync failed: %s", type(e).__name__)
                sem = None

        reinject = bool(c.get("reinject_on_change"))
        seen = {nm for nm, sig in st.injected.items()
                if not reinject or (nm in nodes and nodes[nm].sig == sig)}

        # L1 literal (lit_any includes nodes already injected earlier in this session)
        lit_any = [h for h in matcher.match(query) if h.node in nodes]
        lit = [h for h in lit_any if h.node not in seen][:top_k]
        skip_on_literal = bool(lit_any) and c.get("semantic_when_literal", "none_found") != "always"

        # L2 semantic
        sem_hits: list = []
        sinfo: dict[str, Any] = {}
        want = min(int(c["semantic_top_k"]), top_k - len(lit))
        if not semantic_on or int(c["semantic_top_k"]) <= 0:
            sinfo["status"] = "off"
        elif skip_on_literal:
            sinfo["status"] = "literal_hit"
        elif sem is None:
            sinfo["status"] = "error"
        elif want <= 0:
            sinfo["status"] = "full"
        elif word_count(query) < int(c["semantic_min_words"]):
            sinfo["status"] = "short"
        elif sem.ready_nodes() == 0:
            sinfo["status"] = "no_vectors"
            self._sem_state(st, sid, sem, "building" if sem.building() else (sem.last_error or "down"))
        elif sem.breaker.is_open():
            sinfo["status"] = "breaker_open"
        else:
            ts = time.perf_counter()
            try:
                qv = sem.embedder.embed([semantic_query(query)], "query", int(c["semantic_timeout_ms"]) / 1000.0)[0]
                sem.breaker.success()
                ranked = [h for h in sem.rank(qv) if h.node not in owners and h.node in nodes]
                sem_hits, diag = select_semantic(
                    ranked, exclude=seen | {h.node for h in lit}, cutoff=float(c["semantic_cutoff"]),
                    margin=float(c["semantic_margin"]), top_k=want)
                sinfo.update(status="ok", **diag)
                self._sem_state(st, sid, sem, "building" if sem.building() else "ready")
            except EmbedError as e:
                sinfo["status"] = e.code
                if e.code == "timeout" and sem.building():
                    pass  # queued behind a passage batch (sidecar runs one inference at a time): not a sidecar fault
                elif sem.breaker.failure():
                    self._sem_state(st, sid, sem, "breaker_open")
                elif e.code in ("down", "model_mismatch"):
                    self._sem_state(st, sid, sem, e.code)
            except Exception:
                sinfo["status"] = "error"
                sem.breaker.failure()
            sinfo["ms"] = round((time.perf_counter() - ts) * 1000, 1)

        picked: list[tuple[NodeDoc, float, str]] = [(nodes[h.node], 1.0, "literal") for h in lit]
        picked += [(nodes[h.node], round(h.sim, 3), "semantic") for h in sem_hits]
        cap = int(c["max_chars_per_node"])
        lines, full = _fit([_line(n, cap) for n, _, _ in picked], int(c["max_chars"]))
        linfo = {"n": len(lit), "ambiguous": matcher.ambiguous}
        ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info("sarathi-graph recall: %s", [(n.name, s, layer) for n, s, layer in picked[:len(lines)]])
        if not lines:
            self._log(st, sid, {"event": "recall_empty", "semantic": sinfo, "literal": linfo, **qinfo, "ms": ms})
            return ""
        for n, _, _ in picked[:full]:  # truncated lines stay eligible for later turns
            st.injected[n.name] = n.sig
        self._last_count = len(lines)
        out = "\n".join([HEADER, *lines])
        self._log(st, sid, {"event": "recall", "n_results": len(lines),
                            "results": [[n.name, s, layer] for n, s, layer in picked[:len(lines)]],
                            "semantic": sinfo, "literal": linfo, **qinfo, "chars": len(out), "ms": ms})
        return out

    def recall_status(self) -> Optional[RecallStatus]:
        # The "recalled N memories" chat indicator is off unless config show_indicator is true.
        if not self._show_indicator():
            return None
        return RecallStatus("sarathi-graph", self._last_count) if self._last_count > 0 else None

    def _show_indicator(self) -> bool:
        try:
            st = self._sessions.get(self._session_id)
            return bool(st is not None and st.cfg.get("show_indicator", False) is True)
        except Exception:
            return False

    def on_session_switch(self, new_session_id: str, *, parent_session_id: str = "",
                          reset: bool = False, rewound: bool = False, **kwargs: Any) -> None:
        parent = self._sessions.get(parent_session_id or self._session_id)
        self._session_id = new_session_id
        cur = self._sessions.get(new_session_id)
        if cur is None:
            # a new id inherits only from a gated old/parent session; otherwise it stays unknown (denied)
            if parent is not None and parent.allowed:
                self._sessions[new_session_id] = _Sess(
                    allowed=True, cfg=parent.cfg, home=parent.home, stamp=parent.stamp,
                    kw=dict(parent.kw), ids=list(parent.ids), index=parent.index)
        elif reset or rewound:
            cur.injected = {}

    def shutdown(self) -> None:
        closed: set[int] = set()
        for s in self._sessions.values():
            if s.index is not None and id(s.index) not in closed:
                closed.add(id(s.index))
                s.index.close()

    def get_config_schema(self) -> list[dict[str, Any]]:
        return [dict(f) for f in SCHEMA]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        data = _coerce(values)
        os.makedirs(hermes_home, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=hermes_home, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, Path(hermes_home) / CONFIG_FILE)
