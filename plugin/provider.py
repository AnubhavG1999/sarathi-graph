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
from . import banglish as _banglish
from . import recall as _recall
from .decisions import log_event
from .embed_client import EmbedError, SocketEmbedder
from .gate import explain, ids_match, is_owner, owner_allowed
from .index import GraphIndex, NodeDoc
from .literal import LiteralMatcher
from . import semantic as _semantic
from .recall import HEADER, semantic_query, word_count  # noqa: F401  (re-exported for callers and the eval)
from .text import tokenize

log = logging.getLogger(__name__)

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
    # v2.1 staged pipeline. Every default reproduces 2.0 exactly (tests/test_v21_equivalence.py).
    "note_level": False, "semantic_confirm_cutoff": 0.0, "margin_graph_aware": False,
    "neighbour_expansion": False, "session_focus": False, "query_concat_previous": False,
    "banglish_skeleton": False, "gloss_file": "",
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
    {"key": "note_level", "description": "Embed every note; inject the matched notes first; dedupe per note",
     "type": "boolean", "default": False},
    {"key": "semantic_confirm_cutoff",
     "description": "Lower edge of the confirm band (needs a shared rare term); 0 = off; must be below the cutoff",
     "type": "number", "default": 0.0, "minimum": 0, "maximum": 0.99},
    {"key": "margin_graph_aware", "description": "Margin against the best non-neighbour; neighbours form a cluster",
     "type": "boolean", "default": False},
    {"key": "neighbour_expansion",
     "description": "On a literal hit, consider that node's neighbours (at most 1 extra) instead of skipping L2",
     "type": "boolean", "default": False},
    {"key": "session_focus",
     "description": "Short or pronoun messages search the last recalled nodes and their neighbours",
     "type": "boolean", "default": False},
    {"key": "query_concat_previous",
     "description": "Embed the previous owner message with a message shorter than semantic_min_words",
     "type": "boolean", "default": False},
    {"key": "banglish_skeleton", "description": "Match names by spelling skeleton; split glued case suffixes",
     "type": "boolean", "default": False},
    {"key": "gloss_file", "description": "Gloss lexicon file appended to the embedded query; empty = off",
     "type": "text", "default": ""},
    {"key": "platforms", "description": "Platforms allowed, comma-separated", "type": "text", "default": "whatsapp"},
    {"key": "enabled", "description": "Enable recall", "type": "boolean", "default": True},
]

_INT_KEYS = {"literal_min_len": (2, 6), "semantic_top_k": (0, 3), "semantic_min_words": (1, 20),
             "semantic_timeout_ms": (50, 1000), "semantic_max_notes": (1, 50), "max_chars_per_node": (150, 2000)}
_FLOAT_KEYS = {"semantic_cutoff": (0.5, 0.99), "semantic_margin": (0.0, 0.3)}
_BOOL_KEYS = ("literal_first_names", "reinject_on_change", "note_level", "margin_graph_aware",
              "neighbour_expansion", "session_focus", "query_concat_previous", "banglish_skeleton")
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
    if "semantic_confirm_cutoff" in values:  # 0 (or less) = off; otherwise clamped to [0.5, 0.99]
        try:
            f = float(values["semantic_confirm_cutoff"])
            if f == f:
                out["semantic_confirm_cutoff"] = 0.0 if f <= 0 else min(0.99, max(0.5, f))
        except (TypeError, ValueError):
            pass
    if "gloss_file" in values and isinstance(values["gloss_file"], str):
        out["gloss_file"] = values["gloss_file"].strip()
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


def _sorted_notes(notes: tuple[str, ...]) -> list[str]:
    """Newest first: reverse append order; if every note has a YYYY-MM-DD prefix, sort by it (stable)."""
    return [notes[i] for i in _recall.sorted_note_idx(notes)]


_line = _recall.line_v20  # 2.0 node line (kept under its old name for callers)
_fit = _recall.fit


class _ProviderBackend(_recall.Backend):
    """The provider's semantic backend: sidecar query embedding with the 2.0 breaker and state logging."""

    def __init__(self, prov: "SarathiGraphProvider", st: "_Sess", sid: str, sem: Any,
                 nodes: Mapping[str, NodeDoc], owners: frozenset) -> None:
        self.prov, self.st, self.sid, self.sem, self.nodes, self.owners = prov, st, sid, sem, nodes, owners
        self.last_rank_ms = None

    def present(self) -> bool:
        return self.sem is not None

    def ready_status(self) -> Optional[str]:
        sem = self.sem
        if sem.ready_nodes() == 0:
            self.prov._sem_state(self.st, self.sid, sem, "building" if sem.building() else (sem.last_error or "down"))
            return "no_vectors"
        if sem.breaker.is_open():
            return "breaker_open"
        return None

    def rank(self, text: str) -> list:
        sem, c = self.sem, self.st.cfg
        try:
            qv = sem.embedder.embed([text], "query", int(c["semantic_timeout_ms"]) / 1000.0)[0]
            sem.breaker.success()
            tr = time.perf_counter()
            ranked = [h for h in sem.rank(qv) if h.node not in self.owners and h.node in self.nodes]
            self.last_rank_ms = round((time.perf_counter() - tr) * 1000, 2)
        except EmbedError as e:
            if e.code == "timeout" and sem.building():
                pass  # queued behind a passage batch (sidecar runs one inference at a time): not a sidecar fault
            elif sem.breaker.failure():
                self.prov._sem_state(self.st, self.sid, sem, "breaker_open")
            elif e.code in ("down", "model_mismatch"):
                self.prov._sem_state(self.st, self.sid, sem, e.code)
            raise
        except Exception:
            sem.breaker.failure()
            raise
        self.prov._sem_state(self.st, self.sid, sem, "building" if sem.building() else "ready")
        return ranked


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
    # v2.1, RAM only, per session; cleared on gate close and on reset/rewind
    injected_notes: set = dataclasses.field(default_factory=set)
    focus: list = dataclasses.field(default_factory=list)
    prev_query: str = ""
    warned_gloss: bool = False

    def clear_context(self) -> None:
        self.focus = []
        self.prev_query = ""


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
        if s is not None:
            s.clear_context()  # session focus and the previous message never outlive an open gate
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
            st.clear_context()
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
                str(c.get("literal_stoplist") or ""), bool(c.get("banglish_skeleton")))
        if st.matcher is None or st.matcher_ver != idx.version or st.matcher_cfg != ckey:
            st.matcher = LiteralMatcher(nodes, owner_node=ckey[0], min_len=ckey[1], first_names=ckey[2],
                                        extra_stop=_as_list(ckey[3]), skeleton=ckey[4])
            st.matcher_ver, st.matcher_cfg = idx.version, ckey
        return st.matcher

    def _sem_index(self, st: _Sess) -> "_semantic.SemanticIndex":
        c = st.cfg
        return _semantic.get_index(
            str(Path(str(c["graph_path"])).expanduser()), str(c["semantic_socket"]), str(c["semantic_model"]),
            factory=self._embedder_factory, cache_dir=Path(st.home) / "cache" / "sarathi-graph",
            max_notes=0 if c.get("note_level") else int(c["semantic_max_notes"]))  # 0 = every note

    def _gloss(self, st: _Sess, sid: str) -> Optional[Callable[[str], str]]:
        """Query gloss function from `gloss_file`, or None when the key is empty. A relative path is taken from
        hermes_home. An unreadable file glosses nothing and is logged once (never its path or contents)."""
        raw = str(st.cfg.get("gloss_file") or "").strip()
        if not raw:
            return None
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = Path(st.home) / p
        lex, ok = _banglish.load_gloss(str(p))
        if not ok and not st.warned_gloss:
            st.warned_gloss = True
            self._log(st, sid, {"event": "config_warning", "key": "gloss_file", "invalid": 1})
        return (lambda text: _banglish.gloss_query(text, lex)) if lex else None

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

        backend = _ProviderBackend(self, st, sid, sem, nodes, owners)
        aux = _recall.graph_aux(nodes, gkey) if float(c.get("semantic_confirm_cutoff") or 0) > 0 else None
        view = _recall.SessionView(injected=dict(st.injected), injected_notes=frozenset(st.injected_notes),
                                   focus=tuple(st.focus), prev_query=st.prev_query)
        res = _recall.run(query, nodes=nodes, matcher=matcher, cfg=c, sess=view, backend=backend, aux=aux,
                          gloss=self._gloss(st, sid))
        if c.get("query_concat_previous"):
            st.prev_query = semantic_query(query)  # RAM only; cleared on gate close and reset
        else:
            st.prev_query = ""
        picked, lines, full, sinfo, linfo = res.picked, res.lines, res.full, res.sinfo, res.linfo
        ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info("sarathi-graph recall: %s", [(p.node.name, p.score, p.layer) for p in picked[:len(lines)]])
        if not lines:
            self._log(st, sid, {"event": "recall_empty", "semantic": sinfo, "literal": linfo, **qinfo, "ms": ms})
            return ""
        # truncated lines stay eligible for later turns (node level); notes that fully appeared are marked
        _recall.commit(res, injected=st.injected, injected_notes=st.injected_notes, focus=st.focus,
                       session_focus=bool(c.get("session_focus")))
        self._last_count = len(lines)
        out = "\n".join([HEADER, *lines])
        ev: dict[str, Any] = {"event": "recall", "n_results": len(lines),
                              "results": [[p.node.name, p.score, p.layer] for p in picked[:len(lines)]],
                              "semantic": sinfo, "literal": linfo, **qinfo, "chars": len(out), "ms": ms}
        if c.get("note_level"):
            ev["notes"] = res.note_idx  # note indexes per result line; never note text
        self._log(st, sid, ev)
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
            cur.injected_notes = set()
            cur.clear_context()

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
