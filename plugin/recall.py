"""Staged recall pipeline (v2.1). Standard library only; no file, socket or log I/O of its own.

The provider owns the gate, config reload, the sidecar client and the decision log. It hands this module one
message plus a read-only view of the session, and gets back what to inject and why. eval/run_eval.py calls the
same function, so the eval scores exactly what production would inject.

Stages:
1. Candidates: literal hits (exact, and skeleton when banglish_skeleton is on); semantic chunk scores; with
   neighbour_expansion, the 1-hop neighbours of literal hits; with session_focus, the session's focus nodes
   and their neighbours.
2. Scoring: cosine per node and per note chunk; rare-term overlap (IDF over the graph) for the confirm band.
3. Admission (semantic.select_semantic): strong band, optional confirm band, optional graph-aware margin.
   This is the only place that decides silence.
4. Packing: 2.0 node lines, or with note_level the matched notes first (at most 2), then the newest notes while
   the per-node cap lasts, then edges; then the block budget.

With every v2.1 key at its default the result is identical to 2.0 (tests/test_v21_equivalence.py).
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .embed_client import EmbedError
from .index import NodeDoc
from .semantic import CARD, SemHit, select_semantic
from .text import terms, tokenize

HEADER = "[sarathi-graph] Owner's notes possibly relevant to this message:"
FOCUS_MAX = 3            # nodes kept in a session's focus
NOTE_MATCH_MAX = 2       # matched notes rendered first
PRONOUN_MAX_WORDS = 12   # a message with a pronoun and at most this many words uses the focus scope
RARE_DF_FRACTION = 0.10  # a term is rare when at most max(2, 10% of nodes) contain it
PRONOUNS = frozenset("""
he she him her his hers they them their theirs himself herself themselves
oke tar ora oder ader tader tini uni unar
woh wo uska uski uske usko unka unki unke unko unhe
""".split())
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_FENCE = re.compile(r"```.*?(?:```|$)", re.S)
_DATED = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})")


# ------------------------------------------------------------------------------------------------ text helpers
def semantic_query(text: str) -> str:
    """Query text sent to the sidecar: no URLs, no fenced code, at most 1000 chars."""
    t = _FENCE.sub(" ", str(text or ""))
    t = _URL.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()[:1000]


def word_count(text: str) -> int:
    return len(_URL.sub(" ", str(text or "")).split())


def note_id(node: str, note: str) -> str:
    """Stable id of one note: a hash of node name and note text (never the text itself)."""
    return hashlib.sha1((node + "\0" + note).encode("utf-8")).hexdigest()[:12]


def sorted_note_idx(notes: Sequence[str]) -> list[int]:
    """Indexes, newest first: reverse append order; if every note has a YYYY-MM-DD prefix, sort by it (stable)."""
    rev = list(range(len(notes) - 1, -1, -1))
    dated = [_DATED.match(notes[i]) for i in rev]
    if rev and all(dated):
        order = sorted(range(len(rev)), key=lambda j: dated[j].group(1), reverse=True)  # type: ignore[union-attr]
        return [rev[j] for j in order]
    return rev


def line_v20(n: NodeDoc, cap: int = 600) -> str:
    """2.0 node line: every note newest first, then edges, cut at `cap`."""
    head = n.type + (f"; aka {', '.join(n.aliases)}" if n.aliases else "")
    line = f"- {n.name} ({head}): {'; '.join(n.notes[i] for i in sorted_note_idx(n.notes))}"
    line += f" | {'; '.join(n.edges)}" if n.edges else ""
    if len(line) > cap:
        line = line[:max(1, cap - 1)] + "…"
    return line


def line_notes(n: NodeDoc, matched: Sequence[int], filler: Sequence[int], cap: int = 600) -> tuple[str, list[int]]:
    """Note-level node line: `matched` notes always (in order), then `filler` notes while the whole line, edges
    included, stays within `cap` (whole notes only), then edges. Returns (line, note indexes rendered)."""
    head = n.type + (f"; aka {', '.join(n.aliases)}" if n.aliases else "")
    pre = f"- {n.name} ({head}): "
    edges = f" | {'; '.join(n.edges)}" if n.edges else ""
    chosen = list(matched)
    body = "; ".join(n.notes[i] for i in chosen)
    for i in filler:
        trial = (body + "; " + n.notes[i]) if body else n.notes[i]
        if len(pre) + len(trial) + len(edges) > cap:
            break
        chosen.append(i)
        body = trial
    line = pre + body + edges
    if len(line) > cap:
        line = line[:max(1, cap - 1)] + "…"
    return line, chosen


def fit(lines: list[str], max_chars: int) -> tuple[list[str], int]:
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


# ------------------------------------------------------------------------------------------------ graph aux
@dataclass
class GraphAux:
    """Per-graph-content data: document frequency of terms and the rare-term threshold."""
    df: dict
    rare_max_df: int

    def rare_terms(self, qterms: Iterable[str]) -> frozenset:
        return frozenset(t for t in qterms if 0 < self.df.get(t, 0) <= self.rare_max_df)


_AUX: dict[str, GraphAux] = {}


def graph_aux(nodes: Mapping[str, NodeDoc], key: str) -> GraphAux:
    aux = _AUX.get(key)
    if aux is None:
        df: dict[str, int] = {}
        for n in nodes.values():
            for t in n.terms:
                df[t] = df.get(t, 0) + 1
        aux = GraphAux(df, max(2, int(math.floor(RARE_DF_FRACTION * len(nodes) + 0.5))))
        if len(_AUX) >= 8:
            _AUX.clear()
        _AUX[key] = aux
    return aux


# ------------------------------------------------------------------------------------------------ session / io
@dataclass
class SessionView:
    """What the pipeline reads about the session. It never mutates it; the caller commits a Result."""
    injected: Mapping[str, str] = field(default_factory=dict)     # node name -> sig when injected (2.0)
    injected_notes: frozenset = frozenset()                       # note ids injected (note_level)
    focus: tuple = ()                                             # recent recalled node names, oldest first
    prev_query: str = ""                                          # previous owner message (query_concat_previous)


class Backend:
    """Semantic backend interface. `present()` is False when the semantic index could not be set up (status
    'error'); `ready_status()` returns 'no_vectors' / 'breaker_open' / None; `rank(text)` embeds the text and
    returns ranked hits (owner excluded), raising EmbedError on sidecar problems. `last_rank_ms` is the
    duration of the pure ranking step of the last successful call."""
    last_rank_ms: Optional[float] = None

    def present(self) -> bool:
        return False

    def ready_status(self) -> Optional[str]:
        return "error"

    def rank(self, text: str) -> list[SemHit]:
        raise EmbedError("error")


@dataclass
class Picked:
    node: NodeDoc
    score: float
    layer: str                       # literal | semantic | neighbour | focus
    notes: Optional[tuple] = None    # note_level: note indexes rendered, in order


@dataclass
class Result:
    picked: list
    lines: list
    full: int
    sinfo: dict
    linfo: dict
    note_ids: list = field(default_factory=list)  # per output line: ids of notes fully present in it
    note_idx: list = field(default_factory=list)  # per output line: indexes of those notes (log metadata)


def _cfg_bool(c: Mapping[str, Any], k: str) -> bool:
    return bool(c.get(k, False))


def focus_applies(query: str, short: bool) -> bool:
    """Short messages, and messages of at most PRONOUN_MAX_WORDS words containing a third-person pronoun."""
    if short:
        return True
    return word_count(query) <= PRONOUN_MAX_WORDS and any(t in PRONOUNS for t in tokenize(query))


# ------------------------------------------------------------------------------------------------ pipeline
def run(query: str, *, nodes: Mapping[str, NodeDoc], matcher: Any, cfg: Mapping[str, Any], sess: SessionView,
        backend: Optional[Backend], aux: Optional[GraphAux] = None,
        gloss: Optional[Callable[[str], str]] = None) -> Result:
    c = cfg
    top_k = int(c["top_k"])
    note_level = _cfg_bool(c, "note_level")
    cutoff, margin = float(c["semantic_cutoff"]), float(c["semantic_margin"])
    confirm = float(c.get("semantic_confirm_cutoff", 0.0) or 0.0)
    graph_aware = _cfg_bool(c, "margin_graph_aware")
    v21_admit = (0.0 < confirm < cutoff) or graph_aware
    owners = matcher.owner_names()

    reinject = bool(c.get("reinject_on_change"))
    seen = {nm for nm, sig in sess.injected.items()
            if not reinject or (nm in nodes and nodes[nm].sig == sig)}

    # ---- text embedded for L2 (and for note ordering)
    qtext = semantic_query(query)
    if gloss is not None:
        qtext = gloss(qtext)

    memo: dict[str, Any] = {}

    def ranked_for(text: str) -> list[SemHit]:
        if text not in memo:
            try:
                memo[text] = backend.rank(text)  # type: ignore[union-attr]
            except Exception as e:  # EmbedError and anything else: remembered so a second use reports the same
                memo[text] = e
        r = memo[text]
        if isinstance(r, Exception):
            raise r
        return r

    def usable() -> bool:
        return backend is not None and backend.present() and backend.ready_status() is None

    def unseen_matched(h: SemHit) -> list[int]:
        """Note indexes of h scoring >= cutoff that were not injected this session, best first."""
        ns = nodes[h.node].notes
        return [ci for ci, s in h.chunks if ci != CARD and s >= cutoff and ci < len(ns)
                and note_id(h.node, ns[ci]) not in sess.injected_notes]

    # ---- stage 1a: literal candidates
    lit_any = [h for h in matcher.match(query) if h.node in nodes]
    lit_by_note: dict[str, SemHit] = {}
    if note_level and lit_any and usable():
        try:
            lit_by_note = {h.node: h for h in ranked_for(qtext)}
        except Exception:
            lit_by_note = {}
    again: set[str] = set()  # note_level: seen nodes that are eligible again because of an unseen matched note
    lit = []
    for h in lit_any:
        if h.node not in seen:
            lit.append(h)
        elif note_level and h.node in lit_by_note and unseen_matched(lit_by_note[h.node]):
            lit.append(h)
            again.add(h.node)
    lit = lit[:top_k]
    lit_names = {h.node for h in lit}

    # ---- stage 1b/2/3: semantic candidates, scoring, admission
    semantic_on = "semantic" in [x.strip() for x in str(c.get("layers", "literal,semantic")).split(",")]
    when_lit = c.get("semantic_when_literal", "none_found")
    skip_on_literal = bool(lit_any) and when_lit != "always"
    scope = "all"
    sinfo: dict[str, Any] = {}
    sem_hits: list[SemHit] = []
    text = qtext
    want = min(int(c["semantic_top_k"]), top_k - len(lit))
    short = word_count(query) < int(c["semantic_min_words"])
    if not semantic_on or int(c["semantic_top_k"]) <= 0:
        sinfo["status"] = "off"
    elif skip_on_literal and not _cfg_bool(c, "neighbour_expansion"):
        sinfo["status"] = "literal_hit"
    elif backend is None or not backend.present():
        sinfo["status"] = "error"
    elif want <= 0:
        sinfo["status"] = "full"
    else:
        if skip_on_literal:
            scope, want = "neighbour", min(1, want)
        elif _cfg_bool(c, "session_focus") and sess.focus and not lit_any and focus_applies(query, short):
            scope = "focus"
        concat = (short and _cfg_bool(c, "query_concat_previous") and bool(sess.prev_query)
                  and scope != "neighbour")
        if concat:
            text = semantic_query(sess.prev_query + " " + query)
            if gloss is not None:
                text = gloss(text)
        status = None
        if scope == "all" and short and not concat:
            status = "short"
        else:
            status = backend.ready_status()
        if status is not None:
            sinfo["status"] = status
        else:
            ts = time.perf_counter()
            try:
                ranked = ranked_for(text)
                if scope == "neighbour":
                    hit_names = {h.node for h in lit_any}
                    cands = {o for h in lit_any for o in nodes[h.node].nbrs} - hit_names - set(owners)
                    ranked = [h for h in ranked if h.node in cands]
                elif scope == "focus":
                    fset = {f for f in sess.focus if f in nodes}
                    cands = (fset | {o for f in fset for o in nodes[f].nbrs}) - set(owners)
                    ranked = [h for h in ranked if h.node in cands]
                excl = set(seen) | lit_names
                if note_level:
                    for h in ranked:
                        if h.node in seen and h.node not in lit_names and unseen_matched(h):
                            excl.discard(h.node)
                            again.add(h.node)
                rare = None
                if 0.0 < confirm < cutoff:
                    qr = (aux.rare_terms(terms(text)) if aux is not None else frozenset())
                    rare = lambda name: bool(qr & nodes[name].terms)  # noqa: E731
                ga = graph_aware and scope != "neighbour"
                sem_hits, diag = select_semantic(
                    ranked, exclude=excl, cutoff=cutoff, margin=margin, top_k=want,
                    confirm_cutoff=confirm if v21_admit else 0.0, rare=rare,
                    nbrs=lambda name: nodes[name].nbrs if name in nodes else (), graph_aware=ga)
                sinfo.update(status="ok", **diag)
                if backend.last_rank_ms is not None:
                    sinfo["rank_ms"] = backend.last_rank_ms
                if scope != "all":
                    sinfo["scope"] = scope
                if concat:
                    sinfo["concat"] = True
            except EmbedError as e:
                sinfo["status"] = e.code
            except Exception:
                sinfo["status"] = "error"
            sinfo["ms"] = round((time.perf_counter() - ts) * 1000, 1)

    # ---- stage 4: packing
    layer = {"all": "semantic", "neighbour": "neighbour", "focus": "focus"}[scope]
    picked: list[Picked] = [Picked(nodes[h.node], 1.0, "literal") for h in lit]
    picked += [Picked(nodes[h.node], round(h.sim, 3), layer) for h in sem_hits]
    cap = int(c["max_chars_per_node"])
    raw_lines: list[str] = []
    if not note_level:
        raw_lines = [line_v20(p.node, cap) for p in picked]
    else:
        hits_by_node = dict(lit_by_note)
        for h in sem_hits:
            hits_by_node[h.node] = h
        for p in picked:
            n = p.node
            done = {i for i, x in enumerate(n.notes) if note_id(n.name, x) in sess.injected_notes}
            h = hits_by_node.get(n.name)
            if n.name in again and h is not None:
                matched = unseen_matched(h)[:NOTE_MATCH_MAX]
                filler: list[int] = []
            else:
                order = [ci for ci, _ in h.chunks if ci != CARD and ci < len(n.notes)] if h is not None else []
                matched = [i for i in order if i not in done][:NOTE_MATCH_MAX]
                filler = [i for i in sorted_note_idx(n.notes) if i not in done and i not in matched]
            ln, chosen = line_notes(n, matched, filler, cap)
            p.notes = tuple(chosen)
            raw_lines.append(ln)
    lines, full = fit(raw_lines, int(c["max_chars"]))
    note_ids: list[list[str]] = []
    note_idx: list[list[int]] = []
    if note_level:
        for p, ln in zip(picked, lines):
            idx = [i for i in (p.notes or ()) if p.node.notes[i] in ln]
            note_idx.append(idx)
            note_ids.append([note_id(p.node.name, p.node.notes[i]) for i in idx])
    linfo: dict[str, Any] = {"n": len(lit), "ambiguous": matcher.ambiguous}
    if getattr(matcher, "skeleton", False):
        linfo["skeleton"] = sum(1 for h in lit if h.via == "skeleton")
        linfo["skeleton_ambiguous"] = matcher.skel_ambiguous
    return Result(picked, lines, full, sinfo, linfo, note_ids, note_idx)


def commit(res: Result, *, injected: dict, injected_notes: set, focus: list, mark_all: bool = False,
           session_focus: bool = False) -> None:
    """Apply a Result to session state. Nodes are marked injected only when their line was complete (2.0 rule;
    `mark_all` reproduces the 2.0 eval's --session rule of marking every picked node). Note ids are marked for
    every note that fully appears in the output. Focus keeps the last FOCUS_MAX recalled nodes."""
    marked = res.picked if mark_all else res.picked[:res.full]
    for p in marked:
        injected[p.node.name] = p.node.sig
    for ids in res.note_ids:
        injected_notes.update(ids)
    if session_focus:
        for p in res.picked[:len(res.lines)]:
            if p.node.name in focus:
                focus.remove(p.node.name)
            focus.append(p.node.name)
        del focus[:-FOCUS_MAX]
