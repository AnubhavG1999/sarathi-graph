"""Recall eval: new (L1 literal + L2 semantic, plugin/), optionally against the 1.x FTS/BM25 plugin ("old").

    python -I eval/run_eval.py --graph G.json --cases C.jsonl [--config ~/.hermes/sarathi-graph.json]
           [--owner-node NAME] [--socket PATH | --stub-embedder | --no-semantic]
           [--cutoff 0.70 --margin 0.04 --semantic-top-k 1 --top-k 3] [--semantic-when-literal always|none_found]
           [--sweep [--sweep-range LO:HI]] [--session] [--json OUT] [--baseline DIR]
           [--split dev|holdout|all] [--split-file PATH] [--tag TAG ...]

--baseline points at a copy of the 1.x plugin directory to score it alongside ("old" row). It defaults to
./plugin-current if that exists; without it the "old" row is omitted.

--config reads a sarathi-graph.json and runs it through the provider's own _coerce() on top of its DEFAULTS, so
skip_patterns, literal_* , owner_node, top_k, semantic_* (cutoff, margin, top_k, min_words, max_notes, socket,
when_literal) are
exactly what production uses. An explicit command-line flag still wins over the config value.
Cases: JSONL of {"message": str, "expected": [node names]}, optionally with "tag", "tags", "id" and
"expected_note" (see eval/cases.py). Other keys are ignored.

--split picks the cases to score (default dev). Assignments come from the sidecar written by eval/split.py
(default <cases>.split.json); ids it lacks are placed in memory by the same rule. --sweep runs on dev only. Runs
that include holdout cases print "HOLDOUT: do not tune on this".

Reports: per-layer totals, per-tag table for the combined layer, seeded bootstrap 95% intervals (2000 resamples)
for precision, recall and silence, note-level hit rate for cases with expected_note, and with --split all the
dev minus holdout gap. --json writes per-case outcomes keyed by id, for eval/compare.py.
Output carries ids, node names, scores and counts only. Message text and note text are never printed or written.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_pkg(name: str, path: Path):
    """Import a plugin directory as package `name` (relative imports work)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def load_sibling(modname: str, filename: str):
    """Import a file from eval/ (python -I does not put the script directory on sys.path)."""
    if modname in sys.modules:
        return sys.modules[modname]
    spec = importlib.util.spec_from_file_location(modname, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def load_stub():
    return load_sibling("sarathi_eval_stub", "stub_embedder.py")


HOLDOUT_BANNER = "# HOLDOUT: do not tune on this"
V21_KEYS = ("note_level", "semantic_confirm_cutoff", "margin_graph_aware", "neighbour_expansion", "session_focus",
            "query_concat_previous", "banglish_skeleton", "gloss_file")


class EvalBackend:
    """Semantic backend for the eval: the same interface as the provider's (plugin/recall.Backend), without the
    circuit breaker, and with query embeddings and rankings memoized per text so sweeps embed each query once."""

    def __init__(self, sem, owners, timeout_s: float, q_ms: list) -> None:
        self.sem, self.owners, self.timeout_s, self.q_ms = sem, owners, timeout_s, q_ms
        self.last_rank_ms = None
        self._memo: dict = {}

    def present(self) -> bool:
        return self.sem is not None

    def ready_status(self):
        return "no_vectors" if self.sem.ready_nodes() == 0 else None

    def rank(self, text: str):
        hit = self._memo.get(text)
        if hit is None:
            t = time.perf_counter()
            try:
                qv = self.sem.embedder.embed([text], "query", self.timeout_s)[0]
                self.q_ms.append((time.perf_counter() - t) * 1000)
                hit = [h for h in self.sem.rank(qv) if h.node not in self.owners]
            except Exception as e:  # EmbedError: remembered, reported as that row's status every run
                hit = e
            self._memo[text] = hit
        if isinstance(hit, Exception):
            raise hit
        return hit


# ---------------------------------------------------------------------------------------------- old path
def old_rank(old, idx, nodes, query: str, cfg: dict) -> list[tuple[str, float]]:
    """1.x provider._prefetch ranking, copied verbatim; returns all scored nodes
    in rank order (top_k and dedup are applied by the caller)."""
    terms, _has_run = old.text.terms, old.provider._has_run
    q = terms(query)
    if not q:
        return []
    c = cfg
    top_k = int(c["top_k"])
    qset = set(q)
    on = str(c.get("owner_node") or "").strip().casefold()
    owner_ph = tuple(terms(on))
    skip = {nm for nm, n in nodes.items()
            if on and (on in {x.casefold() for x in (n.name, *n.aliases)} or (owner_ph and owner_ph in n.phrases))}
    cand: dict[str, float] = {}
    for name, s in idx.search(q, max(20, 4 * top_k)):
        cand[name] = s
    exact = {nm for nm, n in nodes.items() if any(_has_run(p, q) for p in n.phrases)} - skip
    for nm in exact:
        cand.setdefault(nm, 0.0)
    scored: list[tuple[float, str]] = []
    for name, s in cand.items():
        node = nodes.get(name)
        if node is None or name in skip:
            continue
        if name in exact:
            s += float(c["exact_boost"])
        elif len(qset & node.terms) < int(c["min_terms"]):
            continue
        if s >= float(c["min_score"]):
            scored.append((s, name))
    scored.sort(key=lambda x: (-x[0], x[1]))
    if scored:
        floor = float(c.get("relative_cutoff", 0.5)) * scored[0][0]
        scored = [(s, n) for s, n in scored if s >= floor or n in exact]
    return [(n, round(s, 2)) for s, n in scored]


# ---------------------------------------------------------------------------------------------- metrics
def outcome(pred: list[str], exp: list[str], universe: list[str] | None = None) -> dict[str, Any]:
    """Per-case counts, with the same accounting as PR.add (fn counted against `universe`)."""
    p, ex = set(pred), set(exp)
    e = ex if universe is None else set(universe)
    return {"tp": len(p & ex), "fp": len(p - ex), "fn": len(e - p), "noise": not exp, "silent": not p}


class PR:
    def __init__(self) -> None:
        self.tp = self.fp = self.fn = 0
        self.noise_cases = self.noise_silent = 0
        self.injected = 0
        self.cases = 0

    def add(self, pred: list[str], exp: list[str], *, universe: list[str] | None = None) -> tuple[float, float]:
        """universe: expected nodes this layer is accountable for (default: all expected)."""
        p, e = set(pred), set(exp if universe is None else universe)
        tp = len(p & set(exp))
        self.tp += tp
        self.fp += len(p - set(exp))
        self.fn += len(e - p)
        self.cases += 1
        self.injected += len(p)
        if not exp:
            self.noise_cases += 1
            self.noise_silent += int(not p)
        prec = tp / len(p) if p else (1.0 if not exp else 0.0)
        rec = len(p & e) / len(e) if e else 1.0
        return prec, rec

    def totals(self) -> dict[str, Any]:
        P = self.tp / (self.tp + self.fp) if self.tp + self.fp else None
        R = self.tp / (self.tp + self.fn) if self.tp + self.fn else None
        return {"precision": None if P is None else round(P, 3), "recall": None if R is None else round(R, 3),
                "silence_rate": round(self.noise_silent / self.noise_cases, 3) if self.noise_cases else None,
                "avg_injected": round(self.injected / self.cases, 3) if self.cases else 0.0,
                "tp": self.tp, "fp": self.fp, "fn": self.fn}


def fmt(v: Any) -> str:
    return "  -  " if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


# ---------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--config", default="", help="sarathi-graph.json to evaluate (coerced like the provider does)")
    ap.add_argument("--owner-node", default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--socket", help="sidecar unix socket")
    g.add_argument("--stub-embedder", action="store_true")
    g.add_argument("--no-semantic", action="store_true")
    ap.add_argument("--model", default="", help="expected sidecar model id (default: whatever ping reports)")
    # None = take the value from --config (or the provider DEFAULTS without --config)
    ap.add_argument("--cutoff", type=float, default=None)
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--semantic-top-k", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--semantic-when-literal", choices=("always", "none_found"), default=None)
    ap.add_argument("--min-words", type=int, default=None)
    ap.add_argument("--literal-min-len", type=int, default=None)
    ap.add_argument("--timeout-ms", type=int, default=1000, help="query timeout for the eval (production: 250)")
    ap.add_argument("--cache-dir", default="", help="embedding cache dir (default: a temp dir)")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--sweep-range", type=_sweep_range, default=_sweep_range(DEFAULT_SWEEP_RANGE), metavar="LO:HI",
                    help=f"cutoff range for --sweep in steps of 0.01 (default {DEFAULT_SWEEP_RANGE}; "
                         "e.g. 0.30:0.95 for models with other similarity scales)")
    ap.add_argument("--session", action="store_true", help="one simulated session: top_k + dedup in case order")
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--quiet", action="store_true", help="totals only (no per-case lines)")
    ap.add_argument("--tag", action="append", default=[], help="only cases with one of these tags ('tag' or 'tags')")
    ap.add_argument("--split", choices=("dev", "holdout", "all"), default="dev",
                    help="which cases to score (default dev); --sweep is allowed on dev only")
    ap.add_argument("--split-file", default="", help="split sidecar from eval/split.py (default <cases>.split.json)")
    ap.add_argument("--boot-seed", type=int, default=None, help="bootstrap seed (default fixed)")
    ap.add_argument("--boot-n", type=int, default=None, help="bootstrap resamples (default 2000)")
    ap.add_argument("--baseline", default="", help="1.x plugin dir to score as 'old' (default: ./plugin-current "
                                                   "if present, else no 'old' row)")
    # v2.1 keys (None = take the value from --config, or the provider default)
    B = argparse.BooleanOptionalAction
    ap.add_argument("--note-level", action=B, default=None)
    ap.add_argument("--confirm-cutoff", type=float, default=None, help="semantic_confirm_cutoff (0 = off)")
    ap.add_argument("--margin-graph-aware", action=B, default=None)
    ap.add_argument("--neighbour-expansion", action=B, default=None)
    ap.add_argument("--session-focus", action=B, default=None, help="needs --session to carry focus across rows")
    ap.add_argument("--query-concat-previous", action=B, default=None, help="needs --session")
    ap.add_argument("--banglish-skeleton", action=B, default=None)
    ap.add_argument("--gloss-file", default=None, help="gloss lexicon file ('' = off)")
    ap.add_argument("--sweep-confirm", action="store_true",
                    help="sweep semantic_confirm_cutoff from 0.55 up to the cutoff (dev only)")
    a = ap.parse_args(argv)
    if (a.sweep or a.sweep_confirm) and a.split != "dev":
        print("error: --sweep is allowed only with --split dev (tuning on holdout cases invalidates them)",
              file=sys.stderr)
        return 2
    holdout_in_run = a.split in ("holdout", "all")
    if holdout_in_run:
        print(HOLDOUT_BANNER)
    cmod = load_sibling("sarathi_eval_cases", "cases.py")
    smod = load_sibling("sarathi_eval_split", "split.py")
    stats = load_sibling("sarathi_eval_stats", "evalstats.py")
    adapter = load_sibling("sarathi_eval_inject_adapter", "inject_adapter.py")
    boot_seed = stats.BOOT_SEED if a.boot_seed is None else a.boot_seed
    boot_n = stats.BOOT_N if a.boot_n is None else max(1, a.boot_n)

    from importlib import import_module
    base_dir = Path(a.baseline).expanduser() if a.baseline else ROOT / "plugin-current"
    if a.baseline and not (base_dir / "__init__.py").is_file():
        print("error: --baseline is not a plugin directory", file=sys.stderr)
        return 2
    old = o_idx = None
    if (base_dir / "__init__.py").is_file():
        old = load_pkg("sarathi_graph_old", base_dir)
        old.text = import_module("sarathi_graph_old.text")
        old.provider = import_module("sarathi_graph_old.provider")
        o_idx = import_module("sarathi_graph_old.index")
    load_pkg("sarathi_graph_new", ROOT / "plugin")
    n_prov = import_module("sarathi_graph_new.provider")
    n_lit = import_module("sarathi_graph_new.literal")
    n_sem = import_module("sarathi_graph_new.semantic")
    n_idx = import_module("sarathi_graph_new.index")
    n_emb = import_module("sarathi_graph_new.embed_client")
    n_rec = import_module("sarathi_graph_new.recall")
    n_bang = import_module("sarathi_graph_new.banglish")

    try:
        cfg = effective_config(n_prov, a)
    except (OSError, ValueError) as e:
        print(f"error: cannot read --config: {type(e).__name__}", file=sys.stderr)
        return 2
    graph = Path(a.graph).expanduser()
    try:
        all_cases = cmod.load_cases(a.cases)
    except (OSError, ValueError) as e:
        print(f"error: cannot read --cases: {e if isinstance(e, ValueError) else type(e).__name__}", file=sys.stderr)
        return 2
    split_path = Path(a.split_file).expanduser() if a.split_file else smod.default_path(a.cases)
    try:
        split_from_file = smod.read_split(split_path)
    except (OSError, ValueError) as e:
        print(f"error: cannot read split file: {type(e).__name__}", file=sys.stderr)
        return 2
    # assignments are made over the whole file (stratification is global), then --split / --tag select
    split_map = smod.assign(all_cases, split_from_file)
    n_unsplit = sum(1 for c in all_cases if c["id"] not in split_from_file)
    cases = [c for c in all_cases if (a.split == "all" or split_map[c["id"]] == a.split)
             and cmod.matches_tags(c, a.tag)]
    print(f"# split: {a.split}  cases={len(cases)}/{len(all_cases)}  split_file="
          f"{'yes' if split_from_file else 'none'}  placed_in_memory={n_unsplit}")

    # old index (optional baseline)
    if old is not None:
        oidx = o_idx.GraphIndex(graph)
        oidx.refresh()
        onodes = oidx.snapshot()
        ocfg = dict(old.provider.DEFAULTS)
        ocfg.update({"top_k": a.top_k, "owner_node": a.owner_node})

    # new index
    nidx = n_idx.GraphIndex(graph)
    nidx.refresh()
    nodes = nidx.snapshot()
    unknown = sorted({e for c in cases for e in c["expected"] if e not in nodes})
    if unknown:
        print(f"warning: {len(unknown)} expected node name(s) not in graph: {unknown}", file=sys.stderr)
    # the same matcher construction as provider._matcher, from the same coerced config
    matcher = n_lit.LiteralMatcher(nodes, owner_node=a.owner_node, min_len=int(cfg["literal_min_len"]),
                                   first_names=bool(cfg["literal_first_names"]),
                                   extra_stop=n_prov._as_list(cfg.get("literal_stoplist") or ""),
                                   skeleton=bool(cfg.get("banglish_skeleton")))
    owners = matcher.owner_names()
    pats, bad_pats = n_prov.compile_patterns(cfg.get("skip_patterns"))
    print(f"# config: {'file' if a.config else 'defaults'}  skip_patterns={len(pats)}"
          + (f" (invalid={bad_pats})" if bad_pats else "")
          + f"  literal_min_len={cfg['literal_min_len']} literal_first_names={bool(cfg['literal_first_names'])}"
          f"  literal_stoplist={len(n_prov._as_list(cfg.get('literal_stoplist') or ''))}"
          f"  owner_node={'set' if a.owner_node else 'none'}  max_notes={cfg['semantic_max_notes']}"
          f"  min_words={a.min_words}  semantic_when_literal={a.semantic_when_literal}")
    v21 = {k: cfg[k] for k in V21_KEYS}
    gloss_fn, gloss_n = None, 0
    if cfg.get("gloss_file"):
        lex, ok = n_bang.load_gloss(str(Path(str(cfg["gloss_file"])).expanduser()))
        if not ok:
            print("error: cannot read gloss_file", file=sys.stderr)
            return 2
        gloss_n = len(lex)
        gloss_fn = (lambda text: n_bang.gloss_query(text, lex)) if lex else None
    print("# v2.1: " + "  ".join(f"{k}={'set' if k == 'gloss_file' and v else v}" for k, v in v21.items())
          + (f"  gloss_entries={gloss_n}" if cfg.get("gloss_file") else ""))

    sem = None
    mode = "none"
    q_ms: list[float] = []
    if not a.no_semantic:
        if a.stub_embedder:
            emb = load_stub().StubEmbedder(error_cls=n_emb.EmbedError)
            mode = "stub"
        else:
            sock = a.socket or str(cfg["semantic_socket"])
            emb = n_emb.SocketEmbedder(sock, a.model)
            try:
                model = emb.ping(timeout=2.0)
            except n_emb.EmbedError as e:
                print(f"error: sidecar not reachable ({e.code}); use --stub-embedder or --no-semantic", file=sys.stderr)
                return 2
            mode = f"socket:{model}"
        cache_dir = Path(a.cache_dir).expanduser() if a.cache_dir else Path(tempfile.mkdtemp(prefix="sg-eval-"))
        sem = n_sem.SemanticIndex(emb, cache_dir / f"emb-{n_sem.model_slug(emb.model_id)}.json",
                                  max_notes=0 if cfg.get("note_level") else int(cfg["semantic_max_notes"]))
        t0 = time.perf_counter()
        sem.sync(nodes, nidx.content_key)
        sem.wait(600)
        build_s = time.perf_counter() - t0
        n_ready, n_chunks = sem.counts()
        print(f"# semantic: {mode}  nodes={n_ready}/{len(nodes)}  chunks={n_chunks}  build={build_s:.2f}s"
              + (f"  last_error={sem.last_error}" if sem.last_error else ""))

    # The eval runs the provider's own pipeline (plugin/recall.py). As in 2.0, the semantic layer is on whenever
    # a backend is given (the config's "layers" key does not switch it off here) and off with --no-semantic.
    run_cfg = dict(cfg, layers="literal" if sem is None else "literal,semantic")
    backend = EvalBackend(sem, owners, a.timeout_ms / 1000, q_ms) if sem is not None else None
    aux = n_rec.graph_aux(nodes, nidx.content_key)

    rows = []
    for i, case in enumerate(cases):
        msg, exp = case["message"], case["expected"]
        r: dict[str, Any] = {"idx": i, "id": case["id"], "tags": case["tags"], "split": split_map[case["id"]],
                             "expected": exp, "expected_note": case["expected_note"], "message": msg}
        r["old"] = old_rank(old, oidx, onodes, msg, ocfg) if old is not None else []
        notif = any(p.search(msg) for p in pats)
        r["skip"] = "notification" if notif else None
        r["sem_status"] = "notification" if notif else None
        rows.append(r)

    layers = (("old",) if old is not None else ()) + ("literal", "semantic", "combined")

    def run(overrides: dict | None = None, *, keep: bool = False) -> dict[str, PR]:
        """Score every row through recall.run with `overrides` on top of the config. --session shares one session
        state across rows in case order (2.0 eval rule: every picked node is marked injected)."""
        c = dict(run_cfg, **(overrides or {}))
        acc = {k: PR() for k in layers}
        seen_old: set[str] = set()
        injected: dict = {}
        notes_done: set = set()
        focus: list = []
        prev = ""
        for r in rows:
            exp = r["expected"]
            old_names = [n for n, _ in r["old"]]
            if a.session:
                old_names = [n for n in old_names if n not in seen_old][:a.top_k]
            lines_by: dict[str, str] = {}
            if r["skip"]:
                lit, sem_pairs, top3, status = [], [], [], "notification"
            else:
                view = n_rec.SessionView(injected=dict(injected), injected_notes=frozenset(notes_done),
                                         focus=tuple(focus), prev_query=prev) if a.session else n_rec.SessionView()
                res = n_rec.run(r["message"], nodes=nodes, matcher=matcher, cfg=c, sess=view, backend=backend,
                                aux=aux, gloss=gloss_fn)
                lit = [p.node.name for p in res.picked if p.layer == "literal"]
                sem_pairs = [(p.node.name, p.score) for p in res.picked if p.layer != "literal"]
                top3 = res.sinfo.get("top", [])
                status = res.sinfo.get("status")
                lines_by = {p.node.name: ln for p, ln in zip(res.picked, res.lines)}
                if a.session:
                    n_rec.commit(res, injected=injected, injected_notes=notes_done, focus=focus, mark_all=True,
                                 session_focus=bool(c.get("session_focus")))
                    prev = n_rec.semantic_query(r["message"]) if c.get("query_concat_previous") else ""
            sem_names = [n for n, _ in sem_pairs]
            comb = lit + sem_names
            if a.session:
                seen_old.update(old_names)
            pr = {}
            if "old" in acc:
                pr["old"] = acc["old"].add(old_names, exp)
            pr["literal"] = acc["literal"].add(lit, exp)
            pr["semantic"] = acc["semantic"].add(sem_names, exp, universe=[e for e in exp if e not in lit])
            pr["combined"] = acc["combined"].add(comb, exp)
            if keep:
                r["sem_status"] = status
                oc = {"literal": outcome(lit, exp), "combined": outcome(comb, exp),
                      "semantic": outcome(sem_names, exp, [e for e in exp if e not in lit])}
                if "old" in acc:
                    oc["old"] = outcome(old_names, exp)
                r["out"] = {"old": r["old"][:a.top_k] if not a.session else
                            [(n, s) for n, s in r["old"] if n in old_names],
                            "lit": lit, "sem": sem_pairs, "top3": top3, "pr": pr, "outcome": oc,
                            "layers": [] if r["skip"] else [[p.node.name, p.layer] for p in res.picked],
                            "note_hit": adapter.note_hit_lines(lines_by, exp, r["expected_note"])}
        return acc

    acc = run(keep=True)
    if not a.quiet:
        for r in rows:
            o = r["out"]
            pr = " ".join(f"{k[:3]}={p:.2f}/{rc:.2f}" for k, (p, rc) in o["pr"].items())
            extra = f"  skip={r['skip']}" if r["skip"] else (f"  sem_status={r['sem_status']}"
                                                              if r["sem_status"] not in ("ok", "off") else "")
            olds = f"old={o['old']}  " if old is not None else ""
            print(f"#{r['idx']:<3} id={r['id']} split={r['split']}  expected={r['expected']}  {olds}"
                  f"lit={o['lit']}  sem={o['sem']}  "
                  f"top3={[tuple(x) for x in o['top3']]}  P/R {pr}{extra}")
    totals = {k: v.totals() for k, v in acc.items()}
    print(f"\n# totals  cases={len(rows)}  noise={acc['literal'].noise_cases}  cutoff={a.cutoff} margin={a.margin} "
          f"semantic_top_k={a.semantic_top_k} top_k={a.top_k} session={a.session}")
    print(f"{'layer':<10} {'precision':>9} {'recall':>7} {'silence':>8} {'avg_inj':>8}  tp/fp/fn")
    for k, t in totals.items():
        print(f"{k:<10} {fmt(t['precision']):>9} {fmt(t['recall']):>7} {fmt(t['silence_rate']):>8} "
              f"{fmt(t['avg_injected']):>8}  {t['tp']}/{t['fp']}/{t['fn']}")
    if q_ms:
        qs = sorted(q_ms)
        print(f"# query embed latency ms: n={len(qs)} p50={statistics.median(qs):.1f} "
              f"p95={qs[min(len(qs) - 1, int(0.95 * len(qs)))]:.1f} max={qs[-1]:.1f}")
    v2 = report_v2(rows, list(acc), stats, boot_n=boot_n, boot_seed=boot_seed, split=a.split,
                   note_scoring=True)

    sweep_out = sweep_confirm_out = None
    if a.sweep or a.sweep_confirm:
        if sem is None:
            print("\n# sweep needs a semantic layer (--socket or --stub-embedder)")
        else:
            if a.sweep:
                sweep_out = sweep(lambda c, m: run({"semantic_cutoff": c, "semantic_margin": m}),
                                  acc_noise=acc["literal"].noise_cases, cutoff_range=a.sweep_range)
            if a.sweep_confirm:
                sweep_confirm_out = sweep_confirm(lambda x: run({"semantic_confirm_cutoff": x}), a.cutoff)
    if a.json_out:
        out = {"format": "sarathi-eval-v2",
               "cases": [{"idx": r["idx"], "id": r["id"], "tags": r["tags"], "split": r["split"],
                          "expected": r["expected"],
                          **({"old": r["out"]["old"]} if old is not None else {}), "lit": r["out"]["lit"],
                          "sem": r["out"]["sem"], "top3": r["out"]["top3"], "sem_status": r["sem_status"],
                          "skip": r["skip"], "outcome": r["out"]["outcome"],
                          "note_hit": r["out"]["note_hit"], "layers": r["out"]["layers"]} for r in rows],
               "totals": totals, "mode": mode, "split": a.split, "holdout_included": holdout_in_run,
               "ci": v2["ci"], "by_tag": v2["by_tag"], "note": v2["note"], "by_split": v2["by_split"],
               "gap": v2["gap"], "bootstrap": {"n": boot_n, "seed": boot_seed, "level": 0.95},
               "params": {"cutoff": a.cutoff, "margin": a.margin, "semantic_top_k": a.semantic_top_k,
                          "top_k": a.top_k, "session": a.session, "min_words": a.min_words,
                          "literal_min_len": a.literal_min_len, "semantic_when_literal": a.semantic_when_literal,
                          "config": bool(a.config),
                          **{k: (bool(v) if k == "gloss_file" else v) for k, v in v21.items()}},
               "query_ms": {"n": len(q_ms), "p50": round(statistics.median(q_ms), 2) if q_ms else None},
               "sweep": sweep_out, "sweep_confirm": sweep_confirm_out}
        Path(a.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if holdout_in_run:
        print(HOLDOUT_BANNER)
    return 0


def _ci_str(ci: list[float] | None) -> str:
    return "      -      " if ci is None else f"[{ci[0]:.3f},{ci[1]:.3f}]"


def report_v2(rows: list[dict], layers: list[str], stats, *, boot_n: int, boot_seed: int, split: str,
              note_scoring: bool) -> dict[str, Any]:
    """Print and return the v2 report: bootstrap intervals per layer, per-tag table (combined layer), note-level
    hit rate, and per-split totals with the dev minus holdout gap when --split all. Ids, tags and numbers only."""
    def oc(layer: str, rs: list[dict]) -> list[dict]:
        return [r["out"]["outcome"][layer] for r in rs]

    ci = {k: stats.bootstrap(oc(k, rows), boot_n, boot_seed) for k in layers}
    print(f"\n# bootstrap 95% intervals (cases resampled, n={boot_n}, seed={boot_seed})")
    print(f"{'layer':<10} {'precision':>15} {'recall':>15} {'silence':>15}")
    for k in layers:
        c = ci[k]
        print(f"{k:<10} {_ci_str(c['precision']):>15} {_ci_str(c['recall']):>15} {_ci_str(c['silence']):>15}")

    tags = sorted({t for r in rows for t in r["tags"]})
    by_tag: dict[str, Any] = {}
    print("\n# per tag (combined layer; a case counts under each of its tags; silence is over noise rows)")
    print(f"{'tag':<20} {'n':>4} {'noise':>5} {'precision':>9} {'recall':>7} {'silence':>8}  "
          f"{'P 95% CI':>13} {'R 95% CI':>13} {'S 95% CI':>13}")
    for t in tags + ["(all)"]:
        rs = rows if t == "(all)" else [r for r in rows if t in r["tags"]]
        m = stats.rounded(stats.metrics(oc("combined", rs)))
        c = stats.bootstrap(oc("combined", rs), boot_n, boot_seed)
        by_tag[t] = {**m, "ci": c}
        print(f"{t:<20} {m['n']:>4} {m['noise']:>5} {fmt(m['precision']):>9} {fmt(m['recall']):>7} "
              f"{fmt(m['silence']):>8}  {_ci_str(c['precision']):>13} {_ci_str(c['recall']):>13} "
              f"{_ci_str(c['silence']):>13}")

    note_rows = [r for r in rows if r["expected_note"]]
    note: dict[str, Any] = {"cases": len(note_rows), "available": note_scoring, "hits": None, "rate": None}
    if note_rows:
        if note_scoring:
            hits = sum(1 for r in note_rows if r["out"]["note_hit"])
            note.update(hits=hits, rate=round(hits / len(note_rows), 3))
            print(f"\n# note-level (combined layer, lines from plugin/recall.py): expected_note found in "
                  f"{hits}/{len(note_rows)} = {note['rate']:.3f}")
        else:
            print(f"\n# note-level: {len(note_rows)} case(s) have expected_note, but the adapter is unavailable")

    by_split: dict[str, Any] = {}
    gap = None
    if split == "all":
        print("\n# by split (combined layer)")
        print(f"{'split':<8} {'n':>4} {'precision':>9} {'recall':>7} {'silence':>8}")
        for s in ("dev", "holdout"):
            m = stats.rounded(stats.metrics(oc("combined", [r for r in rows if r["split"] == s])))
            by_split[s] = m
            print(f"{s:<8} {m['n']:>4} {fmt(m['precision']):>9} {fmt(m['recall']):>7} {fmt(m['silence']):>8}")
        gap = {}
        for k in ("precision", "recall", "silence"):
            d, h = by_split["dev"][k], by_split["holdout"][k]
            gap[k] = None if d is None or h is None else round(d - h, 3)
        print(f"{'gap':<8} {'':>4} {fmt(gap['precision']):>9} {fmt(gap['recall']):>7} {fmt(gap['silence']):>8}"
              "   (dev minus holdout)")
    return {"ci": ci, "by_tag": by_tag, "note": note, "by_split": by_split, "gap": gap}


def effective_config(n_prov, a: argparse.Namespace) -> dict[str, Any]:
    """Provider DEFAULTS, updated with _coerce(--config file) exactly like provider.load_config, then explicit CLI
    flags. Writes the resolved values back onto `a` (owner_node, cutoff, margin, semantic_top_k, top_k, min_words,
    literal_min_len, semantic_when_literal)."""
    cfg = dict(n_prov.DEFAULTS)
    if a.config:
        with open(Path(a.config).expanduser(), encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("config must be a JSON object")
        cfg.update(n_prov._coerce(data))
    cli = {"owner_node": a.owner_node, "semantic_cutoff": a.cutoff, "semantic_margin": a.margin,
           "semantic_top_k": a.semantic_top_k, "top_k": a.top_k, "semantic_min_words": a.min_words,
           "literal_min_len": a.literal_min_len, "semantic_when_literal": a.semantic_when_literal,
           "note_level": getattr(a, "note_level", None),
           "semantic_confirm_cutoff": getattr(a, "confirm_cutoff", None),
           "margin_graph_aware": getattr(a, "margin_graph_aware", None),
           "neighbour_expansion": getattr(a, "neighbour_expansion", None),
           "session_focus": getattr(a, "session_focus", None),
           "query_concat_previous": getattr(a, "query_concat_previous", None),
           "banglish_skeleton": getattr(a, "banglish_skeleton", None),
           "gloss_file": getattr(a, "gloss_file", None)}
    cfg.update(n_prov._coerce({k: v for k, v in cli.items() if v is not None}))
    a.owner_node = str(cfg.get("owner_node") or "")
    a.cutoff, a.margin = float(cfg["semantic_cutoff"]), float(cfg["semantic_margin"])
    a.semantic_top_k, a.top_k = int(cfg["semantic_top_k"]), int(cfg["top_k"])
    a.min_words, a.literal_min_len = int(cfg["semantic_min_words"]), int(cfg["literal_min_len"])
    a.semantic_when_literal = str(cfg["semantic_when_literal"])
    return cfg


DEFAULT_SWEEP_RANGE = "0.60:0.92"


def _sweep_range(text: str) -> tuple[float, float]:
    try:
        lo_s, hi_s = text.split(":")
        lo, hi = float(lo_s), float(hi_s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected LO:HI (for example 0.60:0.92), got {text!r}")
    if not (0.0 <= lo < hi <= 1.0):
        raise argparse.ArgumentTypeError(f"need 0.0 <= LO < HI <= 1.0, got {text!r}")
    return lo, hi


def sweep_cutoffs(lo: float, hi: float) -> list[float]:
    n = int(round((hi - lo) / 0.01))
    return [c for c in (round(lo + 0.01 * i, 2) for i in range(n + 2)) if c <= hi + 1e-9]


def sweep(run, acc_noise: int, cutoff_range: tuple[float, float] = _sweep_range(DEFAULT_SWEEP_RANGE)) -> dict:
    margins = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]
    cutoffs = sweep_cutoffs(*cutoff_range)
    table = []
    for m in margins:
        for c in cutoffs:
            acc = run(c, m)
            s = acc["semantic"]
            noise_fire = (1 - s.noise_silent / s.noise_cases) if s.noise_cases else 0.0
            P = s.tp / (s.tp + s.fp) if s.tp + s.fp else None
            R = s.tp / (s.tp + s.fn) if s.tp + s.fn else 0.0
            comb = acc["combined"].totals()
            table.append({"cutoff": c, "margin": m, "sem_p": P, "sem_r": round(R, 3), "noise_fire": round(noise_fire, 3),
                          "sem_tp": s.tp, "sem_fp": s.fp, "comb_p": comb["precision"], "comb_r": comb["recall"]})
    print("\n# sweep (semantic layer; noise_fire = share of expected==[] cases where L2 injected anything)")
    print(f"{'cutoff':>6} {'margin':>6} {'sem_P':>6} {'sem_R':>6} {'tp':>3} {'fp':>3} {'noise':>6} {'comb_P':>6} {'comb_R':>6}")
    for r in table:
        if r["sem_tp"] or r["sem_fp"]:
            print(f"{r['cutoff']:>6.2f} {r['margin']:>6.2f} {fmt(r['sem_p']):>6} {r['sem_r']:>6.3f} {r['sem_tp']:>3} "
                  f"{r['sem_fp']:>3} {r['noise_fire']:>6.3f} {fmt(r['comb_p']):>6} {fmt(r['comb_r']):>6}")
    ok = [r for r in table if r["sem_p"] is not None and r["sem_p"] >= 0.90 and r["noise_fire"] <= 0.05
          and r["sem_tp"] > 0]
    if ok:
        best = max(ok, key=lambda r: (r["sem_r"], r["sem_p"], r["margin"], r["cutoff"]))
        rec = {"layers": "literal,semantic", "semantic_cutoff": best["cutoff"], "semantic_margin": best["margin"],
               "sem_precision": round(best["sem_p"], 3), "sem_recall": best["sem_r"], "noise_fire": best["noise_fire"]}
    else:
        rec = {"layers": "literal", "reason": "no setting reaches semantic precision >= 0.90 with noise fires <= 5%"}
    print(f"\n# recommendation (rows printed only where L2 fired; rows with no fires are omitted): {json.dumps(rec)}")
    return {"table": table, "recommendation": rec}


def sweep_confirm(run, cutoff: float) -> dict:
    """Sweep semantic_confirm_cutoff over 0 (off) and 0.55 .. cutoff-0.01, with every other key as configured."""
    values = [0.0] + [round(0.55 + 0.01 * i, 2) for i in range(100) if round(0.55 + 0.01 * i, 2) < cutoff]
    table = []
    for x in values:
        acc = run(x)
        s = acc["semantic"]
        noise_fire = (1 - s.noise_silent / s.noise_cases) if s.noise_cases else 0.0
        P = s.tp / (s.tp + s.fp) if s.tp + s.fp else None
        R = s.tp / (s.tp + s.fn) if s.tp + s.fn else 0.0
        comb = acc["combined"].totals()
        table.append({"confirm_cutoff": x, "sem_p": P, "sem_r": round(R, 3), "noise_fire": round(noise_fire, 3),
                      "sem_tp": s.tp, "sem_fp": s.fp, "comb_p": comb["precision"], "comb_r": comb["recall"]})
    print(f"\n# confirm-band sweep (cutoff {cutoff}; 0.00 = band off)")
    print(f"{'confirm':>7} {'sem_P':>6} {'sem_R':>6} {'tp':>3} {'fp':>3} {'noise':>6} {'comb_P':>6} {'comb_R':>6}")
    for r in table:
        print(f"{r['confirm_cutoff']:>7.2f} {fmt(r['sem_p']):>6} {r['sem_r']:>6.3f} {r['sem_tp']:>3} {r['sem_fp']:>3} "
              f"{r['noise_fire']:>6.3f} {fmt(r['comb_p']):>6} {fmt(r['comb_r']):>6}")
    ok = [r for r in table if r["sem_p"] is not None and r["sem_p"] >= 0.90 and r["noise_fire"] <= 0.05
          and r["sem_tp"] > 0]
    if ok:
        best = max(ok, key=lambda r: (r["sem_r"], r["sem_p"], r["confirm_cutoff"]))
        rec = {"semantic_confirm_cutoff": best["confirm_cutoff"], "sem_precision": round(best["sem_p"], 3),
               "sem_recall": best["sem_r"], "noise_fire": best["noise_fire"]}
    else:
        rec = {"semantic_confirm_cutoff": 0.0,
               "reason": "no setting reaches semantic precision >= 0.90 with noise fires <= 5%"}
    print(f"\n# confirm recommendation: {json.dumps(rec)}")
    return {"table": table, "recommendation": rec}


if __name__ == "__main__":
    raise SystemExit(main())
