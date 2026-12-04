"""Recall eval: new (L1 literal + L2 semantic, plugin/), optionally against the 1.x FTS/BM25 plugin ("old").

    python -I eval/run_eval.py --graph G.json --cases C.jsonl [--config ~/.hermes/sarathi-graph.json]
           [--owner-node NAME] [--socket PATH | --stub-embedder | --no-semantic]
           [--cutoff 0.70 --margin 0.04 --semantic-top-k 1 --top-k 3] [--semantic-when-literal always|none_found]
           [--sweep] [--session] [--json OUT] [--baseline DIR]

--baseline points at a copy of the 1.x plugin directory to score it alongside ("old" row). It defaults to
./plugin-current if that exists; without it the "old" row is omitted.

--config reads a sarathi-graph.json and runs it through the provider's own _coerce() on top of its DEFAULTS, so
skip_patterns, literal_* , owner_node, top_k, semantic_* (cutoff, margin, top_k, min_words, max_notes, socket,
when_literal) are
exactly what production uses. An explicit command-line flag still wins over the config value.
Cases: JSONL of {"message": str, "expected": [node names]} (extra keys ignored).
Output carries node names, scores and counts only. Message text is never printed or written.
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


def load_stub():
    spec = importlib.util.spec_from_file_location("sarathi_eval_stub", HERE / "stub_embedder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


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
    ap.add_argument("--session", action="store_true", help="one simulated session: top_k + dedup in case order")
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--quiet", action="store_true", help="totals only (no per-case lines)")
    ap.add_argument("--tag", action="append", default=[], help="only cases whose 'tag' field is one of these")
    ap.add_argument("--baseline", default="", help="1.x plugin dir to score as 'old' (default: ./plugin-current "
                                                   "if present, else no 'old' row)")
    a = ap.parse_args(argv)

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

    try:
        cfg = effective_config(n_prov, a)
    except (OSError, ValueError) as e:
        print(f"error: cannot read --config: {type(e).__name__}", file=sys.stderr)
        return 2
    graph = Path(a.graph).expanduser()
    cases = []
    with open(Path(a.cases).expanduser(), encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                d = json.loads(ln)
                if a.tag and d.get("tag") not in a.tag:
                    continue
                cases.append((str(d["message"]), [str(x) for x in d.get("expected", [])]))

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
    unknown = sorted({e for _, exp in cases for e in exp if e not in nodes})
    if unknown:
        print(f"warning: {len(unknown)} expected node name(s) not in graph: {unknown}", file=sys.stderr)
    # the same matcher construction as provider._matcher, from the same coerced config
    matcher = n_lit.LiteralMatcher(nodes, owner_node=a.owner_node, min_len=int(cfg["literal_min_len"]),
                                   first_names=bool(cfg["literal_first_names"]),
                                   extra_stop=n_prov._as_list(cfg.get("literal_stoplist") or ""))
    owners = matcher.owner_names()
    pats, bad_pats = n_prov.compile_patterns(cfg.get("skip_patterns"))
    print(f"# config: {'file' if a.config else 'defaults'}  skip_patterns={len(pats)}"
          + (f" (invalid={bad_pats})" if bad_pats else "")
          + f"  literal_min_len={cfg['literal_min_len']} literal_first_names={bool(cfg['literal_first_names'])}"
          f"  literal_stoplist={len(n_prov._as_list(cfg.get('literal_stoplist') or ''))}"
          f"  owner_node={'set' if a.owner_node else 'none'}  max_notes={cfg['semantic_max_notes']}"
          f"  min_words={a.min_words}  semantic_when_literal={a.semantic_when_literal}")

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
                                  max_notes=int(cfg["semantic_max_notes"]))
        t0 = time.perf_counter()
        sem.sync(nodes, nidx.content_key)
        sem.wait(600)
        build_s = time.perf_counter() - t0
        n_ready, n_chunks = sem.counts()
        print(f"# semantic: {mode}  nodes={n_ready}/{len(nodes)}  chunks={n_chunks}  build={build_s:.2f}s"
              + (f"  last_error={sem.last_error}" if sem.last_error else ""))

    # per-case precomputation (layer inputs independent of cutoff/margin)
    rows = []
    for i, (msg, exp) in enumerate(cases):
        r: dict[str, Any] = {"idx": i, "expected": exp}
        r["old"] = old_rank(old, oidx, onodes, msg, ocfg) if old is not None else []
        notif = any(p.search(msg) for p in pats)
        r["skip"] = "notification" if notif else None
        r["lit"] = [] if notif else [h.node for h in matcher.match(msg)]
        r["ranked"] = []
        r["sem_status"] = "off" if sem is None else None
        if sem is not None and not notif:
            if r["lit"] and a.semantic_when_literal != "always":  # like the provider: any L1 hit, even a deduped one
                r["sem_status"] = "literal_hit"
            elif n_prov.word_count(msg) < a.min_words:
                r["sem_status"] = "short"
            else:
                t = time.perf_counter()
                try:
                    qv = sem.embedder.embed([n_prov.semantic_query(msg)], "query", a.timeout_ms / 1000)[0]
                    q_ms.append((time.perf_counter() - t) * 1000)
                    r["ranked"] = [h for h in sem.rank(qv) if h.node not in owners]
                    r["sem_status"] = "ok"
                except n_emb.EmbedError as e:
                    r["sem_status"] = e.code
        elif notif:
            r["sem_status"] = "notification"
        rows.append(r)

    layers = (("old",) if old is not None else ()) + ("literal", "semantic", "combined")

    def run(cutoff: float, margin: float, *, keep: bool = False) -> dict[str, PR]:
        acc = {k: PR() for k in layers}
        seen_old: set[str] = set()
        seen_new: set[str] = set()
        for r in rows:
            exp = r["expected"]
            old_names = [n for n, _ in r["old"]]
            if a.session:
                old_names = [n for n in old_names if n not in seen_old][:a.top_k]
            lit = [n for n in r["lit"] if not (a.session and n in seen_new)][:a.top_k]
            want = min(a.semantic_top_k, a.top_k - len(lit))
            sem_hits: list = []
            diag: dict = {"top": [[h.node, round(h.sim, 3)] for h in r["ranked"][:3]]}
            if r["ranked"] and want > 0:
                excl = set(lit) | (seen_new if a.session else set())
                sem_hits, diag = n_sem.select_semantic(r["ranked"], exclude=excl, cutoff=cutoff, margin=margin,
                                                       top_k=want)
            sem_names = [h.node for h in sem_hits]
            comb = lit + sem_names
            if a.session:
                seen_old.update(old_names)
                seen_new.update(comb)
            pr = {}
            if "old" in acc:
                pr["old"] = acc["old"].add(old_names, exp)
            pr["literal"] = acc["literal"].add(lit, exp)
            pr["semantic"] = acc["semantic"].add(sem_names, exp, universe=[e for e in exp if e not in lit])
            pr["combined"] = acc["combined"].add(comb, exp)
            if keep:
                r["out"] = {"old": r["old"][:a.top_k] if not a.session else
                            [(n, s) for n, s in r["old"] if n in old_names],
                            "lit": lit, "sem": [(h.node, round(h.sim, 3)) for h in sem_hits],
                            "top3": diag.get("top", []), "pr": pr}
        return acc

    acc = run(a.cutoff, a.margin, keep=True)
    if not a.quiet:
        for r in rows:
            o = r["out"]
            pr = " ".join(f"{k[:3]}={p:.2f}/{rc:.2f}" for k, (p, rc) in o["pr"].items())
            extra = f"  skip={r['skip']}" if r["skip"] else (f"  sem_status={r['sem_status']}"
                                                              if r["sem_status"] not in ("ok", "off") else "")
            olds = f"old={o['old']}  " if old is not None else ""
            print(f"#{r['idx']:<3} expected={r['expected']}  {olds}lit={o['lit']}  sem={o['sem']}  "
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

    sweep_out = None
    if a.sweep:
        if sem is None:
            print("\n# sweep needs a semantic layer (--socket or --stub-embedder)")
        else:
            sweep_out = sweep(run, acc_noise=acc["literal"].noise_cases)
    if a.json_out:
        out = {"cases": [{"idx": r["idx"], "expected": r["expected"],
                          **({"old": r["out"]["old"]} if old is not None else {}), "lit": r["out"]["lit"],
                          "sem": r["out"]["sem"], "top3": r["out"]["top3"], "sem_status": r["sem_status"],
                          "skip": r["skip"]} for r in rows],
               "totals": totals, "mode": mode,
               "params": {"cutoff": a.cutoff, "margin": a.margin, "semantic_top_k": a.semantic_top_k,
                          "top_k": a.top_k, "session": a.session, "min_words": a.min_words,
                          "literal_min_len": a.literal_min_len, "semantic_when_literal": a.semantic_when_literal,
                          "config": bool(a.config)},
               "query_ms": {"n": len(q_ms), "p50": round(statistics.median(q_ms), 2) if q_ms else None},
               "sweep": sweep_out}
        Path(a.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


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
           "literal_min_len": a.literal_min_len, "semantic_when_literal": a.semantic_when_literal}
    cfg.update(n_prov._coerce({k: v for k, v in cli.items() if v is not None}))
    a.owner_node = str(cfg.get("owner_node") or "")
    a.cutoff, a.margin = float(cfg["semantic_cutoff"]), float(cfg["semantic_margin"])
    a.semantic_top_k, a.top_k = int(cfg["semantic_top_k"]), int(cfg["top_k"])
    a.min_words, a.literal_min_len = int(cfg["semantic_min_words"]), int(cfg["literal_min_len"])
    a.semantic_when_literal = str(cfg["semantic_when_literal"])
    return cfg


def sweep(run, acc_noise: int) -> dict:
    margins = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]
    cutoffs = [round(0.60 + 0.01 * i, 2) for i in range(33)]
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


if __name__ == "__main__":
    raise SystemExit(main())
