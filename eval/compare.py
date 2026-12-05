"""Paired comparison of two eval runs (A = baseline, B = candidate).

    python -I eval/compare.py A.json B.json [--layer combined] [--metric errors|fp|fn|note] [--json OUT] [--list]

A.json and B.json are run_eval.py --json outputs (format sarathi-eval-v2, per-case outcomes keyed by id). Cases
are paired by id; ids present in only one file are counted and left out.

Per case, B "wins" when it is strictly better than A on the chosen metric, "loses" when strictly worse, and ties
otherwise:

    errors  fp + fn (wrong injections plus missed expected nodes; default). Lower is better.
    fp      wrong injections only. Lower is better.
    fn      missed expected nodes only. Lower is better.
    note    expected_note found in the injected text (cases with expected_note only). Higher is better.

Reports wins, losses and ties per tag and overall, with a two-sided exact sign test p-value (ties dropped).
A case counts under each of its tags. Output carries ids, tags and counts only. --list also prints the ids of the
cases B won and lost overall.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent


def _stats():
    if "sarathi_eval_stats" in sys.modules:
        return sys.modules["sarathi_eval_stats"]
    spec = importlib.util.spec_from_file_location("sarathi_eval_stats", HERE / "evalstats.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sarathi_eval_stats"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def load_result(path: Any) -> Dict[str, Dict[str, Any]]:
    d = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    cases = d.get("cases") if isinstance(d, dict) else None
    if not isinstance(cases, list) or not all(isinstance(c, dict) and "id" in c and "outcome" in c for c in cases):
        raise ValueError("not a run_eval v2 result (cases need 'id' and 'outcome'; re-run run_eval.py --json)")
    return {str(c["id"]): c for c in cases}


def score(case: Dict[str, Any], layer: str, metric: str) -> Optional[float]:
    """Higher is better. None when the case does not take part in this metric."""
    if metric == "note":
        v = case.get("note_hit")
        return None if v is None else float(bool(v))
    o = case["outcome"].get(layer)
    if o is None:
        return None
    if metric == "errors":
        return -float(o["fp"] + o["fn"])
    if metric in ("fp", "fn"):
        return -float(o[metric])
    raise ValueError(f"unknown metric {metric}")


def compare(a: Dict[str, Dict[str, Any]], b: Dict[str, Dict[str, Any]], layer: str = "combined",
            metric: str = "errors") -> Dict[str, Any]:
    stats = _stats()
    common = [i for i in a if i in b]
    per: Dict[str, Dict[str, int]] = {}
    won: List[str] = []
    lost: List[str] = []
    split_mismatch = 0

    def bump(tag: str, key: str) -> None:
        per.setdefault(tag, {"wins": 0, "losses": 0, "ties": 0})[key] += 1

    for cid in common:
        ca, cb = a[cid], b[cid]
        if ca.get("split") != cb.get("split"):
            split_mismatch += 1
        sa, sb = score(ca, layer, metric), score(cb, layer, metric)
        if sa is None or sb is None:
            continue
        key = "wins" if sb > sa else "losses" if sb < sa else "ties"
        (won if key == "wins" else lost if key == "losses" else []).append(cid)
        bump("(all)", key)
        for t in cb.get("tags") or ca.get("tags") or ["untagged"]:
            bump(t, key)
    out: Dict[str, Any] = {"layer": layer, "metric": metric, "paired": len(common),
                           "only_a": len(set(a) - set(b)), "only_b": len(set(b) - set(a)),
                           "split_mismatch": split_mismatch, "by_tag": {}}
    for tag in sorted(t for t in per if t != "(all)") + (["(all)"] if "(all)" in per else []):
        w, l, t = per[tag]["wins"], per[tag]["losses"], per[tag]["ties"]
        out["by_tag"][tag] = {"wins": w, "losses": l, "ties": t, "p_value": round(stats.sign_test(w, l), 6)}
    if "(all)" not in out["by_tag"]:
        out["by_tag"]["(all)"] = {"wins": 0, "losses": 0, "ties": 0, "p_value": 1.0}
    out["won_ids"], out["lost_ids"] = sorted(won), sorted(lost)
    return out


def render(res: Dict[str, Any], list_ids: bool = False) -> List[str]:
    lines = [f"# paired comparison: B vs A  layer={res['layer']}  metric={res['metric']}  paired={res['paired']}"
             f"  only_in_A={res['only_a']}  only_in_B={res['only_b']}"]
    if res["split_mismatch"]:
        lines.append(f"# warning: {res['split_mismatch']} paired case(s) are in different splits in A and B")
    lines.append(f"{'tag':<20} {'wins':>5} {'losses':>6} {'ties':>5} {'sign test p':>12}")
    for tag, r in res["by_tag"].items():
        lines.append(f"{tag:<20} {r['wins']:>5} {r['losses']:>6} {r['ties']:>5} {r['p_value']:>12.4f}")
    if list_ids:
        lines.append(f"# B won: {' '.join(res['won_ids']) or '-'}")
        lines.append(f"# B lost: {' '.join(res['lost_ids']) or '-'}")
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="baseline run_eval --json output")
    ap.add_argument("b", help="candidate run_eval --json output")
    ap.add_argument("--layer", default="combined", choices=("literal", "semantic", "combined", "old"))
    ap.add_argument("--metric", default="errors", choices=("errors", "fp", "fn", "note"))
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument("--list", action="store_true", help="print ids of cases B won and lost")
    x = ap.parse_args(argv)
    try:
        a, b = load_result(x.a), load_result(x.b)
    except (OSError, ValueError) as e:
        print(f"error: {e if isinstance(e, ValueError) else type(e).__name__}", file=sys.stderr)
        return 2
    res = compare(a, b, x.layer, x.metric)
    for ln in render(res, x.list):
        print(ln)
    if x.json_out:
        Path(x.json_out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
