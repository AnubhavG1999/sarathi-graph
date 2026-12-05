"""Deterministic, stratified dev/holdout split of an eval cases file.

    python -I eval/split.py --cases C.jsonl [--out C.split.json] [--dev-frac 0.6] [--rebuild] [--check]

Each case goes to "dev" (about 60%) or "holdout" (about 40%). Within each primary tag, cases are taken in the order
of sha256("sarathi-split-v1:" + id), and each one goes to whichever side keeps that tag's dev share closest to
--dev-frac (ties go to dev). The result depends only on the ids, never on file order or message text.

The split is written to a sidecar file (default: next to the cases file, "<name>.split.json", mode 0600). It holds
ids and split names only, no text. When the sidecar already exists, its assignments are kept and only new ids are
placed, so adding cases never moves an existing case between dev and holdout. --rebuild ignores the old file.
--check only reports whether the sidecar is complete and does not write.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
SALT = "sarathi-split-v1:"
DEV, HOLDOUT = "dev", "holdout"
VERSION = 1


def _cases_mod():
    if "sarathi_eval_cases" in sys.modules:
        return sys.modules["sarathi_eval_cases"]
    spec = importlib.util.spec_from_file_location("sarathi_eval_cases", HERE / "cases.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sarathi_eval_cases"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def split_hash(cid: str) -> str:
    return hashlib.sha256((SALT + cid).encode("utf-8")).hexdigest()


def assign(cases: List[Dict[str, Any]], existing: Optional[Dict[str, str]] = None,
           dev_frac: float = 0.6) -> Dict[str, str]:
    """Return {id: "dev"|"holdout"} for every case. Ids in `existing` keep their split."""
    if not 0.0 < dev_frac < 1.0:
        raise ValueError("dev_frac must be between 0 and 1")
    existing = existing or {}
    out: Dict[str, str] = {}
    strata: Dict[str, List[str]] = {}
    for c in cases:
        strata.setdefault(c["primary_tag"], []).append(c["id"])
    for tag in sorted(strata):
        ids = strata[tag]
        n_dev = n_hold = 0
        new = []
        for cid in ids:
            s = existing.get(cid)
            if s in (DEV, HOLDOUT):
                out[cid] = s
                n_dev += s == DEV
                n_hold += s == HOLDOUT
            else:
                new.append(cid)
        for cid in sorted(new, key=split_hash):
            total = n_dev + n_hold + 1
            target = dev_frac * total
            if abs(n_dev + 1 - target) <= abs(n_dev - target):
                out[cid] = DEV
                n_dev += 1
            else:
                out[cid] = HOLDOUT
                n_hold += 1
    return out


def default_path(cases_path: Any) -> Path:
    p = Path(cases_path).expanduser()
    stem = p.name[:-len(".jsonl")] if p.name.endswith(".jsonl") else p.name
    return p.with_name(stem + ".split.json")


def read_split(path: Any) -> Dict[str, str]:
    p = Path(path).expanduser()
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or not isinstance(d.get("assign"), dict):
        raise ValueError("split file has no 'assign' object")
    return {str(k): str(v) for k, v in d["assign"].items() if v in (DEV, HOLDOUT)}


def write_split(path: Any, mapping: Dict[str, str], dev_frac: float) -> None:
    p = Path(path).expanduser()
    data = {"version": VERSION, "salt": SALT, "dev_frac": dev_frac,
            "assign": {k: mapping[k] for k in sorted(mapping)}}
    tmp = p.with_name(p.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(p))


def resolve(cases: List[Dict[str, Any]], split_path: Any, dev_frac: float = 0.6) -> Dict[str, str]:
    """Assignments for run_eval: the sidecar's entries plus in-memory placement of ids it lacks. Never writes."""
    return assign(cases, read_split(split_path), dev_frac)


def summary(cases: List[Dict[str, Any]], mapping: Dict[str, str]) -> List[str]:
    by = Counter((c["primary_tag"], mapping.get(c["id"], "?")) for c in cases)
    tags = sorted({c["primary_tag"] for c in cases})
    lines = [f"{'primary_tag':<20} {'dev':>4} {'holdout':>7}"]
    for t in tags:
        lines.append(f"{t:<20} {by[(t, DEV)]:>4} {by[(t, HOLDOUT)]:>7}")
    nd = sum(1 for c in cases if mapping.get(c["id"]) == DEV)
    lines.append(f"{'all':<20} {nd:>4} {len(cases) - nd:>7}")
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", default="", help="sidecar path (default: <cases>.split.json)")
    ap.add_argument("--dev-frac", type=float, default=0.6)
    ap.add_argument("--rebuild", action="store_true", help="ignore an existing sidecar and reassign every id")
    ap.add_argument("--check", action="store_true", help="report only; exit 1 if the sidecar lacks some ids")
    a = ap.parse_args(argv)
    try:
        cases = _cases_mod().load_cases(a.cases)
    except (OSError, ValueError) as e:
        print(f"error: cannot read --cases: {e if isinstance(e, ValueError) else type(e).__name__}", file=sys.stderr)
        return 2
    out = Path(a.out).expanduser() if a.out else default_path(a.cases)
    try:
        existing = {} if a.rebuild else read_split(out)
    except (OSError, ValueError) as e:
        print(f"error: cannot read split file: {type(e).__name__}", file=sys.stderr)
        return 2
    mapping = assign(cases, existing, a.dev_frac)
    ids = {c["id"] for c in cases}
    missing = sorted(ids - set(existing))
    stale = sorted(set(existing) - ids)
    for ln in summary(cases, mapping):
        print(ln)
    print(f"# split file: {out.name}  existing={len(existing)}  new={len(missing)}  not_in_cases={len(stale)}")
    if a.check:
        return 1 if missing else 0
    # keep stale entries: a case removed and later re-added must land on the same side
    merged = dict(existing)
    merged.update(mapping)
    write_split(out, merged, a.dev_frac)
    print(f"# wrote {len(merged)} assignments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
