"""Eval case loading shared by run_eval.py, split.py and label.py. Standard library only.

Case format (one JSON object per line):

    {"message": str, "expected": [node names]}                      # 2.0 format, still valid
    optional: "tag": str                                            # 2.0 single tag
              "tags": [str, ...]                                    # v2: several tags
              "expected_note": str                                  # v2: substring the injected text should contain
              "id": str                                             # v2: stable id; derived from the message if absent

The primary tag (used to stratify the dev/holdout split) is "tag" if present, else the first of "tags", else
"noise" for rows with no expected nodes and "untagged" otherwise. All tags of a case count in per-tag reports.

A derived id is "m" + the first 12 hex digits of sha256(message). It never contains message text. Two rows with
the same message get the suffixes "~2", "~3", ... in file order.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ID_PREFIX = "m"


def derive_id(message: str) -> str:
    return ID_PREFIX + hashlib.sha256(str(message).encode("utf-8")).hexdigest()[:12]


def _str_list(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v.strip() else []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if str(x).strip()]
    raise ValueError("expected a string or a list of strings")


def normalize(d: Dict[str, Any], lineno: int = 0) -> Dict[str, Any]:
    """One raw JSON object -> a case dict with keys id, message, expected, tags, primary_tag, expected_note.
    Errors name the line number only, never the content."""
    if not isinstance(d, dict) or "message" not in d:
        raise ValueError(f"line {lineno}: a case needs a 'message' field")
    msg = str(d["message"])
    try:
        expected = _str_list(d.get("expected", []))
        tags: List[str] = []
        for t in _str_list(d.get("tag")) + _str_list(d.get("tags")):
            if t not in tags:
                tags.append(t)
    except ValueError as e:
        raise ValueError(f"line {lineno}: {e}") from None
    note = d.get("expected_note")
    note = str(note) if note is not None and str(note) != "" else None
    cid = d.get("id")
    cid = str(cid).strip() if cid is not None and str(cid).strip() else None
    primary = tags[0] if tags else ("noise" if not expected else "untagged")
    return {"id": cid, "id_explicit": cid is not None, "message": msg, "expected": expected, "tags": tags or [primary],
            "primary_tag": primary, "expected_note": note}


def assign_ids(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fill in derived ids and make every id unique (file order decides the ~N suffix)."""
    seen: Dict[str, int] = {}
    for c in cases:
        base = c["id"] if c["id"] is not None else derive_id(c["message"])
        n = seen.get(base, 0) + 1
        seen[base] = n
        c["id"] = base if n == 1 else f"{base}~{n}"
    return cases


def load_cases(path: Any) -> List[Dict[str, Any]]:
    """Read a JSONL cases file (2.0 or v2 format)."""
    out = []
    with open(Path(path).expanduser(), encoding="utf-8") as f:
        for i, ln in enumerate(f, 1):
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                raise ValueError(f"line {i}: not valid JSON") from None
            out.append(normalize(d, i))
    return assign_ids(out)


def matches_tags(case: Dict[str, Any], wanted: Optional[List[str]]) -> bool:
    return not wanted or any(t in wanted for t in case["tags"])
