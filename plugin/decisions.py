"""Decision log: one JSON line per event in <hermes_home>/logs/sarathi-graph.log. Never raises.

Callers pass only metadata (node names, scores, counts); never note text, query text or raw ids.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOG_NAME = "sarathi-graph.log"
MAX_BYTES = 1_000_000


def session_tag(session_id: Any) -> str:
    return hashlib.sha256(str(session_id or "").encode("utf-8")).hexdigest()[:8]


def log_event(hermes_home: Any, event: dict) -> None:
    try:
        if not hermes_home:
            return
        d = Path(str(hermes_home)) / "logs"
        d.mkdir(parents=True, exist_ok=True)
        path = d / LOG_NAME
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        rec.update(event)
        if "session_id" in rec:
            rec["session"] = session_tag(rec.pop("session_id"))
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        try:
            if path.stat().st_size + len(line.encode("utf-8")) > MAX_BYTES:
                os.replace(path, d / (LOG_NAME + ".1"))
        except FileNotFoundError:
            pass
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass
