"""End-to-end smoke test: the real provider (gate, literal, semantic via the REAL sidecar socket) on the synthetic
fixture graph, in a temp hermes_home. Prints node names / statuses only.

    .venv/bin/python -I eval/smoke_provider.py --socket run/embed.sock
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from plugin.provider import SarathiGraphProvider  # noqa: E402

OWNER = "15551234567"
KW = {"platform": "whatsapp", "agent_context": "primary", "chat_type": "dm", "user_id": OWNER}
MESSAGES = [
    "Ask Sammy if he's free on Sunday morning",                     # literal
    "we keep going back and forth about relocating to Portugal",    # semantic
    "try it out",                                                   # noise (short)
    "the menu bar app keeps crashing after the update",             # noise
    "Sammy said the gym was flooded again today",                # dedup: Sam Ortiz already injected
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    a = ap.parse_args()
    home = Path(tempfile.mkdtemp(prefix="sg-smoke-"))
    (home / "sarathi-graph.json").write_text(json.dumps({
        "graph_path": str(ROOT / "eval" / "fixtures" / "graph.json"), "owner_ids": [OWNER],
        "owner_node": "Arjun Mehta", "semantic_socket": str(Path(a.socket).resolve())}))
    p = SarathiGraphProvider()
    p.initialize("smoke", hermes_home=str(home), **KW)
    p.prefetch("warm up the index please now", session_id="smoke")  # starts the background embedding build
    from plugin import semantic
    for sem in semantic._REGISTRY.values():
        sem.wait(60)
    for i, m in enumerate(MESSAGES):
        t = time.perf_counter()
        out = p.prefetch(m, session_id="smoke")
        ms = (time.perf_counter() - t) * 1000
        names = [ln[2:].split(" (")[0] for ln in out.splitlines()[1:]]
        print(f"#{i} injected={names} prefetch_ms={ms:.1f}")
    for ln in (home / "logs" / "sarathi-graph.log").read_text().splitlines():
        e = json.loads(ln)
        if e["event"] in ("recall", "recall_empty", "semantic_state"):
            print(json.dumps({k: e[k] for k in ("event", "results", "semantic", "state", "nodes", "chunks") if k in e}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
