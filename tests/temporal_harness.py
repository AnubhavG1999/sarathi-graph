"""Shared test harness: synthetic graphs, a deterministic stub embedder, and a scenario runner for the plugin.

Every name here is invented. Nothing reads ~/.hermes: each run uses a fresh temporary hermes_home.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

from plugin import semantic as _semantic
from plugin.index import GraphIndex
from plugin.provider import SarathiGraphProvider

OWNER_ID = "15550001111@s.whatsapp.net"
INIT_KW = {"platform": "whatsapp", "agent_context": "primary", "chat_type": "dm", "user_id": OWNER_ID}
DIM = 96
VOLATILE = {"ts", "ms", "rank_ms"}


class StubEmbedder:
    """Bag of hashed words, L2-normalised. Deterministic, so cosine scores are stable across runs."""

    def __init__(self, socket_path: str = "", model_id: str = "stub-model") -> None:
        self.model_id = model_id

    def embed(self, texts, kind, timeout):
        out = []
        for t in texts:
            v = [0.0] * DIM
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                v[h % DIM] += 1.0 if (h >> 8) & 1 else -1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def string_graph() -> dict:
    """A graph that uses only legacy string notes (the format every existing graph.json has today)."""
    return {
        "nodes": {
            "Tobias Quill": {"type": "person", "aliases": ["Toby"], "tags": ["friend"], "added": "2025-01-02",
                             "notes": ["2025-01-02: works as a lighthouse engineer in Port Verane",
                                       "2025-03-10: GitHub handle is tquill-old",
                                       "2025-04-01: Correction: GitHub handle is tquill",
                                       "2025-05-20: collects antique barometers"]},
            "Marisol Fenwick": {"type": "person", "aliases": ["Mari"], "tags": [], "added": "2025-02-01",
                                "notes": ["2025-02-01: runs a ceramics studio called Kiln and Crow",
                                          "2025-06-11: training for the Haverford half marathon"]},
            "Owner Person": {"type": "person", "aliases": ["me"], "tags": [], "added": "2025-01-01",
                             "notes": ["2025-01-01: the owner"]},
            "Kiln and Crow": {"type": "org", "aliases": [], "tags": [], "added": "2025-02-01",
                              "notes": ["ceramics studio in Old Lantern Street"]},
            "Ravi Ostrander": {"type": "person", "aliases": [], "tags": [], "added": "2025-03-03",
                               "notes": ["2025-03-03: plays cello in the Port Verane orchestra",
                                         "2025-07-07: moved to Bellmoor for a new job"]},
        },
        "edges": [
            {"a": "Marisol Fenwick", "rel": "owns", "b": "Kiln and Crow"},
            {"a": "Tobias Quill", "rel": "friend of", "b": "Ravi Ostrander"},
        ],
        "circles": {"Port Verane": {"members": ["Tobias Quill", "Ravi Ostrander"], "facts": ["sailed together"]}},
    }


QUERIES = [
    "what is Toby's GitHub handle again",
    "how is Marisol doing these days",
    "remind me who plays cello in the orchestra",
    "the person who collects antique barometers",
    "is Ravi Ostrander still in Port Verane",
    "ok",
    "Toby again, what about his barometers",
    "ceramics studio called Kiln and Crow",
]

CONFIGS = {
    "default": {},
    "low_cutoff": {"semantic_cutoff": 0.5, "semantic_margin": 0.0, "semantic_top_k": 2},
    "note_level": {"note_level": True, "semantic_cutoff": 0.5, "semantic_margin": 0.0, "semantic_top_k": 2,
                   "neighbour_expansion": True, "session_focus": True},
}


def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [_strip(x) for x in obj]
    return obj


def run_scenarios(graph: dict, queries=QUERIES, configs=CONFIGS) -> dict:
    """For each config: injected text per query plus the decision log, with timing fields removed."""
    result = {}
    for cname, extra in configs.items():
        _semantic.reset_registry()
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            gpath = Path(td) / "graph.json"
            gpath.write_text(json.dumps(graph, indent=1, ensure_ascii=False), encoding="utf-8")
            cfg = {"graph_path": str(gpath), "owner_ids": OWNER_ID, "owner_node": "Owner Person", **extra}
            (home / "sarathi-graph.json").write_text(json.dumps(cfg), encoding="utf-8")
            # Build vectors up front so the background thread never races the queries.
            gi = GraphIndex(gpath)
            gi.refresh()
            nodes, key = gi.snapshot_keyed()
            sem = _semantic.get_index(str(gpath), "~/.hermes/run/sarathi-embed.sock", "BAAI/bge-small-en-v1.5",
                                      factory=lambda s, m: StubEmbedder(s, m),
                                      cache_dir=home / "cache" / "sarathi-graph",
                                      max_notes=0 if extra.get("note_level") else 12)
            sem.sync(nodes, key)
            assert sem.wait(10)
            prov = SarathiGraphProvider(embedder_factory=lambda s, m: StubEmbedder(s, m))
            prov.initialize("sess-1", hermes_home=str(home), **INIT_KW)
            outs = [prov.prefetch(q, session_id="sess-1") for q in queries]
            logf = home / "logs" / "sarathi-graph.log"
            lines = [_strip(json.loads(x)) for x in logf.read_text(encoding="utf-8").splitlines()] \
                if logf.exists() else []
            result[cname] = {"injected": outs, "log": lines}
    _semantic.reset_registry()
    return result
