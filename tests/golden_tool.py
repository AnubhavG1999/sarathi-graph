"""Golden traces for the "defaults reproduce 2.0 exactly" check (tests/test_v21_equivalence.py).

`python tests/golden_tool.py write` was run once against the unmodified 2.0 plugin/ and eval/ to produce
tests/golden/v20_traces.json. The test re-runs the same traces against the current code with default v2.1 keys
and compares. All inputs are the synthetic fixtures in eval/fixtures/. The stub embedder stands in for the sidecar.

Provider traces: for each fixture and config variant, (a) one session that receives every case in order, and
(b) a fresh session per case. Each step records the injected text and the decision-log events, with wall-clock
fields (ts, ms, rank_ms) removed.

Eval traces: eval/run_eval.py --json output for several flag sets, with query timing removed.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "eval" / "fixtures"
GOLDEN = ROOT / "tests" / "golden" / "v20_traces.json"
OWNER = "15551234567"
OWNER_KW = {"platform": "whatsapp", "agent_context": "primary", "chat_type": "dm", "user_id": OWNER,
            "chat_id": f"{OWNER}@s.whatsapp.net"}

FIXTURES = [("graph.json", "cases.jsonl"), ("graph.json", "cases_v2.jsonl"), ("graph_v21.json", "cases_v21.jsonl")]
LOW = {"semantic_cutoff": 0.5, "semantic_margin": 0.05}  # stub similarities are low; this makes L2 fire
VARIANTS = {
    "default": {},
    "stub_low": dict(LOW),
    "always_k2": {**LOW, "semantic_when_literal": "always", "semantic_top_k": 2},
    "tight_budget": {**LOW, "max_chars": 400, "max_chars_per_node": 200, "semantic_max_notes": 3},
}
EVAL_FLAGS = {
    "default": ["--split", "all"],
    "low": ["--split", "all", "--cutoff", "0.5", "--margin", "0.05"],
    "low_session": ["--split", "all", "--cutoff", "0.5", "--margin", "0.05", "--session"],
    "always": ["--split", "all", "--cutoff", "0.5", "--margin", "0.05", "--semantic-when-literal", "always",
               "--semantic-top-k", "2"],
    "sweep": ["--sweep"],
}
TIMING = {"ts", "ms", "rank_ms", "query_ms"}


def strip_timing(x):
    if isinstance(x, dict):
        return {k: strip_timing(v) for k, v in x.items() if k not in TIMING}
    if isinstance(x, list):
        return [strip_timing(v) for v in x]
    return x


def _messages(cases: str) -> list[str]:
    out = []
    for ln in (FIX / cases).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            out.append(json.loads(ln)["message"])
    return out


def _read_log(home: Path) -> list[dict]:
    f = home / "logs" / "sarathi-graph.log"
    if not f.exists():
        return []
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]


def provider_trace(graph: str, cases: str, variant: dict, mode: str) -> list:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "eval"))
    from plugin import semantic
    from plugin.embed_client import EmbedError
    from plugin.provider import SarathiGraphProvider
    from stub_embedder import StubEmbedder

    semantic.reset_registry()
    tmp = Path(tempfile.mkdtemp(prefix="sg-golden-"))
    try:
        g = tmp / "graph.json"
        shutil.copy(FIX / graph, g)
        home = tmp / "home"
        home.mkdir()
        conf = {"graph_path": str(g), "owner_ids": [OWNER], "owner_node": "Arjun Mehta",
                "semantic_socket": str(tmp / "no.sock"), "semantic_model": "stub-bow-512", **variant}
        (home / "sarathi-graph.json").write_text(json.dumps(conf), encoding="utf-8")
        stub = StubEmbedder(error_cls=EmbedError)
        p = SarathiGraphProvider(embedder_factory=lambda s, m: stub)

        def start(sid: str) -> None:
            p.initialize(sid, hermes_home=str(home), **OWNER_KW)
            st = p._sessions[sid]
            sem = p._sem_index(st)
            sem.sync(*st.index.snapshot_keyed())
            assert sem.wait(30)

        steps = []
        seen = 0
        if mode == "session":
            start("s1")
        for i, msg in enumerate(_messages(cases)):
            sid = "s1" if mode == "session" else f"c{i}"
            if mode != "session":
                start(sid)
            out = p.prefetch(msg, session_id=sid)
            evs = _read_log(home)
            steps.append({"out": out, "events": strip_timing(evs[seen:])})
            seen = len(evs)
        return steps
    finally:
        semantic.reset_registry()
        shutil.rmtree(tmp, ignore_errors=True)


def eval_trace(graph: str, cases: str, flags: list[str]) -> dict:
    sys.path.insert(0, str(ROOT / "eval"))
    import importlib.util
    name = "sarathi_golden_run_eval"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / "run_eval.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    tmp = Path(tempfile.mkdtemp(prefix="sg-golden-eval-"))
    try:
        out = tmp / "out.json"
        args = ["--graph", str(FIX / graph), "--cases", str(FIX / cases), "--stub-embedder", "--quiet",
                "--owner-node", "Arjun Mehta", "--json", str(out), "--cache-dir", str(tmp / "c"), *flags]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = mod.main(args)
        assert rc == 0
        return strip_timing(json.loads(out.read_text(encoding="utf-8")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def all_traces() -> dict:
    out: dict = {"provider": {}, "eval": {}}
    for graph, cases in FIXTURES:
        for vname, v in VARIANTS.items():
            for mode in ("session", "fresh"):
                out["provider"][f"{graph}|{cases}|{vname}|{mode}"] = provider_trace(graph, cases, v, mode)
        for fname, flags in EVAL_FLAGS.items():
            out["eval"][f"{graph}|{cases}|{fname}"] = eval_trace(graph, cases, flags)
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["write"]:
        raise SystemExit("usage: python tests/golden_tool.py write   (only against the unmodified 2.0 code)")
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(all_traces(), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
                      encoding="utf-8")
    print(f"wrote {GOLDEN} ({GOLDEN.stat().st_size} bytes)")
