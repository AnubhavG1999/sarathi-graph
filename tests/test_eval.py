"""The eval harness runs end-to-end on the synthetic fixtures and never prints or writes message text."""
from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest

from conftest import FIXTURE_GRAPH, ROOT

CASES = ROOT / "eval" / "fixtures" / "cases.jsonl"
GRAPH = ROOT / "eval" / "fixtures" / "graph.json"
MESSAGES = [json.loads(x)["message"] for x in CASES.read_text(encoding="utf-8").splitlines() if x.strip()]
HAS_BASELINE = (ROOT / "plugin-current" / "__init__.py").is_file()


def run(*args, tmp_path=None):
    cmd = [sys.executable, "-I", str(ROOT / "eval" / "run_eval.py"), "--graph", str(GRAPH), "--cases", str(CASES),
           "--owner-node", "Arjun Mehta", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return r.stdout + r.stderr


GRAPH_TEXT = GRAPH.read_text(encoding="utf-8").lower()
HARNESS_WORDS = {"notification", "semantic", "literal", "combined", "precision", "recommendation", "session"}
DISTINCTIVE = sorted({w for m in MESSAGES for w in re.findall(r"[^\W\d_]{7,}", m.lower())
                      if w not in GRAPH_TEXT and w not in HARNESS_WORDS})


def assert_no_text(out: str):
    low = out.lower()
    for m in MESSAGES:
        assert m not in out
    leaked = [w for w in DISTINCTIVE if re.search(rf"\b{re.escape(w)}\b", low)]
    assert leaked == [], leaked
    assert len(DISTINCTIVE) > 20  # the check has teeth


def test_fixture_shape():
    rows = [json.loads(x) for x in CASES.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows) >= 60
    assert sum(1 for r in rows if not r["expected"]) / len(rows) >= 0.5
    assert sum(1 for r in rows if str(r.get("tag", "")).startswith("banglish")) >= 8
    nodes = json.loads(GRAPH.read_text(encoding="utf-8"))["nodes"]
    assert 20 <= len(nodes) <= 30
    assert all(e in nodes for r in rows for e in r["expected"])


def test_no_semantic(tmp_path):
    out = run("--no-semantic")
    assert "# totals" in out and "literal" in out
    assert_no_text(out)


def test_stub_embedder_with_sweep_and_json(tmp_path):
    j = tmp_path / "out.json"
    out = run("--stub-embedder", "--sweep", "--json", str(j))
    assert "# semantic: stub" in out and "# recommendation" in out
    assert_no_text(out)
    data = j.read_text(encoding="utf-8")
    assert_no_text(data)
    d = json.loads(data)
    assert set(d["totals"]) == {"literal", "semantic", "combined"} | ({"old"} if HAS_BASELINE else set())
    # default --split dev: the sweep sees dev cases only
    assert d["split"] == "dev" and 0 < len(d["cases"]) < len(MESSAGES) and d["sweep"]["recommendation"]
    assert all(c["split"] == "dev" for c in d["cases"])
    # 33 cutoffs x 6 margins
    assert len(d["sweep"]["table"]) == 33 * 6


def test_session_mode(tmp_path):
    out = run("--stub-embedder", "--session", "--quiet")
    assert "session=True" in out
    assert_no_text(out)


@pytest.mark.skipif(not HAS_BASELINE, reason="needs the 1.x plugin in ./plugin-current (not shipped)")
def test_literal_beats_old_on_noise(tmp_path):
    j = tmp_path / "o.json"
    run("--no-semantic", "--quiet", "--json", str(j))
    t = json.loads(j.read_text())["totals"]
    assert t["literal"]["silence_rate"] == 1.0
    assert t["old"]["silence_rate"] < 0.6
    assert t["literal"]["precision"] > t["old"]["precision"]


def test_config_values_coerced_and_used(tmp_path):
    # --config feeds the provider's own _coerce()d values (skip_patterns, literal_*, semantic_*)
    conf = tmp_path / "sarathi-graph.json"
    conf.write_text(json.dumps({"skip_patterns": [".*"], "semantic_cutoff": 5, "semantic_margin": 0.07,
                                "literal_min_len": 4, "literal_first_names": "no", "top_k": 2,
                                "semantic_min_words": 6, "semantic_max_notes": 2, "owner_node": "Arjun Mehta",
                                "layers": True}))
    j = tmp_path / "c.json"
    cmd = [sys.executable, "-I", str(ROOT / "eval" / "run_eval.py"), "--graph", str(GRAPH), "--cases", str(CASES),
           "--config", str(conf), "--stub-embedder", "--quiet", "--json", str(j)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "# config: file  skip_patterns=1" in r.stdout and "literal_first_names=False" in r.stdout
    assert "max_notes=2" in r.stdout and "owner_node=set" in r.stdout
    assert_no_text(r.stdout)
    d = json.loads(j.read_text())
    assert d["params"]["cutoff"] == 0.99  # clamped exactly like the provider
    assert d["params"]["margin"] == 0.07 and d["params"]["top_k"] == 2 and d["params"]["min_words"] == 6
    assert d["params"]["literal_min_len"] == 4 and d["params"]["config"] is True
    assert all(c["skip"] == "notification" for c in d["cases"])  # the config's skip_patterns, not the defaults
    assert d["totals"]["literal"]["tp"] == 0


def test_cli_flag_overrides_config(tmp_path):
    conf = tmp_path / "sarathi-graph.json"
    conf.write_text(json.dumps({"semantic_cutoff": 0.9, "top_k": 2}))
    j = tmp_path / "c.json"
    run("--config", str(conf), "--no-semantic", "--quiet", "--cutoff", "0.6", "--json", str(j))
    d = json.loads(j.read_text())
    assert d["params"]["cutoff"] == 0.6 and d["params"]["top_k"] == 2


def test_default_config_matches_provider_defaults(tmp_path):
    j = tmp_path / "c.json"
    out = run("--no-semantic", "--quiet", "--json", str(j))
    assert "# config: defaults  skip_patterns=3" in out
    d = json.loads(j.read_text())["params"]
    assert (d["cutoff"], d["margin"], d["semantic_top_k"], d["top_k"], d["min_words"], d["literal_min_len"]) == \
        (0.70, 0.04, 1, 3, 4, 3)


def _eval_json(tmp_path, *args):
    j = tmp_path / f"e{len(list(tmp_path.iterdir()))}.json"
    run("--stub-embedder", "--quiet", "--json", str(j), *args)
    return json.loads(j.read_text())


def test_when_literal_modes(tmp_path):
    nf = _eval_json(tmp_path)  # default none_found
    al = _eval_json(tmp_path, "--semantic-when-literal", "always")
    assert nf["params"]["semantic_when_literal"] == "none_found" and al["params"]["semantic_when_literal"] == "always"
    hit = [c for c in nf["cases"] if c["lit"]]
    assert hit and all(c["sem_status"] == "literal_hit" and c["sem"] == [] for c in hit)
    assert all(c["sem_status"] != "literal_hit" for c in nf["cases"] if not c["lit"])
    assert all(c["sem_status"] != "literal_hit" for c in al["cases"])
    # cases without a literal hit are unaffected by the mode
    for a, b in zip(nf["cases"], al["cases"]):
        if not a["lit"]:
            assert a["sem"] == b["sem"] and a["sem_status"] == b["sem_status"]


def test_when_literal_from_config_and_cli_override(tmp_path):
    conf = tmp_path / "sarathi-graph.json"
    conf.write_text(json.dumps({"semantic_when_literal": "always"}))
    assert _eval_json(tmp_path, "--config", str(conf))["params"]["semantic_when_literal"] == "always"
    d = _eval_json(tmp_path, "--config", str(conf), "--semantic-when-literal", "none_found")
    assert d["params"]["semantic_when_literal"] == "none_found"
    conf.write_text(json.dumps({"semantic_when_literal": "bogus"}))  # invalid -> provider default
    assert _eval_json(tmp_path, "--config", str(conf))["params"]["semantic_when_literal"] == "none_found"


@pytest.mark.parametrize("mode", ["none_found", "always"])
def test_when_literal_session_parity_with_provider(tmp_path, mode):
    """Eval --session (dedup in case order) and the provider over one session agree on L1, L2 and literal_hit."""
    from conftest import make_provider, read_log, wait_vectors
    from plugin.embed_client import EmbedError
    from stub_embedder import StubEmbedder

    ev = _eval_json(tmp_path, "--split", "all", "--session", "--cutoff", "0.5", "--margin", "0.05",
                    "--semantic-when-literal", mode)["cases"]
    p, home = make_provider(tmp_path, FIXTURE_GRAPH, StubEmbedder(error_cls=EmbedError), max_chars=4000,
                            max_chars_per_node=2000, semantic_when_literal=mode)
    wait_vectors(p)
    compared = n_skip = 0
    for msg, case in zip(MESSAGES, ev):
        before = len(read_log(home))
        p.prefetch(msg, session_id="s1")
        new = [e for e in read_log(home)[before:] if e["event"] in ("recall", "recall_empty")]
        if not new:  # trivial prompt: the provider returns before logging
            continue
        e = new[-1]
        res = e.get("results", [])
        assert [r[0] for r in res if r[2] == "literal"] == case["lit"], case["idx"]
        assert [r[0] for r in res if r[2] == "semantic"] == [n for n, _ in case["sem"]], case["idx"]
        assert (e["semantic"]["status"] == "literal_hit") == (case["sem_status"] == "literal_hit"), case["idx"]
        n_skip += case["sem_status"] == "literal_hit"
        compared += 1
    assert compared >= 60
    assert (n_skip > 0) == (mode == "none_found")


@pytest.mark.skipif(HAS_BASELINE, reason="./plugin-current present, so the 'old' row is expected")
def test_no_baseline_omits_old_row(tmp_path):
    j = tmp_path / "nb.json"
    out = run("--no-semantic", "--json", str(j))
    d = json.loads(j.read_text())
    assert "old" not in d["totals"] and all("old" not in c for c in d["cases"])
    assert "old=" not in out


def test_missing_baseline_dir_exits_cleanly(tmp_path):
    cmd = [sys.executable, "-I", str(ROOT / "eval" / "run_eval.py"), "--graph", str(GRAPH), "--cases", str(CASES),
           "--no-semantic", "--baseline", str(tmp_path / "missing")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "--baseline" in r.stderr


def test_bad_config_exits_cleanly(tmp_path):
    conf = tmp_path / "bad.json"
    conf.write_text("{nope")
    cmd = [sys.executable, "-I", str(ROOT / "eval" / "run_eval.py"), "--graph", str(GRAPH), "--cases", str(CASES),
           "--config", str(conf), "--no-semantic"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "cannot read --config" in r.stderr


def test_socket_unreachable_exits_cleanly(tmp_path):
    cmd = [sys.executable, "-I", str(ROOT / "eval" / "run_eval.py"), "--graph", str(GRAPH), "--cases", str(CASES),
           "--socket", str(tmp_path / "none.sock")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "not reachable" in r.stderr


def _load_run_eval():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_eval_mod", ROOT / "eval" / "run_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_sweep_range_grid():
    m = _load_run_eval()
    d = m.sweep_cutoffs(*m._sweep_range(m.DEFAULT_SWEEP_RANGE))
    assert d == [round(0.60 + 0.01 * i, 2) for i in range(33)] and len(d) == 33
    assert len(m.sweep_cutoffs(*m._sweep_range("0.30:0.95"))) == 66


@pytest.mark.parametrize("bad", ["0.9:0.5", "0.5:0.5", "-0.1:0.5", "0.5:1.1", "abc", "0.5"])
def test_sweep_range_rejects_bad(bad):
    r = subprocess.run([sys.executable, "-I", str(ROOT / "eval" / "run_eval.py"), "--graph", str(GRAPH),
                        "--cases", str(CASES), "--stub-embedder", "--sweep", "--sweep-range", bad],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "sweep-range" in r.stderr


def test_sweep_range_flag_widens_table(tmp_path):
    j = tmp_path / "o.json"
    run("--stub-embedder", "--sweep", "--sweep-range", "0.30:0.95", "--quiet", "--json", str(j))
    assert len(json.loads(j.read_text())["sweep"]["table"]) == 66 * 6
