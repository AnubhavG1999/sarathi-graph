"""Provider: L1+L2 merge, statuses, sidecar failure fallback, breaker, dedup, budget, logging."""
from __future__ import annotations

import json
import os
import time

import pytest

from conftest import OWNER_KW, StubEmbedder, EmbedError, make_provider, read_log, wait_vectors, write_graph
from fakesock import FakeServer, ok_reply
from plugin import semantic
from plugin.index import _parse
from plugin.provider import HEADER, SarathiGraphProvider, _line, _coerce

# Notes are short so the stub bag-of-words gives clear, deterministic similarities.
SG = {"nodes": {
    "Arjun Mehta": {"type": "person", "aliases": ["Arjun"], "notes": ["2026-01-01: climbing sundays gym owner"]},
    "Sam Ortiz": {"type": "person", "aliases": ["Sammy"], "notes": ["2026-01-01: climbing sundays gym",
                                                                   "2026-02-01: fintech backend engineer"]},
    "Priya Nair": {"type": "person", "notes": ["2026-01-01: sister law baking bread"]},
    "Hiking": {"type": "interest", "notes": ["2026-01-01: mountain trails weekends"]},
}, "edges": []}
CLIMB_Q = "who bouldering sundays gym friend"      # stub: Sam Ortiz via his note (bouldering -> climbing)
BAKE_Q = "sister law baking bread lately"            # stub: Priya Nair


@pytest.fixture
def sg(tmp_path):
    return write_graph(tmp_path / "sg.json", json.loads(json.dumps(SG)))


def ready(tmp_path, graph, stub, **cfg):
    p, home = make_provider(tmp_path, graph, stub, **cfg)
    wait_vectors(p)
    return p, home


def last(home, event=None):
    evs = [e for e in read_log(home) if event is None or e["event"] == event]
    return evs[-1] if evs else None


# ---------------------------------------------------------------- semantic path with stub
def test_semantic_indirect_reference(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub)
    out = p.prefetch(CLIMB_Q, session_id="s1")
    assert out.startswith(HEADER) and "- Sam Ortiz (person; aka Sammy)" in out
    ev = last(home, "recall")
    assert ev["results"][0][0] == "Sam Ortiz" and ev["results"][0][2] == "semantic"
    assert ev["semantic"]["status"] == "ok" and ev["semantic"]["top"][0][0] == "Sam Ortiz"


def test_owner_excluded_from_semantic(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub)
    p.prefetch("climbing sundays gym owner", session_id="s1")  # best match is the owner node itself
    ev = last(home)
    assert all(n != "Arjun Mehta" for n, _ in ev["semantic"]["top"])


def test_literal_first_then_semantic(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, semantic_top_k=2, semantic_when_literal="always")
    out = p.prefetch("Hiking plus " + BAKE_Q, session_id="s1")
    ev = last(home, "recall")
    assert [r[2] for r in ev["results"]] == ["literal", "semantic"]
    assert [r[0] for r in ev["results"]] == ["Hiking", "Priya Nair"]
    assert ev["results"][0][1] == 1.0
    assert out.index("- Hiking") < out.index("- Priya Nair")


def test_status_full_when_literal_fills_top_k(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, top_k=1, semantic_when_literal="always")
    p.prefetch("Hiking and " + BAKE_Q, session_id="s1")
    assert last(home)["semantic"]["status"] == "full"
    assert stub.calls["query"] == 0


# ---------------------------------------------------------------- semantic_when_literal
def test_when_literal_default_skips_l2_on_literal_hit(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, semantic_top_k=2)  # default: none_found
    out = p.prefetch("Hiking plus " + BAKE_Q, session_id="s1")
    assert "- Hiking" in out and "Priya" not in out
    ev = last(home, "recall")
    assert ev["semantic"] == {"status": "literal_hit"} and [r[0] for r in ev["results"]] == ["Hiking"]
    assert stub.calls["query"] == 0


def test_when_literal_none_found_still_runs_l2_without_literal(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, semantic_when_literal="none_found")
    assert "Priya Nair" in p.prefetch(BAKE_Q, session_id="s1")
    assert last(home, "recall")["semantic"]["status"] == "ok" and stub.calls["query"] == 1


def test_when_literal_always_runs_l2(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, semantic_top_k=2, semantic_when_literal="always")
    out = p.prefetch("Hiking plus " + BAKE_Q, session_id="s1")
    assert "- Hiking" in out and "- Priya Nair" in out
    assert last(home, "recall")["semantic"]["status"] == "ok" and stub.calls["query"] == 1


def test_when_literal_counts_already_injected_hits(tmp_path, sg, stub):
    # dedup interaction: Hiking was injected earlier, so L1 yields nothing new, but it still hit -> L2 skipped
    p, home = ready(tmp_path, sg, stub)
    assert "- Hiking" in p.prefetch("Hiking this weekend", session_id="s1")
    assert p.prefetch("Hiking plus " + BAKE_Q, session_id="s1") == ""
    ev = last(home)
    assert ev["event"] == "recall_empty" and ev["semantic"]["status"] == "literal_hit"
    assert ev["literal"]["n"] == 0 and stub.calls["query"] == 0


def test_when_literal_always_with_dedup_fills_from_l2(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, semantic_when_literal="always")
    assert "- Hiking" in p.prefetch("Hiking this weekend", session_id="s1")
    out = p.prefetch("Hiking plus " + BAKE_Q, session_id="s1")
    assert "- Priya Nair" in out and "- Hiking" not in out
    assert last(home, "recall")["semantic"]["status"] == "ok"


def test_when_literal_owner_only_mention_does_not_skip(tmp_path, sg, stub):
    # the owner node is never a literal hit, so naming the owner leaves L2 on
    p, home = ready(tmp_path, sg, stub)
    assert "Priya Nair" in p.prefetch("Arjun " + BAKE_Q, session_id="s1")
    assert last(home, "recall")["semantic"]["status"] == "ok"


def test_when_literal_config_reload_applies(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, semantic_when_literal="always")
    p.prefetch("Hiking plus " + BAKE_Q, session_id="s1")
    assert last(home, "recall")["semantic"]["status"] == "ok"
    conf = json.loads((home / "sarathi-graph.json").read_text())
    conf["semantic_when_literal"] = "none_found"
    (home / "sarathi-graph.json").write_text(json.dumps(conf))
    os.utime(home / "sarathi-graph.json", ns=(time.time_ns(), time.time_ns() + 10_000_000))
    p.prefetch("Sammy plus " + CLIMB_Q, session_id="s1")
    assert last(home)["semantic"]["status"] == "literal_hit"


@pytest.mark.parametrize("raw, want", [("always", "always"), ("none_found", "none_found"), (" ALWAYS ", "always"),
                                       ("None_Found", "none_found")])
def test_when_literal_coerce_valid(raw, want):
    assert _coerce({"semantic_when_literal": raw}) == {"semantic_when_literal": want}


@pytest.mark.parametrize("raw", ["sometimes", "", None, True, 1, ["always"]])
def test_when_literal_coerce_invalid_keeps_default(raw):
    from plugin.provider import DEFAULTS
    assert _coerce({"semantic_when_literal": raw, "top_k": 2}) == {"top_k": 2}
    assert DEFAULTS["semantic_when_literal"] == "none_found"


def test_when_literal_in_schema_and_defaults():
    from plugin.provider import DEFAULTS
    f = {x["key"]: x for x in SarathiGraphProvider().get_config_schema()}["semantic_when_literal"]
    assert f["default"] == DEFAULTS["semantic_when_literal"] == "none_found"
    assert set(f["enum"]) == {"always", "none_found"}
    assert (DEFAULTS["semantic_cutoff"], DEFAULTS["semantic_margin"]) == (0.70, 0.04)


def test_status_short(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub)
    p.prefetch("baking bread https://example.com/a/b/c", session_id="s1")  # 2 words after URL strip
    assert last(home)["semantic"]["status"] == "short"
    assert stub.calls["query"] == 0


def test_notification_skips_both_layers(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub)
    assert p.prefetch("[notification] Sammy sent you sister law baking bread", session_id="s1") == ""
    ev = last(home)
    assert ev["event"] == "recall_empty" and ev["skip"] == "notification"
    assert ev["semantic"]["status"] == "notification"
    assert stub.calls["query"] == 0


def test_invalid_skip_pattern_dropped_and_warned_once(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, skip_patterns=["(unclosed", r"^Bot:"])
    assert p.prefetch("Bot: Sammy hello there friend", session_id="s1") == ""
    assert "Sammy" in p.prefetch("Sammy hello there friend", session_id="s1")
    warns = [e for e in read_log(home) if e["event"] == "config_warning"]
    assert len(warns) == 1 and warns[0]["invalid"] == 1 and "(unclosed" not in json.dumps(warns)


def test_layers_literal_kill_switch(tmp_path, sg, stub):
    p, home = make_provider(tmp_path, sg, stub, layers="literal")
    assert "Sam Ortiz" in p.prefetch("Sammy " + CLIMB_Q, session_id="s1")
    assert p.prefetch(BAKE_Q, session_id="s1") == ""
    assert stub.calls == {"query": 0, "passage": 0} and semantic._REGISTRY == {}
    assert last(home)["semantic"]["status"] == "off"


def test_no_vectors_status(tmp_path, sg, stub):
    stub.fail = "down"  # passage build fails -> no vectors
    p, home = make_provider(tmp_path, sg, stub)
    p.prefetch(BAKE_Q, session_id="s1")
    semantic._REGISTRY and list(semantic._REGISTRY.values())[0].wait(5)
    p.prefetch(BAKE_Q + " again", session_id="s1")
    assert last(home)["semantic"]["status"] == "no_vectors"
    assert stub.calls["query"] == 0


def test_semantic_below_cutoff_silent(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, semantic_cutoff=0.9)
    assert p.prefetch(BAKE_Q, session_id="s1") == ""
    ev = last(home)
    assert ev["event"] == "recall_empty" and ev["semantic"]["status"] == "ok"
    assert ev["semantic"]["top"][0][0] == "Priya Nair"


# ---------------------------------------------------------------- sidecar failures
def cached_provider(tmp_path, graph, sock, **cfg):
    """Provider with the REAL SocketEmbedder, whose vectors were pre-built into the cache by a stub."""
    cfg.setdefault("semantic_model", "sock-model")
    cfg.setdefault("semantic_when_literal", "always")  # these tests send a literal name AND need L2 to run
    p, home = make_provider(tmp_path, graph, None, semantic_socket=str(sock), **cfg)
    pre = semantic.SemanticIndex(StubEmbedder("sock-model", error_cls=EmbedError),
                                 home / "cache" / "sarathi-graph" / "emb-sock-model.json")
    st = p._sessions["s1"]
    pre.sync(*st.index.snapshot_keyed())
    assert pre.wait(5)
    sem = wait_vectors(p)
    assert sem.ready_nodes() == len(SG["nodes"])
    return p, home, sem


def test_socket_missing_literal_still_works(tmp_path, sg, short_tmp):
    p, home, _ = cached_provider(tmp_path, sg, short_tmp / "missing.sock")
    t = time.perf_counter()
    out = p.prefetch("Sammy and " + BAKE_Q, session_id="s1")
    assert time.perf_counter() - t < 0.05
    assert "- Sam Ortiz" in out
    assert last(home, "recall")["semantic"]["status"] == "down"


def test_slow_sidecar_times_out(tmp_path, sg, short_tmp):
    sock = short_tmp / "slow.sock"
    srv = FakeServer(str(sock), ok_reply("sock-model", 512), sleep=2.0)
    try:
        p, home, _ = cached_provider(tmp_path, sg, sock, semantic_timeout_ms=100)
        t = time.perf_counter()
        out = p.prefetch("Sammy and " + BAKE_Q, session_id="s1")
        assert time.perf_counter() - t < 0.1 + 0.05
        assert "- Sam Ortiz" in out
        assert last(home, "recall")["semantic"]["status"] == "timeout"
    finally:
        srv.close()


def test_breaker_opens_after_three_timeouts(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub)
    sem = list(semantic._REGISTRY.values())[0]
    now = [1000.0]
    sem.breaker.clock = lambda: now[0]
    stub.fail = "timeout"
    for i in range(3):
        p.prefetch(BAKE_Q + f" try {i}", session_id="s1")
    assert stub.calls["query"] == 3
    p.prefetch(BAKE_Q + " four", session_id="s1")
    assert stub.calls["query"] == 3 and last(home)["semantic"]["status"] == "breaker_open"
    assert any(e["event"] == "semantic_state" and e["state"] == "breaker_open" for e in read_log(home))
    now[0] += 301
    stub.fail = None
    assert "Priya" in p.prefetch(BAKE_Q + " five", session_id="s1")
    assert stub.calls["query"] == 4


@pytest.mark.parametrize("payload,status", [
    (b"garbage\n", "bad_response"),
    (b'{"ok":false,"error":"internal"}\n', "error"),
    (b'{"ok":true,"model":"sock-model","dim":3,"vectors":[[1,0,0]]}\n', "bad_response"),  # dim != cached 512
    (b'{"ok":true,"model":"other-model","dim":512,"vectors":[[0]]}\n', "model_mismatch"),
])
def test_bad_sidecar_turns_l2_off(tmp_path, sg, short_tmp, payload, status):
    sock = short_tmp / "bad.sock"
    srv = FakeServer(str(sock), lambda req: payload)
    try:
        p, home, sem = cached_provider(tmp_path, sg, sock)
        sem.embedder.dim = 512  # learned from an earlier ping in real life
        out = p.prefetch("Sammy and " + BAKE_Q, session_id="s1")
        assert "- Sam Ortiz" in out and "Priya" not in out
        assert last(home, "recall")["semantic"]["status"] == status
    finally:
        srv.close()


def test_model_mismatch_state_logged(tmp_path, sg, short_tmp):
    sock = short_tmp / "mm.sock"
    srv = FakeServer(str(sock), ok_reply("other-model", 512))
    try:
        p, home, _ = cached_provider(tmp_path, sg, sock)
        p.prefetch(BAKE_Q, session_id="s1")
        assert any(e["event"] == "semantic_state" and e["state"] == "model_mismatch" for e in read_log(home))
    finally:
        srv.close()


def test_semantic_state_ready_logged_once(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub)
    p.prefetch(BAKE_Q, session_id="s1")
    p.prefetch(CLIMB_Q, session_id="s1")
    states = [e for e in read_log(home) if e["event"] == "semantic_state"]
    assert [e["state"] for e in states] == ["ready"] and states[0]["nodes"] == 4 and states[0]["chunks"] > 5


# ---------------------------------------------------------------- dedup
def test_dedup_within_session(tmp_path, sg, stub):
    p, _ = ready(tmp_path, sg, stub)
    assert "Priya" in p.prefetch(BAKE_Q, session_id="s1")
    assert p.prefetch(BAKE_Q + " again", session_id="s1") == ""  # semantic: already injected
    assert "Sam Ortiz" in p.prefetch("Sammy called", session_id="s1")
    assert p.prefetch("Sammy called again", session_id="s1") == ""  # literal: already injected


def test_no_reinject_after_change_by_default(tmp_path, sg, stub):
    p, _ = ready(tmp_path, sg, stub)
    assert "Sam Ortiz" in p.prefetch("Sammy called", session_id="s1")
    g = json.loads(sg.read_text())
    g["nodes"]["Sam Ortiz"]["notes"].append("2026-03-01: new job")
    write_graph(sg, g)
    os.utime(sg, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    assert p.prefetch("Sammy called again", session_id="s1") == ""


def test_reinject_on_change(tmp_path, sg, stub):
    p, _ = ready(tmp_path, sg, stub, reinject_on_change=True)
    assert "Sam Ortiz" in p.prefetch("Sammy called", session_id="s1")
    assert p.prefetch("Sammy called again", session_id="s1") == ""
    g = json.loads(sg.read_text())
    g["nodes"]["Sam Ortiz"]["notes"].append("2026-03-01: new job at a bank")
    write_graph(sg, g)
    os.utime(sg, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    assert "new job at a bank" in p.prefetch("Sammy called once more", session_id="s1")


def test_truncated_node_stays_eligible(tmp_path, sg, stub):
    g = json.loads(sg.read_text())
    g["nodes"]["Hiking"]["notes"] = [f"2026-01-{i:02d}: " + "long trail note " * 6 for i in range(1, 20)]
    write_graph(sg, g)
    p, _ = make_provider(tmp_path, sg, stub, max_chars=300, max_chars_per_node=2000, layers="literal")
    out1 = p.prefetch("Sammy and Hiking", session_id="s1")
    assert "- Sam Ortiz" in out1 and out1.endswith("…") and "- Hiking" in out1
    out2 = p.prefetch("Hiking again today", session_id="s1")
    assert "- Hiking" in out2  # it was truncated, so not marked as injected


def test_session_switch_reset_clears(tmp_path, sg, stub):
    p, _ = make_provider(tmp_path, sg, stub, layers="literal")
    assert p.prefetch("Sammy called", session_id="s1")
    p.on_session_switch("s1", parent_session_id="s1", reset=True)
    assert "Sam Ortiz" in p.prefetch("Sammy called", session_id="s1")


def test_new_session_inherits_only_from_gated_parent(tmp_path, sg, stub):
    p, _ = make_provider(tmp_path, sg, stub, layers="literal")
    p.on_session_switch("s2", parent_session_id="s1")
    assert "Sam Ortiz" in p.prefetch("Sammy called", session_id="s2")
    q, _ = make_provider(tmp_path, sg, stub, layers="literal", kw={**OWNER_KW, "user_id": "15550000000"})
    q.on_session_switch("s3", parent_session_id="s1")
    assert q.prefetch("Sammy called", session_id="s3") == ""


# ---------------------------------------------------------------- budget / format
def test_budget_and_line_caps(tmp_path, graph_file, stub):
    p, _ = make_provider(tmp_path, graph_file, stub, layers="literal", max_chars=400, max_chars_per_node=150)
    out = p.prefetch("Sammy, Priya, Tomasz and Kolkata", session_id="s1")
    assert len(out) <= 400
    for ln in out.split("\n")[1:]:
        assert len(ln) <= 150


def test_top_k_across_layers(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub, top_k=2, semantic_top_k=3)
    p.prefetch("Sammy Hiking Priya " + BAKE_Q, session_id="s1")
    ev = last(home, "recall")
    assert len(ev["results"]) == 2 and all(r[2] == "literal" for r in ev["results"])


def test_line_newest_first_and_cap():
    n = _parse({"nodes": {"X": {"type": "t", "aliases": ["Y"], "notes": ["2026-01-01: old", "2026-05-01: new"]},
                          "Z": {"type": "t"}}, "edges": [{"a": "X", "rel": "knows", "b": "Z"}]})["X"]
    assert _line(n, 600) == "- X (t; aka Y): 2026-05-01: new; 2026-01-01: old | X knows Z"
    s = _line(n, 20)
    assert len(s) == 20 and s.endswith("…")


def test_v1_keys_accepted_and_ignored():
    out = _coerce({"min_score": 0.5, "exact_boost": 2, "min_terms": 1, "relative_cutoff": 0.5, "top_k": 2})
    assert out == {"top_k": 2}


def test_v2_keys_clamped_and_tolerant():
    out = _coerce({"semantic_cutoff": 5, "semantic_margin": -1, "semantic_top_k": "x", "literal_min_len": 1,
                   "layers": "semantic", "semantic_timeout_ms": 10_000})
    assert out == {"semantic_cutoff": 0.99, "semantic_margin": 0.0, "literal_min_len": 2,
                   "layers": "literal,semantic", "semantic_timeout_ms": 1000}
    assert SarathiGraphProvider().get_config_schema()


def test_layers_non_text_falls_back_to_default_only_for_that_key():
    # `"layers": true` must not raise (which dropped the whole config and closed the gate)
    out = _coerce({"layers": True, "top_k": 2, "literal_stoplist": 5})
    assert out == {"top_k": 2}


def test_layers_non_text_keeps_gate_open(tmp_path, sg, stub):
    p, home = make_provider(tmp_path, sg, stub, layers=True)
    assert p._sessions["s1"].allowed
    assert p._sessions["s1"].cfg["layers"] == "literal,semantic"
    assert "Sam Ortiz" in p.prefetch("Sammy called", session_id="s1")


# ---------------------------------------------------------------- two sessions, one graph
def _two_sessions(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub)
    p.initialize("s2", hermes_home=str(home), **OWNER_KW)
    assert p._sessions["s1"].index is not p._sessions["s2"].index  # separate GraphIndex objects
    return p, home


def test_two_sessions_alternating_do_not_resync(tmp_path, sg, stub, monkeypatch):
    p, home = _two_sessions(tmp_path, sg, stub)
    sem = list(semantic._REGISTRY.values())[0]
    # make the two GraphIndex version counters differ, as after a reload in only one session
    p._sessions["s1"].index.version += 5
    writes, syncs = [], []
    orig_write, orig_sync = sem._write_cache, sem.sync
    monkeypatch.setattr(sem, "_write_cache", lambda: (writes.append(1), orig_write())[1])
    monkeypatch.setattr(sem, "sync", lambda n, k: (syncs.append(k), orig_sync(n, k))[1])
    key0 = sem._version
    passages = stub.calls["passage"]
    for i in range(6):
        p.prefetch(f"{BAKE_Q} turn {i}", session_id="s1" if i % 2 == 0 else "s2")
        sem.wait(5)
    assert len(set(syncs)) == 1 and syncs[0] == key0  # every session passes the same content key
    assert sem._version == key0 and writes == [] and stub.calls["passage"] == passages


def test_graph_edit_seen_by_l2_from_either_session(tmp_path, sg, stub):
    p, home = _two_sessions(tmp_path, sg, stub)
    p.prefetch(BAKE_Q, session_id="s1")
    p.prefetch(CLIMB_Q, session_id="s2")
    g = json.loads(sg.read_text())
    g["nodes"]["Pottery Studio"] = {"type": "project", "notes": ["2026-03-01: wheel throwing glaze kiln"]}
    write_graph(sg, g)
    os.utime(sg, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    sem = list(semantic._REGISTRY.values())[0]
    p.prefetch("hello there how are things", session_id="s2")  # s2 reloads first and triggers the re-sync
    assert sem.wait(5) and sem.ready_nodes() == 5
    out = p.prefetch("wheel throwing glaze kiln stuff", session_id="s1")  # s1 reloads too: same key, no re-sync
    assert "- Pottery Studio" in out
    assert sem._version == p._sessions["s1"].index.content_key == p._sessions["s2"].index.content_key


# ---------------------------------------------------------------- during a background build (findings 2, 9)
class _BlockingPassages(StubEmbedder):
    """Passage batches block until released; queries may be made to time out."""

    def __init__(self):
        import threading
        super().__init__(error_cls=EmbedError)
        self.release = threading.Event()
        self.release.set()
        self.query_fail = None

    def embed(self, texts, kind, timeout):
        if kind == "passage":
            self.release.wait(10)
        elif self.query_fail:
            with self._lock:
                self.calls["query"] += 1
            raise EmbedError(self.query_fail)
        return super().embed(texts, kind, timeout)


def _start_blocked_build(tmp_path, sg):
    emb = _BlockingPassages()
    p, home = ready(tmp_path, sg, emb)
    emb.release.clear()
    g = json.loads(sg.read_text())
    g["nodes"]["Pottery Studio"] = {"type": "project", "notes": ["2026-03-01: wheel throwing glaze kiln"]}
    write_graph(sg, g)
    os.utime(sg, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    p.prefetch("hi there friend how are you", session_id="s1")  # reload -> background build, blocked
    sem = list(semantic._REGISTRY.values())[0]
    assert sem.building()
    return p, home, emb, sem


def test_query_timeouts_during_build_do_not_open_breaker(tmp_path, sg):
    p, home, emb, sem = _start_blocked_build(tmp_path, sg)
    try:
        emb.query_fail = "timeout"
        q0 = emb.calls["query"]
        for i in range(5):
            p.prefetch(f"{BAKE_Q} try {i}", session_id="s1")
            assert last(home)["semantic"]["status"] == "timeout"
        assert not sem.breaker.is_open() and emb.calls["query"] - q0 == 5
    finally:
        emb.release.set()
        sem.wait(5)
    # once the build is over, timeouts count again
    for i in range(3):
        p.prefetch(f"{BAKE_Q} after {i}", session_id="s1")
    assert sem.breaker.is_open()


def test_prefetch_fast_while_build_running(tmp_path, sg):
    p, home, emb, sem = _start_blocked_build(tmp_path, sg)
    try:
        worst = 0.0
        for i in range(5):
            t = time.perf_counter()
            out = p.prefetch(f"{BAKE_Q} again {i}" if i else BAKE_Q, session_id="s1")
            worst = max(worst, time.perf_counter() - t)
            if i == 0:
                assert "Priya" in out  # old vectors still serve L2 during the build
        timeout_s = p._sessions["s1"].cfg["semantic_timeout_ms"] / 1000
        assert worst < timeout_s, worst
    finally:
        emb.release.set()
        sem.wait(5)


# ---------------------------------------------------------------- logging
def test_log_has_no_text_or_ids(tmp_path, sg, stub):
    p, home = ready(tmp_path, sg, stub)
    p.prefetch("Sammy and " + BAKE_Q, session_id="secret-session-id")  # unknown session: denied
    p.prefetch("Sammy and " + BAKE_Q, session_id="s1")
    p.prefetch("totally unrelated words about nothing here", session_id="s1")
    raw = (home / "logs" / "sarathi-graph.log").read_text(encoding="utf-8")
    for needle in ("sister", "baking", "unrelated", "fintech", "climbing sundays", "15551234567", "secret-session"):
        assert needle not in raw
    ev = last(home, "recall")
    assert all(isinstance(r[0], str) and isinstance(r[1], float) and r[2] in ("literal", "semantic")
               for r in ev["results"])
    assert {"semantic", "literal", "query_chars", "query_tokens", "chars", "ms"} <= set(ev)
    assert ev["session"] and len(ev["session"]) == 8
